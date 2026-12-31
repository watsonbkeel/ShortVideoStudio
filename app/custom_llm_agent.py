import asyncio
import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

ALLOWED_EFFORTS = ("auto", "none", "low", "medium", "high", "xhigh", "max")

ANTHROPIC_THINKING_BUDGETS = {
    "low": 2048,
    "medium": 6144,
    "high": 12288,
    "xhigh": 20480,
    "max": 32768,
}

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file (e.g. SKILL.md, config.json, project.json, markdown plans, scripts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path or path relative to project folder"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "max_lines": {"type": "integer", "description": "Max lines to read (default 350)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full UTF-8 text content to a file (creates parent directories if needed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path or path relative to project folder"},
                    "content": {"type": "string", "description": "Full text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and folders inside a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: current project folder)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the project directory (e.g. python3 gen_storyboard_images.py, gen_video.py, ffmpeg).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 600)"},
                },
                "required": ["command"],
            },
        },
    },
]

ANTHROPIC_TOOLS = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "input_schema": t["function"]["parameters"],
    }
    for t in OPENAI_TOOLS
]


def _normalize_base_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def _openai_endpoint(base_url: str) -> str:
    b = _normalize_base_url(base_url)
    if b.endswith("/chat/completions"):
        return b
    if b.endswith("/v1") or b.endswith("/v1beta") or b.endswith("/openai"):
        return f"{b}/chat/completions"
    return f"{b}/v1/chat/completions"


def _anthropic_endpoint(base_url: str) -> str:
    b = _normalize_base_url(base_url)
    if b.endswith("/messages"):
        return b
    if b.endswith("/v1"):
        return f"{b}/messages"
    return f"{b}/v1/messages"


def _map_openai_effort(effort: str) -> Optional[str]:
    ef = (effort or "auto").strip().lower()
    if ef in ("", "auto"):
        return None
    if ef == "max":
        return "xhigh"
    return ef


async def test_custom_llm_connection(llm_cfg: Dict[str, Any]) -> Dict[str, Any]:
    api_format = (llm_cfg.get("api_format") or "openai").strip().lower()
    base_url = _normalize_base_url(llm_cfg.get("base_url") or "")
    api_key = (llm_cfg.get("api_key") or "").strip()
    model = (llm_cfg.get("model") or "").strip()
    effort = (llm_cfg.get("reasoning_effort") or "auto").strip().lower()

    if not base_url or not api_key or not model:
        raise ValueError("请填写完整的 Base URL、API Key 和模型名称。")

    t0 = time.time()
    async with httpx.AsyncClient(timeout=45.0) as client:
        if api_format == "anthropic":
            url = _anthropic_endpoint(base_url)
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload: Dict[str, Any] = {
                "model": model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Reply with OK in one short line."}],
            }
            if effort in ANTHROPIC_THINKING_BUDGETS:
                budget = min(ANTHROPIC_THINKING_BUDGETS[effort], 4096)
                payload["max_tokens"] = budget + 512
                payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            r = await client.post(url, headers=headers, json=payload)
            if r.status_code == 400 and "thinking" in payload and "thinking" in r.text.lower():
                payload.pop("thinking", None)
                payload["max_tokens"] = 256
                r = await client.post(url, headers=headers, json=payload)
                effort_note = "（该模型/网关不支持 thinking 参数，已自动降级普通调用）"
            else:
                effort_note = f"（推理程度：{effort}）" if effort != "auto" else ""
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            texts = [b.get("text", "") for b in (data.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"]
            reply = " ".join(texts).strip() or "OK"
        else:
            url = _openai_endpoint(base_url)
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK in one short line."}],
                "max_tokens": 256,
            }
            mapped_ef = _map_openai_effort(effort)
            if mapped_ef:
                payload["reasoning_effort"] = mapped_ef
            r = await client.post(url, headers=headers, json=payload)
            effort_note = f"（reasoning_effort={mapped_ef}）" if mapped_ef else ""
            if r.status_code == 400 and "reasoning_effort" in payload:
                err_low = r.text.lower()
                if "reasoning" in err_low or "effort" in err_low or "unknown" in err_low or "invalid" in err_low:
                    # Fallback if gateway only supports high instead of xhigh, or doesn't support reasoning_effort
                    if mapped_ef == "xhigh":
                        payload["reasoning_effort"] = "high"
                        r = await client.post(url, headers=headers, json=payload)
                        effort_note = "（网关不支持 xhigh，已自动映射为 high）"
                    if r.status_code == 400:
                        payload.pop("reasoning_effort", None)
                        r = await client.post(url, headers=headers, json=payload)
                        effort_note = "（该模型/网关不支持 reasoning_effort 参数，已自动忽略）"
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            reply = (msg.get("content") or msg.get("reasoning_content") or "OK").strip()

    ms = int((time.time() - t0) * 1000)
    return {
        "ok": True,
        "latency_ms": ms,
        "model": model,
        "reply": reply[:120],
        "note": effort_note,
    }


class CustomLLMAgent:
    """Lightweight tool-calling agent loop backed by user's own OpenAI / Anthropic compatible API."""

    def __init__(
        self,
        llm_cfg: Dict[str, Any],
        project_dir: Path,
        log_cb: Callable[[str, str], None],
        job_obj: Any = None,
        restricted: bool = False,
    ):
        self.restricted = restricted
        self.cfg = llm_cfg
        self.project_dir = Path(project_dir).resolve()
        self.log_cb = log_cb
        self.job = job_obj

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self.project_dir / p
        p = p.resolve()
        if self.restricted and not p.is_relative_to(self.project_dir):
            raise PermissionError('仅允许访问当前项目')
        return p

    async def _exec_tool(self, name: str, args: Dict[str, Any]) -> str:
        try:
            if name == "read_file":
                p = self._resolve_path(str(args.get("path") or ""))
                if not p.exists():
                    return f"Error: file not found: {p}"
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                start = max(1, int(args.get("start_line") or 1))
                max_lines = max(1, min(800, int(args.get("max_lines") or 350)))
                chunk = lines[start - 1 : start - 1 + max_lines]
                body = "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(chunk))
                return f"File: {p} (lines {start}-{start + len(chunk) - 1} of {len(lines)})\n{body}"[:28000]

            if name == "write_file":
                p = self._resolve_path(str(args.get("path") or ""))
                content = str(args.get("content") or "")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                return f"OK: wrote {len(content)} chars to {p}"

            if name == "list_dir":
                raw = str(args.get("path") or ".")
                p = self._resolve_path(raw)
                if not p.exists() or not p.is_dir():
                    return f"Error: directory not found: {p}"
                entries = sorted(p.iterdir(), key=lambda x: x.name)
                lines = [f"{'[DIR] ' if e.is_dir() else ''}{e.name}" for e in entries[:200]]
                return f"Directory {p} ({len(entries)} entries):\n" + "\n".join(lines)

            if name == "run_command":
                if self.restricted:
                    return 'Error: 成员工作区不允许执行任意命令，请使用项目文件工具。'
                cmd = str(args.get("command") or "").strip()
                if not cmd:
                    return "Error: empty command"
                # Hard safety guard: NEVER allow shell scripts to fabricate/overwrite storyboard or cover PNGs with ffmpeg/PIL/ImageMagick!
                cmd_low = cmd.lower()
                touches_frames = ("分镜预览图_每2秒" in cmd or "封面" in cmd or "make_card" in cmd_low)
                is_fake_card_draw = any(
                    k in cmd_low
                    for k in ("drawtext", "drawbox", "color=c=", "imagedraw", "make_card", "imagemagick", "convert -size", "ocr.swift", "vnrecognizetextrequest")
                )
                if (touches_frames and is_fake_card_draw and "gen_storyboard_images.py" not in cmd) or (
                    "drawtext" in cmd_low and ".png" in cmd_low
                ):
                    self.log_cb("WARN", "🛡️ 已拦截模型试图用代码绘制/覆盖分镜图的危险命令！")
                    return (
                        "BLOCKED BY SAFETY GUARD: Do NOT use ffmpeg/PIL/ImageMagick/OCR scripts to draw solid-color text cards or overwrite storyboard/cover images. "
                        "All AI storyboard frames MUST only be generated via gen_storyboard_images.py. Leave existing AI PNGs untouched for human review in the web UI."
                    )
                timeout = max(10, min(1800, int(args.get("timeout") or 600)))
                env = os.environ.copy()
                env["PATH"] = f"/Users/watson/.local/bin:/usr/local/bin:{env.get('PATH', '')}"
                self.log_cb("LOG", f"$ {cmd[:200]}")
                proc = await asyncio.create_subprocess_shell(
                    cmd,
                    cwd=str(self.project_dir),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    limit=10 * 1024 * 1024,
                )
                if self.job is not None:
                    self.job.proc = proc
                try:
                    out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
                except asyncio.TimeoutError:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    return f"Error: command timed out after {timeout}s"
                out_s = out_b.decode("utf-8", errors="replace")
                if out_s.strip():
                    last_ln = out_s.strip().splitlines()[-1][:220]
                    self.log_cb("LOG", last_ln)
                if len(out_s) > 16000:
                    out_s = out_s[:4000] + "\n...[truncated]...\n" + out_s[-10000:]
                return f"Exit code: {proc.returncode}\n{out_s}"

            return f"Error: unknown tool {name}"
        except Exception as e:
            return f"Error executing {name}: {e}"

    async def call_vision_review(
        self,
        image_path: Path,
        review_prompt: str,
    ) -> str:
        """Run a one-shot visual review using the configured custom model."""
        api_format = (self.cfg.get("api_format") or "openai").strip().lower()
        base_url = _normalize_base_url(self.cfg.get("base_url") or "")
        api_key = (self.cfg.get("api_key") or "").strip()
        model = (self.cfg.get("model") or "").strip()
        if api_format not in ("openai", "anthropic") or not base_url or not api_key or not model:
            raise RuntimeError("视觉预审需要已配置支持图片输入的自配大模型 API。")
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在：{image_path}")
        mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        messages = [
            {
                "role": "system",
                "content": (
                    "你是短视频工作台的视觉安全审查员。你要先看懂参考图，再审查用户的图片修改意见。"
                    "禁止把删除陌生人脸部直接理解为抹除五官、涂黑头部或生成残缺人物。"
                    "必须保护人物头部、脸部、五官、身体结构和画面主体；只允许通过裁切、替换为无人物构图、"
                    "或让人物背对镜头/远景等方式解决不需要的人脸。输出一条可直接交给生图模型的中文修改提示词，"
                    "并以 JSON 格式返回：{\"decision\":\"rewrite|reject|pass\",\"prompt\":\"...\",\"reason\":\"...\"}。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": review_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            },
        ]
        if api_format == "anthropic":
            payload: Dict[str, Any] = {
                "model": model,
                "system": (
                    "你是短视频工作台的视觉安全审查员。请看图并审查修改意见，"
                    "禁止抹除五官或生成残缺人物；只允许安全改写为裁切、背影、远景或无人物构图。"
                ),
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": review_prompt},
                        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}},
                    ],
                }],
                "max_tokens": 1200,
            }
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            endpoint = _anthropic_endpoint(base_url)
        else:
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": 1200,
            }
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            endpoint = _openai_endpoint(base_url)
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
        if response.status_code != 200:
            raise RuntimeError(f"视觉预审 API 报错 HTTP {response.status_code}: {response.text[:400]}")
        data = response.json()
        if api_format == "anthropic":
            content = " ".join(str(x.get("text") or "") for x in (data.get("content") or []) if isinstance(x, dict))
        else:
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = " ".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
        return str(content).strip()

    async def _call_openai(
        self,
        client: httpx.AsyncClient,
        messages: List[Dict[str, Any]],
        effort_override: Optional[str],
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        url = _openai_endpoint(self.cfg.get("base_url") or "")
        headers = {
            "Authorization": f"Bearer {(self.cfg.get('api_key') or '').strip()}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": (self.cfg.get("model") or "").strip(),
            "messages": messages,
            "tools": [t for t in OPENAI_TOOLS if not self.restricted or t['function']['name'] != 'run_command'],
            "tool_choice": "auto",
            "max_tokens": int(self.cfg.get("max_tokens") or 16384),
        }
        if effort_override:
            payload["reasoning_effort"] = effort_override

        r = await client.post(url, headers=headers, json=payload)
        next_effort = effort_override
        if r.status_code == 400 and effort_override:
            err_l = r.text.lower()
            if any(k in err_l for k in ("reasoning", "effort", "unknown", "invalid", "unsupported")):
                if effort_override == "xhigh":
                    next_effort = "high"
                    payload["reasoning_effort"] = "high"
                    r = await client.post(url, headers=headers, json=payload)
                if r.status_code == 400:
                    next_effort = None
                    payload.pop("reasoning_effort", None)
                    self.log_cb("WARN", "当前接口不支持 reasoning_effort 参数，已自动降级为标准推理调用")
                    r = await client.post(url, headers=headers, json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"自配大模型 API 报错 HTTP {r.status_code}: {r.text[:400]}")
        return r.json(), next_effort

    async def _call_anthropic(
        self,
        client: httpx.AsyncClient,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        effort_override: Optional[str],
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        url = _anthropic_endpoint(self.cfg.get("base_url") or "")
        headers = {
            "x-api-key": (self.cfg.get("api_key") or "").strip(),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        max_tokens = int(self.cfg.get("max_tokens") or 16384)
        payload: Dict[str, Any] = {
            "model": (self.cfg.get("model") or "").strip(),
            "system": system_prompt,
            "messages": messages,
            "tools": [t for t in ANTHROPIC_TOOLS if not self.restricted or t['name'] != 'run_command'],
            "max_tokens": max_tokens,
        }
        if effort_override and effort_override in ANTHROPIC_THINKING_BUDGETS:
            budget = ANTHROPIC_THINKING_BUDGETS[effort_override]
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            if max_tokens <= budget:
                payload["max_tokens"] = budget + 4096

        r = await client.post(url, headers=headers, json=payload)
        next_effort = effort_override
        if r.status_code == 400 and "thinking" in payload and "thinking" in r.text.lower():
            next_effort = None
            payload.pop("thinking", None)
            self.log_cb("WARN", "当前 Anthropic 接口不支持 thinking 推理参数，已自动降级标准调用")
            r = await client.post(url, headers=headers, json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"自配 Anthropic API 报错 HTTP {r.status_code}: {r.text[:400]}")
        return r.json(), next_effort

    async def run(self, prompt: str, max_turns: int = 40) -> None:
        api_format = (self.cfg.get("api_format") or "openai").strip().lower()
        model = (self.cfg.get("model") or "").strip()
        base_url = _normalize_base_url(self.cfg.get("base_url") or "")
        api_key = (self.cfg.get("api_key") or "").strip()
        effort_raw = (self.cfg.get("reasoning_effort") or "auto").strip().lower()

        if not base_url or not api_key or not model:
            raise RuntimeError("自配大模型尚未配置完整（请在「模型与微云配置」填写 Base URL、API Key 与模型名）。")

        self.log_cb(
            "INFO",
            f"启动自配大模型 API ({model} · 协议: {api_format} · 推理程度: {effort_raw})",
        )

        system_prompt = (
            "你是 Short Video Studio 的专业短视频编排与制作 Agent。"
            "请先按用户要求阅读所需的技能规范与配置文件，严格遵循目录路径和文件格式规范，"
            "使用提供的工具完成所有读写与脚本执行任务，完成后给出简明中文总结。"
            "【绝对铁律】1）所有非复用真实证据图的分镜图与封面图必须 100% 通过调用 `gen_storyboard_images.py` 生成，"
            "严禁用 Python/PIL/ImageMagick/SVG/HTML/Bash 脚本自绘纯色文字卡片来替代或覆盖 AI 生图结果；"
            "2）你没有直接看图能力，严禁编写 OCR 脚本盲检并擅自覆盖已生成的 AI 图片，生图脚本全部成功跑完后请直接结束并交由用户在网页端肉眼审图。"
            f"当前项目工作目录：{self.project_dir}"
        )

        if self.restricted:
            system_prompt = ('仅在当前项目文件夹中读写项目文件。不得访问其他目录、配置或凭据，'
                             '不能执行命令。如任务需要执行外部命令则说明限制，不能宣称已完成。'
                             f'当前项目工作目录：{self.project_dir}')
        async with httpx.AsyncClient(timeout=300.0) as client:
            if api_format == "anthropic":
                messages: List[Dict[str, Any]] = [{"role": "user", "content": prompt}]
                active_effort: Optional[str] = effort_raw if effort_raw in ANTHROPIC_THINKING_BUDGETS else None
                for turn in range(1, max_turns + 1):
                    if self.job is not None and self.job.status == "cancelled":
                        return
                    data, active_effort = await self._call_anthropic(client, system_prompt, messages, active_effort)
                    blocks = data.get("content") or []
                    messages.append({"role": "assistant", "content": blocks})
                    tool_uses = []
                    for blk in blocks:
                        if not isinstance(blk, dict):
                            continue
                        if blk.get("type") == "text" and (blk.get("text") or "").strip():
                            self.log_cb("AGENT", blk["text"].strip()[:260])
                        elif blk.get("type") == "tool_use":
                            tool_uses.append(blk)
                    if not tool_uses:
                        return
                    tool_results = []
                    for tu in tool_uses:
                        if self.job is not None and self.job.status == "cancelled":
                            return
                        tname = tu.get("name", "")
                        targs = tu.get("input") or {}
                        self.log_cb("AGENT", f"调用工具：{tname} ({json.dumps(targs, ensure_ascii=False)[:100]})")
                        res_txt = await self._exec_tool(tname, targs)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tu.get("id", ""),
                            "content": res_txt,
                        })
                    messages.append({"role": "user", "content": tool_results})
            else:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
                active_effort = _map_openai_effort(effort_raw)
                for turn in range(1, max_turns + 1):
                    if self.job is not None and self.job.status == "cancelled":
                        return
                    data, active_effort = await self._call_openai(client, messages, active_effort)
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    tool_calls = msg.get("tool_calls") or []
                    if isinstance(content, str) and content.strip():
                        self.log_cb("AGENT", content.strip()[:260])
                    messages.append({
                        "role": "assistant",
                        "content": content,
                        **({"tool_calls": tool_calls} if tool_calls else {}),
                    })
                    if not tool_calls:
                        return
                    for tc in tool_calls:
                        if self.job is not None and self.job.status == "cancelled":
                            return
                        fn = tc.get("function") or {}
                        tname = fn.get("name", "")
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception:
                            targs = {}
                        self.log_cb("AGENT", f"调用工具：{tname} ({json.dumps(targs, ensure_ascii=False)[:100]})")
                        res_txt = await self._exec_tool(tname, targs)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", ""),
                            "content": res_txt,
                        })
        raise RuntimeError(f"自配大模型达到最大轮次上限 ({max_turns}) 仍未结束，请查看日志。")
