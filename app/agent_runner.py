import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from .assets import AssetManager
from .config import StudioConfigManager
from .custom_llm_agent import CustomLLMAgent
from .motion_engine import (
    build_jianying_bundle,
    prepend_cover_frame,
    render_motion_block_720p,
    split_packed_talking_video,
)
from .projects import ProjectManager


# 与 README_部署与使用指南.md 第 5 节保持一致；覆盖旧模板中的互动要求。
CONTENT_RULE = (
    "【项目内容规则，优先于旧模板、参考图及保留原文的要求；规则本身不要上屏】"
    "分镜、封面、尾卡、字幕、口播和发布文案均不要求观众评论、留言、回复关键词、扣数字、关注、点赞、收藏或转发。"
    "禁止用资料、优惠或名额换互动，禁止私信、加微信、扫码导流，也不得用按钮、箭头、谐音或跨帧暗示。"
    "用具体作品、步骤、结论或不要求回复的主题问题替代，拒绝满屏互动卡。"
)


class JobState:
    def __init__(self, project_id: str, action: str):
        self.project_id = project_id
        self.action = action
        self.status = "running"  # running | done | error | cancelled
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.error: Optional[str] = None
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.procs: List[asyncio.subprocess.Process] = []
        self.progress: Optional[Dict[str, Any]] = None


class AgentRunner:
    def __init__(
        self,
        cfg_mgr: StudioConfigManager,
        asset_mgr: AssetManager,
        project_mgr: ProjectManager,
    ):
        self.cfg_mgr = cfg_mgr
        self.asset_mgr = asset_mgr
        self.project_mgr = project_mgr
        self.restricted = project_mgr.workspace_root != cfg_mgr.workspace_root
        self.active_jobs: Dict[str, JobState] = {}
        self.subscribers: Dict[str, List[asyncio.Queue]] = {}

    def _log_file(self, project_id: str) -> Path:
        p = self.project_mgr._project_dir(project_id) / "logs" / "events.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def emit(
        self,
        project_id: str,
        level: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
        persist: bool = True,
    ) -> None:
        ev = {
            "ts": time.strftime("%H:%M:%S"),
            "epoch": round(time.time(), 2),
            "level": level,
            "message": message,
        }
        if extra:
            ev.update(extra)
        if persist:
            try:
                with self._log_file(project_id).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except Exception:
                pass
        for q in list(self.subscribers.get(project_id, [])):
            try:
                q.put_nowait(ev)
            except Exception:
                pass

    def update_progress(
        self,
        project_id: str,
        job: JobState,
        done: int,
        total: int,
        label: str = "",
        refresh: bool = False,
        log_msg: Optional[str] = None,
    ) -> None:
        pct = int(round(min(100.0, max(0.0, (done / float(total)) * 100.0)))) if total > 0 else 0
        prog = {
            "done": done,
            "total": total,
            "percent": pct,
            "label": label or (f"已完成 {done}/{total} ({pct}%)" if total > 0 else "处理中..."),
        }
        job.progress = prog
        self.emit(
            project_id,
            "PROGRESS",
            log_msg or prog["label"],
            {"progress": prog, "refresh": refresh},
            persist=bool(log_msg),
        )

    def recent_logs(self, project_id: str, limit: int = 120) -> List[Dict[str, Any]]:
        lf = self._log_file(project_id)
        if not lf.exists():
            return []
        lines = lf.read_text(encoding="utf-8").splitlines()[-limit:]
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
        return out

    def subscribe(self, project_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subscribers.setdefault(project_id, []).append(q)
        return q

    def unsubscribe(self, project_id: str, q: asyncio.Queue) -> None:
        arr = self.subscribers.get(project_id, [])
        if q in arr:
            arr.remove(q)

    def get_job_status(self, project_id: str) -> Dict[str, Any]:
        j = self.active_jobs.get(project_id)
        if not j:
            return {"status": "idle", "action": None, "progress": None}
        return {
            "status": j.status,
            "action": j.action,
            "started_at": j.started_at,
            "finished_at": j.finished_at,
            "error": j.error,
            "progress": j.progress,
        }

    async def cancel_job(self, project_id: str) -> bool:
        j = self.active_jobs.get(project_id)
        if not j or j.status != "running":
            return False
        j.status = "cancelled"
        targets = list(j.procs)
        if j.proc and j.proc not in targets:
            targets.append(j.proc)
        for pr in targets:
            if pr and pr.returncode is None:
                try:
                    pr.terminate()
                except Exception:
                    pass
        self.emit(project_id, "WARN", "任务已由用户手动中止。")
        return True

    def _start_bg(
        self,
        project_id: str,
        action: str,
        coro_factory: Callable[[JobState], Coroutine[Any, Any, None]],
    ) -> Dict[str, Any]:
        cur = self.active_jobs.get(project_id)
        if cur and cur.status == "running":
            raise RuntimeError(f"当前项目正在执行「{cur.action}」，请等待完成或先点击停止。")
        job = JobState(project_id, action)
        self.active_jobs[project_id] = job

        async def _runner():
            try:
                await coro_factory(job)
                if job.status == "running":
                    job.status = "done"
                    job.finished_at = time.time()
                    self.emit(project_id, "DONE", f"任务「{action}」已完成 ✅", {"action": action, "refresh": True})
            except Exception as e:
                if job.status != "cancelled":
                    job.status = "error"
                    err_msg = str(e).strip() or repr(e)
                    job.error = err_msg
                    job.finished_at = time.time()
                    self.emit(project_id, "ERROR", f"任务「{action}」失败：{err_msg}", {"action": action, "refresh": True})

        asyncio.create_task(_runner())
        return self.get_job_status(project_id)

    def _extract_conv_id(self, obj: Any) -> Optional[str]:
        if isinstance(obj, dict):
            for k in ("conversation_id", "conversationId", "session_id", "sessionId"):
                v = obj.get(k)
                if isinstance(v, str) and len(v) >= 8:
                    return v
            for v in obj.values():
                cid = self._extract_conv_id(v)
                if cid:
                    return cid
        elif isinstance(obj, list):
            for it in obj:
                cid = self._extract_conv_id(it)
                if cid:
                    return cid
        return None

    def _summarize_stream_event(self, obj: Dict[str, Any]) -> Optional[str]:
        etype = obj.get("type") or obj.get("event") or ""
        if etype == "init":
            init_d = obj.get("init") or {}
            if isinstance(init_d, dict) and init_d.get("model"):
                return f"会话已建立（模型：{init_d['model']}），正在思考与执行..."
            return None
        if etype == "step_update":
            su = obj.get("step_update")
            if isinstance(su, dict):
                st_type = str(su.get("step_type") or "")
                state = str(su.get("state") or "")
                if st_type == "user_input":
                    return None
                if st_type == "agent_response":
                    # Handled with delta buffering in _run_agy
                    return None
                tname = su.get("tool_name") or su.get("name")
                if not tname and isinstance(su.get("tool_call"), dict):
                    tname = su["tool_call"].get("name") or su["tool_call"].get("tool_name")
                if tname and state in ("ACTIVE", "RUNNING", ""):
                    return f"调用工具：{tname}"
                if st_type and state == "DONE" and st_type not in ("thinking", "agent_response"):
                    return f"完成步骤：{tname or st_type}"
                if su.get("error"):
                    return f"步骤错误：{su.get('error')}"
            return None
        if etype == "result":
            res = obj.get("result")
            if isinstance(res, dict):
                if res.get("error"):
                    return f"Agent 返回错误：{res['error']}"
                resp = res.get("response") or res.get("text")
                if isinstance(resp, str) and resp.strip():
                    return resp.strip()[:260]
                status = res.get("status")
                if status:
                    return f"Agent 执行状态：{status}"
            elif isinstance(res, str) and res.strip():
                return res.strip()[:260]
        if etype in ("assistant", "message", "text"):
            txt = obj.get("text") or obj.get("result") or obj.get("content")
            if isinstance(txt, str) and txt.strip():
                return txt.strip()[:260]
            msg = obj.get("message")
            if isinstance(msg, dict):
                parts = msg.get("content") or []
                if isinstance(parts, list):
                    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                    if texts:
                        return " ".join(texts).strip()[:260]
        if "tool_use" in str(etype) or obj.get("tool_name") or obj.get("name"):
            tname = obj.get("tool_name") or obj.get("name") or etype
            return f"调用工具：{tname}"
        if obj.get("error"):
            return f"Agent 返回错误：{obj.get('error')}"
        return None

    async def _run_agy(
        self,
        job: JobState,
        project_id: str,
        prompt: str,
        force_new_session: bool = False,
    ) -> None:
        cfg = self.cfg_mgr.load()
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        orch = {**self.cfg_mgr._default_llm_orchestrator(), **(cfg.get("llm_orchestrator") or {})}

        if self.restricted:
            prompt = prompt.replace('及其 `config.json`', '（不读取凭据文件）')
            prompt = (f'仅处理当前项目 {pdir} 及本账号素材 {self.asset_mgr.assets_dir}。'
                      '不复用其他项目、默认讲师或外部个人素材。未上传头像或声音时，不代用。\n' + prompt)
        prompt += (
            f"\n\n{CONTENT_RULE}\n"
            "本项目不采用外部技能中的默认互动结尾。生成前逐帧检查，包括四宫格各格、屏幕小字与底部提示条，"
            "每条生图提示词只列允许上屏的具体内容，不照搬旧图互动话术。检查相邻画面与文案组合是否构成诱导。"
            "如需更改已确认的口播稿，先报告位置、原句和替代建议，等待确认，不擅改或直接生成相关素材。"
        )

        async def _run_custom():
            agent = CustomLLMAgent(
                llm_cfg=orch,
                project_dir=pdir,
                log_cb=lambda lvl, msg: self.emit(project_id, lvl, msg),
                job_obj=job,
                restricted=self.restricted,
            )
            await agent.run(prompt)

        if orch.get("provider") == "custom_api":
            await _run_custom()
            return

        agy_bin = cfg.get("agy_bin", "/Users/watson/.local/bin/agy")
        model = meta.get("agent_model") or cfg.get("default_agent_model", "gemini-4-neon-high")
        agy_effort = (orch.get("agy_effort") or "auto").strip().lower()
        conv_id = None if force_new_session or self.restricted else meta.get("conversation_id")

        cmd = [
            agy_bin,
            "-p",
            prompt,
            "--model",
            model,
            "--mode",
            "auto",
            *(['--sandbox', '--no-server'] if self.restricted else ['--dangerously-skip-permissions']),
            "--output-format",
            "stream-json",
            "--add-dir",
            str(pdir),
            "--add-dir",
            str(self.asset_mgr.assets_dir),
        ]
        if agy_effort and agy_effort != "auto":
            cmd.extend(["--effort", agy_effort])
        if conv_id:
            cmd.extend(["--resume", conv_id])

        effort_tag = f" · 推理: {agy_effort}" if (agy_effort and agy_effort != "auto") else ""
        self.emit(
            project_id,
            "INFO",
            f"启动 Antigravity ({model}{effort_tag})" + (f" · 续接会话 {conv_id[:8]}" if conv_id else " · 新建专属会话"),
        )

        env = os.environ.copy()
        env["PATH"] = f"/Users/watson/.local/bin:{env.get('PATH', '')}"

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(pdir),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            limit=10 * 1024 * 1024,
        )
        job.proc = proc
        discovered_conv = conv_id
        delta_buf = ""

        def _flush_delta(force: bool = False) -> None:
            nonlocal delta_buf
            if not delta_buf:
                return
            while "\n" in delta_buf:
                seg, delta_buf = delta_buf.split("\n", 1)
                if seg.strip():
                    self.emit(project_id, "AGENT", seg.strip()[:260])
            if force and delta_buf.strip():
                self.emit(project_id, "AGENT", delta_buf.strip()[:260])
                delta_buf = ""

        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = self._extract_conv_id(obj)
                if cid and cid != discovered_conv:
                    discovered_conv = cid
                    m = self.project_mgr.load_meta(project_id)
                    m["conversation_id"] = cid
                    self.project_mgr.save_meta(project_id, m)
                if obj.get("event") == "step_update":
                    su = obj.get("step_update")
                    if isinstance(su, dict) and su.get("step_type") == "agent_response":
                        td = su.get("text_delta")
                        if isinstance(td, str) and td:
                            delta_buf += td
                            _flush_delta(force=len(delta_buf) >= 120)
                        if su.get("state") == "DONE":
                            _flush_delta(force=True)
                        continue
                _flush_delta(force=True)
                summary = self._summarize_stream_event(obj)
                if summary:
                    self.emit(project_id, "AGENT", summary)
            except json.JSONDecodeError:
                self.emit(project_id, "LOG", line[:260])
        _flush_delta(force=True)

        rc = await proc.wait()
        if job.status == "cancelled":
            return
        if rc != 0:
            can_fallback = (
                bool(orch.get("fallback_to_custom"))
                and bool((orch.get("base_url") or "").strip())
                and bool((orch.get("api_key") or "").strip())
                and bool((orch.get("model") or "").strip())
            )
            if can_fallback:
                self.emit(
                    project_id,
                    "WARN",
                    f"Antigravity 执行退出码 {rc}（可能订阅额度不足），已自动切换至自配大模型 API ({orch.get('model')}) 接管执行...",
                )
                await _run_custom()
                return
            raise RuntimeError(f"Antigravity 执行退出码 {rc}，请查看日志排查（若 Google 订阅额度已用尽，可在「模型与微云配置」切换或启用自配大模型 API）。")

    @staticmethod
    def _parse_visual_review(raw: str) -> Dict[str, str]:
        text = (raw or "").strip()
        candidates = [text]
        if "```" in text:
            candidates.extend(re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S))
        for candidate in candidates:
            try:
                data = json.loads(candidate.strip())
            except Exception:
                continue
            if isinstance(data, dict):
                return {
                    "decision": str(data.get("decision") or "rewrite").strip().lower(),
                    "prompt": str(data.get("prompt") or "").strip(),
                    "reason": str(data.get("reason") or "").strip(),
                }
        raise RuntimeError("视觉预审模型没有返回有效 JSON，已阻止本次图片修改，避免直接执行原始意见。")

    async def _review_frame_edit(self, project_id: str, filename: str, image_path: Path, feedback: str) -> str:
        cfg = self.cfg_mgr.load()
        orch = {**self.cfg_mgr._default_llm_orchestrator(), **(cfg.get("llm_orchestrator") or {})}
        if not (orch.get("base_url") and orch.get("api_key") and orch.get("model")):
            raise RuntimeError("未配置可用于视觉预审的自配大模型 API，已阻止图片精修。")
        reviewer = CustomLLMAgent(
            llm_cfg=orch,
            project_dir=self.project_mgr._project_dir(project_id),
            log_cb=lambda lvl, msg: self.emit(project_id, lvl, msg),
        )
        review_prompt = (
            f"参考图片文件：{filename}。\n"
            f"用户原始修改意见：{feedback}\n\n"
            "请先分析参考图片中是否有人物、脸部和五官，以及用户意见真正想改变的区域。"
            "如果用户说‘删除人脸/这个人脸我不认识/去掉头部’，不得抹除五官、涂黑脸、留下残缺头部，"
            "应改写为：保留人物完整头部和五官不变，仅通过裁切出画面、改为背影/远景、或改成无人物信息图来满足意图；"
            "若无法安全实现，请 decision=reject。除用户指定区域和诱导互动元素外，保持构图、人物身份、服装、背景、光影和文字不变。"
            f"{CONTENT_RULE}检查原图和修改意见，明确指定需替换的诱导区域及替代内容，不复述违规文字；无法判断时拒绝。"
        )
        self.emit(project_id, "INFO", f"视觉预审 {filename}：先分析修改意见与参考图...")
        raw = await reviewer.call_vision_review(image_path, review_prompt)
        self.emit(project_id, "LOG", f"视觉预审原始结果 {filename}：{raw[:500]}")
        result = self._parse_visual_review(raw)
        if result["decision"] == "reject" or not result["prompt"]:
            reason = result["reason"] or "修改意见可能破坏人物结构或无法安全执行"
            raise RuntimeError(f"视觉预审拒绝本次修改：{reason}")
        safe_prompt = (
            f"{result['prompt']}。严格保持参考图整体构图、光影、人物身份、头部、脸部、五官、身体结构、服装、"
            "背景及所有未提及区域完全不变；绝不抹除、涂黑、模糊、替换或重绘任何人的头部和五官，"
            f"{CONTENT_RULE}绝不生成残缺人物。只修改指定局部和诱导互动元素；如需画面中不出现人物，必须用自然裁切到画外、"
            "背影或无人物构图解决，不能在原人物位置留下不自然痕迹。确保输出为纯 RGB24 PNG。"
        )
        self.emit(project_id, "INFO", f"视觉预审通过 {filename}：{result['reason'] or '已生成安全局部修改提示词'}")
        return safe_prompt

    def _context_block(self, project_id: str) -> str:
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        avatar = self.asset_mgr.get_item("avatars", meta.get("avatar_id") or "")
        outfit = self.asset_mgr.get_item("outfits", meta.get("outfit_id") or "outfit_keep")
        voice = self.asset_mgr.get_item("voices", meta.get("voice_id") or "voice_real_5s")
        evidences = [
            self.asset_mgr.get_item("evidence", eid)
            for eid in (meta.get("evidence_ids") or [])
        ]
        evidences = [e for e in evidences if e]
        vs = meta.get("video_strategy") or {}

        lines = [
            f"- 项目名称：{meta.get('title')}",
            f"- 项目独立文件夹：{pdir}",
            f"- 技能规范：必须先阅读并严格执行 `/Users/watson/.gemini/config/skills/short-video-production/SKILL.md` 及其 `config.json`",
            f"- 讲师头像参考图：{avatar['abs_path'] if avatar and avatar.get('abs_path') else ('未指定，不使用默认讲师' if self.restricted else '未指定（使用默认讲师）')}",
        ]
        if outfit:
            if outfit.get("mode") == "image" and outfit.get("abs_path"):
                lines.append(f"- 讲师换装服装参考图：{outfit['abs_path']}（名称：{outfit['name']}；生成 01_00m00s.png 时将头像人物自然换装为此服装）")
            else:
                lines.append(f"- 讲师服装要求：{outfit.get('name')} — {outfit.get('description', '')}")
        if voice and voice.get("abs_path"):
            lines.append(f"- 讲师干声音色参考：{voice['abs_path']}")
        if evidences:
            lines.append("- 指定可复用的真实证据图（务必转为纯 RGB24 无透明通道 PNG，并确保无旧字幕）：")
            for ev in evidences:
                lines.append(f"  * {ev['name']}: {ev.get('abs_path')}")
        vmode = meta.get("video_mode", "hybrid_720p")
        vmode_cn = "极省混合 720P 模式（仅真人口播走 AI，其余本地代码动效）" if vmode == "hybrid_720p" else "全片 AI 视频模型直出模式"
        plan_title = meta.get("selected_plan_title") or ""
        lines.extend([
            f"- 指定生图模型：{meta.get('image_model', 'gpt-image-2.6-sunburst')}",
            f"- 用户当前选定的视频出片模式：{vmode_cn}" + (f"（已选方案：{plan_title}）" if plan_title else ""),
            f"- 视频模型选择：{vs.get('video_model') or '按分段策略自动选择'}；真人口播打包模型：{vs.get('talking_model') or '按时长自动选择'}",
            f"- 视频最低成本分段策略：确保每句完整前提下尽量贴近 30s 满额走按次模型 `{vs.get('job_model', 'seedance-2.5-job-w')}`，仅尾段剩余秒数走按秒模型 `{vs.get('sec_model', 'seedance-2.5-sec-a')}`（实际生成必须遵守所选模型的能力限制）",
            "- 铁律合规：讲师露脸占比约 22%~25%；严禁反装笔记本屏幕；严禁未成年/老人正脸；官方 PDF 学生姓名全打码；结尾展示实际作品或总结方法，不设置互动任务。",
        ])
        if meta.get("extra_requirements"):
            lines.append(f"- 额外要求：{meta['extra_requirements']}")
        return "\n".join(lines)

    # ---------- Step 1: Plan ----------
    def trigger_plan(self, project_id: str, feedback: str = "") -> Dict[str, Any]:
        meta = self.project_mgr.load_meta(project_id)
        ctx = self._context_block(project_id)
        if feedback.strip():
            prompt = (
                f"请根据以下修改意见更新本项目文件夹中的 `视频拍摄与分镜方案.md`（仅完成阶段1策划文档更新，不要生图也不要生视频，等待用户在网页端确认）：\n"
                f"修改意见：{feedback.strip()}\n\n项目上下文：\n{ctx}"
            )
            action = "根据意见修订分镜方案"
        else:
            prompt = (
                f"请使用 `short-video-production` 技能，为以下新视频完成【阶段1：口播稿诊断、每2秒分镜表与贴近30s最低成本视频分段预算】，"
                f"并将方案写入项目文件夹下的 `视频拍摄与分镜方案.md`。\n"
                f"注意：本步只输出策划方案文件，**先不要生图、不要生视频**，等待用户在网页端确认方案！\n\n"
                f"项目配置：\n{ctx}\n\n"
                f"口播稿原文：\n{meta.get('script', '')}"
            )
            action = "Antigravity 策划分镜方案"
        return self._start_bg(project_id, action, lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 2: Anchor frame 01 ----------
    def trigger_anchor(self, project_id: str, feedback: str = "") -> Dict[str, Any]:
        ctx = self._context_block(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        if feedback.strip():
            self.project_mgr.backup_frame(project_id, "01_00m00s.png")
            prompt = (
                f"用户对首帧锚点图 `01_00m00s.png` 提出修改意见：{feedback.strip()}。\n"
                f"请基于 `分镜预览图_每2秒/01_00m00s.png` 和所选讲师头像/服装参考重新生成 `分镜预览图_每2秒/01_00m00s.png`（1152x2048，纯 RGB24 PNG），"
                f"生成后用 read_file 目检确认无错字、头肩比例自然、服装准确。**仅重出首帧锚点图，先不要批量生成后续帧**。\n\n项目配置：\n{ctx}"
            )
            action = "重绘首帧锚点图"
        else:
            prompt = (
                f"用户已确认 `视频拍摄与分镜方案.md`，现在进入【阶段2：确立首帧锚点图】。\n"
                f"请严格按方案中的第 01 帧、所选讲师头像与服装要求，调用 `gen_storyboard_images.py --single` 生成 `{pdir}/分镜预览图_每2秒/01_00m00s.png`（1152x2048，纯 RGB24 PNG）。"
                f"若指定了服装参考图，请确保人物五官与头像高度一致且自然换装为所选服装。生成后目检确认清晰无错字。**本步仅生成第 01 帧，等待用户在网页端验收后再批量出图**。\n\n项目配置：\n{ctx}"
            )
            action = "生成首帧锚点图 (01)"
        return self._start_bg(project_id, action, lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 3: Batch storyboard ----------
    def trigger_storyboard_batch(self, project_id: str) -> Dict[str, Any]:
        ctx = self._context_block(project_id)
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        grid_mode = meta.get("storyboard_grid_mode", "grid_4in1")
        if grid_mode == "grid_4in1":
            gen_cmd_rule = (
                f"2. **【启用 4 合 1 省钱四宫格模式】**：务必使用 `/Users/watson/ShortVideoStudio/.venv/bin/python` 调用 "
                f"`gen_storyboard_images.py --manifest {pdir}/storyboard_manifest.json --out-dir {pdir}/分镜预览图_每2秒 --grid-4in1`（4 并发）！\n"
                f"   * 脚本会自动将带 `ref_image` 的讲师出镜帧逐张高清生成（1152×2048 锁人设），将所有非露脸/纯文生图帧自动每 4 张打包进 1 张 `1440×2560` 四宫格（余 2 张走 `1440×1280`）并自动检测分割线切为标准单张 `720×1280` 纯 RGB24 PNG 直接放入 `{pdir}/分镜预览图_每2秒/`（原四宫格图静默存 `_grids/`，网页端只看到切好的单张成片帧！）；\n"
                f"   * 写 `storyboard_manifest.json` 时保持常规逐帧写法即可（每帧一条 `{{\"filename\", \"ref_image\", \"prompt\"}}`），无需自己手动拼接四宫格 prompt；对复用真实证据图请写 `source_image` 字段或直接复制为纯 RGB24 PNG 放入目录；\n"
            )
            action_label = "批量生成分镜图（4合1省钱切图）"
        else:
            gen_cmd_rule = (
                f"2. 使用 `/Users/watson/ShortVideoStudio/.venv/bin/python` 调用 "
                f"`gen_storyboard_images.py --manifest {pdir}/storyboard_manifest.json --out-dir {pdir}/分镜预览图_每2秒`（4 并发，逐帧单张 1152×2048）；\n"
            )
            action_label = "批量生成每2秒分镜图"

        prompt = (
            f"用户已验收通过首帧锚点图 `01_00m00s.png`，现在进入【阶段3：批量生成全部每 2 秒高清分镜图】。\n"
            f"请严格按以下要求执行：\n"
            f"1. 按 `视频拍摄与分镜方案.md` 编写 `{pdir}/storyboard_manifest.json`（讲师出镜帧均以 `01_00m00s.png` 为 ref_image；"
            f"纯 B-roll/信息图 ref_image 为 null；需连贯渐进点亮的连续帧请用同锚点像素对齐；所有复用的真实小程序/打码 PDF 图直接以纯 RGB24 无透明通道 PNG 放入并确保无旧字幕）；\n"
            f"{gen_cmd_rule}"
            f"3. 【严禁事项 · 最高铁律】：**绝对禁止使用 Python/PIL/Pillow/ImageMagick/SVG/HTML/Bash 脚本代码绘制纯色底文字卡片来生成或覆盖任何分镜图！**"
            f"**严禁编写 OCR 脚本盲检并擅自覆盖已生成的 AI 高清图！**所有非复用真实证据图的分镜帧必须 100% 由 `gen_storyboard_images.py` 调用 AI 生图模型产出；\n"
            f"4. `gen_storyboard_images.py` 全部生成完成、且确认所有帧文件存在且为纯 RGB24 PNG 后，**立刻结束本步**，不要启动视频生成，交由用户在网页端肉眼审图并用「单张/批量精修」按需重绘。\n\n项目配置：\n{ctx}"
        )

        async def _run_batch_with_progress(job: JobState):
            fdir = pdir / "分镜预览图_每2秒"
            plan_path = pdir / "视频拍摄与分镜方案.md"
            plan_md = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""

            def _auto_backup_good_frames():
                """Immediately preserve a permanent v0 backup of every newly landed AI image (>200KB) in _history/."""
                if not fdir.exists():
                    return
                hist_root = fdir / "_history"
                for p in fdir.iterdir():
                    if (
                        p.is_file()
                        and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        and not p.name.endswith("_clean.png")
                        and p.stat().st_size > 200_000
                    ):
                        hdir = hist_root / p.stem
                        v0 = hdir / f"v0_ai_orig{p.suffix}"
                        if not v0.exists():
                            try:
                                hdir.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(p, v0)
                            except Exception:
                                pass

            def _scan_counts():
                _auto_backup_good_frames()
                total = self.project_mgr._estimate_expected_frames(pdir, plan_md)
                if fdir.exists():
                    done = sum(
                        1
                        for p in fdir.iterdir()
                        if p.is_file()
                        and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        and not p.name.endswith("_clean.png")
                        and p.stat().st_size > 20_000
                    )
                else:
                    done = 0
                if total < done:
                    total = done
                return done, total

            init_done, init_total = _scan_counts()
            self.update_progress(
                project_id,
                job,
                init_done,
                init_total,
                label=f"正在准备分镜清单并批量生图（已就绪 {init_done}/{init_total or '?'} 张）",
            )

            stop_watch = asyncio.Event()

            async def _watcher():
                last_done, last_total = init_done, init_total
                while not stop_watch.is_set() and job.status == "running":
                    await asyncio.sleep(2.0)
                    done, total = _scan_counts()
                    if done != last_done or total != last_total:
                        increased = done > last_done
                        last_done, last_total = done, total
                        self.update_progress(
                            project_id,
                            job,
                            done,
                            total,
                            label=f"分镜生图进度：已完成 {done}/{total or '?'} 张" + ("（4 并发生成中）" if total and done < total else ""),
                            refresh=increased,
                            log_msg=f"分镜生成进度更新：{done}/{total} 张已完成" if increased else None,
                        )

            watch_task = asyncio.create_task(_watcher())
            try:
                await self._run_agy(job, project_id, prompt)
            finally:
                stop_watch.set()
                watch_task.cancel()
                try:
                    await watch_task
                except asyncio.CancelledError:
                    pass
                final_done, final_total = _scan_counts()
                if job.status == "running":
                    self.update_progress(
                        project_id,
                        job,
                        final_done,
                        final_total or final_done,
                        label=f"分镜图全部完成：{final_done}/{final_total or final_done} 张",
                        refresh=True,
                    )

        return self._start_bg(project_id, action_label, _run_batch_with_progress)

    # ---------- Step 3c: Batch multi-frame refinement (parallel up to 4) ----------
    def trigger_batch_refine_frames(
        self,
        project_id: str,
        items: List[Dict[str, Any]],
        max_concurrency: int = 4,
    ) -> Dict[str, Any]:
        pdir = self.project_mgr._project_dir(project_id)
        fdir = pdir / "分镜预览图_每2秒"
        clean_items: List[Dict[str, Any]] = []
        for it in items:
            fn = (it.get("filename") or "").strip()
            fb = (it.get("feedback") or "").strip()
            ref_ov = (it.get("ref_override") or "").strip() or None
            if not fn or not fb:
                continue
            target = self.project_mgr._frame_path(project_id, fn)
            if ref_ov:
                self.project_mgr._frame_path(project_id, ref_ov)
            if not target.exists():
                raise FileNotFoundError(f"分镜图不存在：{fn}")
            clean_items.append({"filename": fn, "feedback": fb, "ref_override": ref_ov})
        if not clean_items:
            raise ValueError("请至少为一张选中的分镜图填写修改意见。")

        # Backup all target frames before starting
        for it in clean_items:
            self.project_mgr.backup_frame(project_id, it["filename"])

        workers = max(1, min(4, int(max_concurrency or 4)))

        async def _run_batch_refine(job: JobState):
            cfg = self.cfg_mgr.load()
            meta = self.project_mgr.load_meta(project_id)
            skill_dir = Path(cfg.get("skill_dir", "/Users/watson/.gemini/config/skills/short-video-production"))
            script = skill_dir / "scripts" / "gen_storyboard_images.py"
            total = len(clean_items)
            done_cnt = 0
            failed: List[str] = []
            sem = asyncio.Semaphore(workers)

            self.emit(project_id, "INFO", f"开始批量精修 {total} 张分镜图（{workers} 并发，旧版均已备份至 _history）...")
            self.update_progress(project_id, job, 0, total, label=f"批量精修中：0/{total} 张（{workers} 并发）")

            async def _one(it: Dict[str, Any]):
                nonlocal done_cnt
                fn = it["filename"]
                fb = it["feedback"]
                ref_ov = it["ref_override"]
                target = fdir / fn
                ref_path = (fdir / ref_ov) if ref_ov else target
                edit_prompt = await self._review_frame_edit(project_id, fn, ref_path, fb)
                cmd = [
                    "python3",
                    str(script),
                    "--single",
                    "--ref",
                    str(ref_path),
                    "--out",
                    str(target),
                    "--model",
                    meta.get("image_model", "gpt-image-2.6-sunburst"),
                    "--prompt",
                    edit_prompt,
                ]
                async with sem:
                    if job.status == "cancelled":
                        return
                    self.emit(project_id, "INFO", f"开始重绘 {fn}：{fb[:80]}")
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    job.procs.append(proc)
                    assert proc.stdout is not None
                    last_line = ""
                    while True:
                        raw = await proc.stdout.readline()
                        if not raw:
                            break
                        ln = raw.decode("utf-8", errors="replace").strip()
                        if ln:
                            last_line = ln
                            self.emit(project_id, "LOG", f"[{fn}] {ln[:220]}")
                    rc = await proc.wait()
                    if proc in job.procs:
                        job.procs.remove(proc)
                    if job.status == "cancelled":
                        return
                    done_cnt += 1
                    if rc != 0:
                        failed.append(f"{fn} ({last_line[:80] or f'exit {rc}'})")
                        self.emit(project_id, "ERROR", f"[{done_cnt}/{total}] {fn} 重绘失败")
                    else:
                        self.emit(project_id, "INFO", f"[{done_cnt}/{total}] {fn} 重绘完成 ✓")
                    self.update_progress(
                        project_id,
                        job,
                        done_cnt,
                        total,
                        label=f"批量精修进度：{done_cnt}/{total} 张",
                        refresh=True,
                    )

            await asyncio.gather(*(_one(it) for it in clean_items))
            if job.status == "cancelled":
                return
            if failed:
                raise RuntimeError(f"批量精修完成 {total - len(failed)}/{total} 张，失败 {len(failed)} 张：" + "；".join(failed))

        return self._start_bg(project_id, f"批量精修 {len(clean_items)} 张分镜图", _run_batch_refine)

    # ---------- Step 3b: Single-frame refinement ----------
    def trigger_refine_frame(
        self,
        project_id: str,
        filename: str,
        feedback: str,
        ref_override: Optional[str] = None,
        use_agent: bool = False,
    ) -> Dict[str, Any]:
        pdir = self.project_mgr._project_dir(project_id)
        target = self.project_mgr._frame_path(project_id, filename)
        if ref_override:
            self.project_mgr._frame_path(project_id, ref_override)
        if not target.exists():
            raise FileNotFoundError(f"Frame not found: {filename}")
        self.project_mgr.backup_frame(project_id, filename)

        if use_agent:
            prompt = (
                f"用户在网页端针对单帧 `{filename}` 提出修改意见：{feedback}\n"
                f"（旧版本已自动备份至 `_history/`）。请调用 `gen_storyboard_images.py --single` 以"
                f"{ref_override or filename} 为参考图局部精修 `{target}`，完成后目检确认符合要求且为纯 RGB24 PNG。只修改这一张，不要动其他帧。"
            )
            return self._start_bg(project_id, f"Agent精修 {filename}", lambda job: self._run_agy(job, project_id, prompt))

        # Direct ultra-fast single-frame redraw (~25s) using skill script!
        async def _direct_redraw(job: JobState):
            cfg = self.cfg_mgr.load()
            meta = self.project_mgr.load_meta(project_id)
            skill_dir = Path(cfg.get("skill_dir", "/Users/watson/.gemini/config/skills/short-video-production"))
            script = skill_dir / "scripts" / "gen_storyboard_images.py"
            ref_path = (pdir / "分镜预览图_每2秒" / ref_override) if ref_override else target
            edit_prompt = await self._review_frame_edit(project_id, filename, ref_path, feedback)
            cmd = [
                "python3",
                str(script),
                "--single",
                "--ref",
                str(ref_path),
                "--out",
                str(target),
                "--model",
                meta.get("image_model", "gpt-image-2.6-sunburst"),
                "--prompt",
                edit_prompt,
            ]
            self.emit(project_id, "INFO", f"正在单帧重绘 {filename}（旧版已自动备份，可随时回滚）...")
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            job.proc = proc
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                ln = raw.decode("utf-8", errors="replace").strip()
                if ln:
                    self.emit(project_id, "LOG", ln)
            rc = await proc.wait()
            if rc != 0 and job.status != "cancelled":
                raise RuntimeError(f"单帧重绘失败 (exit {rc})")

        return self._start_bg(project_id, f"单帧精修 {filename}", _direct_redraw)

    # ---------- Step 4: Generate video segments ----------
    def trigger_videos(self, project_id: str, model: Optional[str] = None) -> Dict[str, Any]:
        ctx = self._context_block(project_id)
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        if model and model.strip():
            strategy = dict(meta.get("video_strategy") or {})
            strategy["video_model"] = model.strip()
            meta["video_strategy"] = strategy
            self.project_mgr.save_meta(project_id, meta)
            ctx = self._context_block(project_id)
        selected_model = (meta.get("video_strategy") or {}).get("video_model") or "按分段策略自动选择"
        chosen_plan = meta.get("selected_plan_title") or ""
        plan_rule = (
            f"0. **严格按用户在网页端选定的执行方案执行**：`{chosen_plan}`；\n"
            if chosen_plan
            else ""
        )
        prompt = (
            f"用户已确认全部分镜预览图，现在进入【阶段5：全片 AI 视频分段生成与音画质检】。\n"
            f"请严格按以下规范执行：\n"
            f"{plan_rule}"
            f"1. 确保所有选用的分镜图均为纯 RGB24 PNG（无透明通道）；\n"
            f"2. 在整句/整段结束处拆分，视频模型选择为 `{selected_model}`。如果不是“按分段策略自动选择”，所有全片 AI 分段统一使用该模型；如果是自动选择，则尽量贴近 30 秒满额走 `{(meta.get('video_strategy') or {}).get('job_model', 'seedance-2.5-job-w')}`，尾段剩余秒数走 `{(meta.get('video_strategy') or {}).get('sec_model', 'seedance-2.5-sec-a')}`。执行前必须读取 config.json 中该模型的时长、分辨率、参考图数量和媒体数限制，按模型约束构建 video_plan.json；\n"
            f"3. 编写 `{pdir}/video_plan.json`：视觉与运镜指令用纯英文，仅中文口播台词放在引号内，禁止朗读英文或画面标签，明确说明 Audio 1 仅做静音音色参考绝不串词，数字如 2035 写作汉字二零三五；\n"
            f"4. 调用 `gen_video.py run --parallel` 并发提交生成全部视频分段到 `{pdir}/成片_Seedance2.5/`；\n"
            f"5. 每段下载后自动用 ffmpeg 抽音频并听审检查发音、串词、完整性，以及抽关键帧目检；将每段质检结论写入 `project.json` 的 `segment_notes` 字段。\n"
            f"**注意：本步先输出各分段视频供用户在网页端逐段试看，暂不自动合并上传（用户点确认后再合并）**。\n\n项目配置：\n{ctx}"
        )
        return self._start_bg(project_id, "并发生成视频分段", lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 4b: Refine a single video segment ----------
    def trigger_refine_segment(
        self,
        project_id: str,
        segment_name: str,
        feedback: str,
        model_override: Optional[str] = None,
        patch_mode: str = "full",
    ) -> Dict[str, Any]:
        pdir = self.project_mgr._project_dir(project_id)
        meta = self.project_mgr.load_meta(project_id)
        ctx = self._context_block(project_id)
        mode_hint = (
            "用户希望【省钱局部补修】（例如仅用 seedance-2.5-sec-a 补出开头/结尾有问题的 5-8 秒并在关键帧硬切处与原段无问题部分无缝拼接，节省整段重跑费）"
            if patch_mode == "patch"
            else "用户希望【重跑本段】"
        )
        strategy = meta.get("video_strategy") or {}
        default_model = strategy.get("video_model") or ""
        effective_model = model_override or default_model
        model_hint = f"指定模型：`{effective_model}`。" if effective_model else ""
        prompt = (
            f"用户在网页端试看视频分段 `{segment_name}` 后提出修改意见：{feedback}\n"
            f"{mode_hint} {model_hint}\n"
            f"请先将原 `{segment_name}.mp4` 备份到同目录 `_history/`，然后仅针对 `{segment_name}` 调整提示词/素材并重新生成（若需重提交请清理该段的旧 state 文件，切勿重跑其他已合格的分段！），"
            f"出片后做音频听审和关键帧目检，覆盖更新 `{segment_name}.mp4` 并更新 `project.json` 的 `segment_notes`。\n\n项目配置：\n{ctx}"
        )
        return self._start_bg(project_id, f"精修视频分段 {segment_name}", lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 5: Merge final MP4 with balanced loudness ----------
    def trigger_dub(self, project_id: str, block_index: Optional[int] = None):
        from .hybrid_voice import prepare
        async def dub(job):
            await prepare(self, job, project_id, selected=block_index, regenerate=block_index is not None)
        return self._start_bg(project_id, 'CosyVoice3 本机配音与音画校准', dub)

    def trigger_merge_final(
        self,
        project_id: str,
        segment_rel_paths: List[str],
        auto_upload_callback: Optional[Callable[[Path], Coroutine[Any, Any, None]]] = None,
    ) -> Dict[str, Any]:
        if not segment_rel_paths:
            raise ValueError("请至少选择一个视频分段进行合并。")

        async def _merge(job: JobState):
            cfg = self.cfg_mgr.load()
            ffmpeg = cfg.get("ffmpeg_bin", "/Users/watson/.local/bin/ffmpeg")
            pdir = self.project_mgr._project_dir(project_id)
            raw_inputs = [self.project_mgr.resolve_project_file(project_id, rp) for rp in segment_rel_paths]
            # Safety guard: never accidentally re-merge previous final outputs or raw talking_packed into a new final!
            inputs = [
                p for p in raw_inputs
                if "完整" not in p.name
                and "final" not in p.name.lower()
                and p.name != "talking_packed.mp4"
                and not p.name.startswith("00_")
            ]
            if not inputs:
                raise ValueError("所选分段均非有效正片片段（已自动排除旧版完整成片与未切分原片）。")
            if len(inputs) != len(raw_inputs):
                self.emit(project_id, "WARN", f"已自动过滤 {len(raw_inputs) - len(inputs)} 个非正片文件（旧版完整成片/未切分原片），仅合并 {len(inputs)} 个有效正片分段。")
            out_dir = inputs[0].parent
            from .hybrid_voice import FOLDER, prepare, worker, check_mux
            hybrid_merge = any((pdir / FOLDER).resolve() in p.parents for p in inputs)
            if hybrid_merge:
                out_dir = pdir / FOLDER
                expected = [out_dir / b['output_filename'] for b in self.project_mgr.get_project_detail(project_id)['hybrid']['blocks']]
                if inputs != expected:
                    raise ValueError('混合时间轴缺段、错序或混入旧版本，请先补齐对应的出镜和动效片段。')
                inputs = await prepare(self, job, project_id, complete=True)
            import uuid
            norm_dir = out_dir / ('_norm_' + uuid.uuid4().hex)
            norm_dir.mkdir(parents=True, exist_ok=False)
            mode_tag = "混合720P" if "混合" in out_dir.name else "全片AI"
            ts_tag = time.strftime("%m%d_%H%M")
            final_out = out_dir / f"完整成片_{mode_tag}_{ts_tag}.mp4"
            if final_out.exists():
                final_out = out_dir / f"完整成片_{mode_tag}_{time.strftime('%m%d_%H%M%S')}.mp4"
            # The selected cover is a video opening frame, not only a publishing image.
            # It is resolved before merge and prepended after the normal timeline passes.
            meta = self.project_mgr.load_meta(project_id)
            selected_cover = (meta.get('publish') or {}).get('selected_cover') or ''
            cover_path = None
            if selected_cover:
                try:
                    cover_path = self.project_mgr.resolve_project_file(project_id, selected_cover)
                except Exception:
                    cover_path = None
            if not cover_path or not cover_path.is_file():
                raise ValueError('合并前必须先生成并选定主封面：请到「封面与发布」生成封面并点击「设为视频首帧」。')

            norm_files: List[Path] = []
            total_steps = len(inputs) + 1
            self.update_progress(project_id, job, 0, total_steps, label=f"准备合并 {len(inputs)} 个分段...")
            for idx, src in enumerate(inputs, 1):
                self.emit(project_id, "INFO", f"[{idx}/{len(inputs)}] 分析响度并统一编码：{src.name}")
                # Detect mean volume
                p_vol = await asyncio.create_subprocess_exec(
                    ffmpeg, "-hide_banner", "-i", str(src), "-af", "volumedetect", "-f", "null", "-",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                )
                out_v, _ = await p_vol.communicate()
                txt = out_v.decode("utf-8", errors="replace")
                m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", txt)
                mean_db = float(m.group(1)) if m else -16.5
                gain_db = max(-6.0, min(8.0, round(-16.2 - mean_db, 1)))
                self.emit(project_id, "LOG", f"  原均响 {mean_db:.1f} dB → 补偿 {gain_db:+.1f} dB (目标 -16.2 dB)")

                dst = norm_dir / f"{idx:02d}_{src.stem}.mp4"
                p_enc = await asyncio.create_subprocess_exec(
                    ffmpeg, "-hide_banner", "-y", "-i", str(src),
                    "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p",
                    "-c:v", "libx264", "-crf", "17", "-preset", "fast",
                    "-af", f"volume={gain_db:+.1f}dB,alimiter=limit=0.95",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                    str(dst),
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                )
                job.proc = p_enc
                await p_enc.communicate()
                if p_enc.returncode != 0:
                    raise RuntimeError(f"分段 {src.name} 标准化编码失败")
                norm_files.append(dst)
                self.update_progress(project_id, job, idx, total_steps, label=f"已标准化 {idx}/{len(inputs)} 段，准备最终拼接...")

            self.emit(project_id, "INFO", f"正在无缝拼接 {len(norm_files)} 段为本地完整成片...")
            cmd = [ffmpeg, "-hide_banner", "-y"]
            for nf in norm_files:
                cmd.extend(["-i", str(nf)])
            fc_in = "".join(f"[{i}:v][{i}:a]" for i in range(len(norm_files)))
            fc = f"{fc_in}concat=n={len(norm_files)}:v=1:a=1[v][a]"
            cmd.extend([
                "-filter_complex", fc,
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                str(norm_dir / 'joined.mp4'),
            ])
            p_cat = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            job.proc = p_cat
            await p_cat.communicate()
            if p_cat.returncode != 0:
                raise RuntimeError("ffmpeg 拼接完整成片失败")

            joined = norm_dir / 'joined.mp4'
            if hybrid_merge:
                streams = await worker(job, ffmpeg, [dict(source=f, probe_only=True) for f in inputs + [joined]])
                check_mux(streams[-1], sum(s['video'] for s in streams[:-1]))
            if job.status == 'cancelled' or final_out.exists():
                raise RuntimeError('任务已取消或目标文件已存在，未覆盖原片')
            joined.rename(final_out)
            # Prefix the selected cover as a two-second silent opening card. Keep the
            # pre-cover merge artifact out of the final list and retain the source cover.
            with_cover = final_out.with_name(final_out.stem + '_含封面首帧.mp4')
            await prepend_cover_frame(ffmpeg, cover_path, final_out, with_cover, duration=2.0)
            final_out.unlink(missing_ok=True)
            with_cover.rename(final_out)
            shutil.rmtree(norm_dir, ignore_errors=True)
            size_mb = round(final_out.stat().st_size / (1024 * 1024), 2)
            self.update_progress(project_id, job, total_steps, total_steps, label=f"本地完整成片已生成 ({size_mb} MB)", refresh=True)
            self.emit(project_id, "INFO", f"✅ 本地完整成片已生成：{final_out.name} ({size_mb} MB)，可直接在线试看或下载到本地！", {"refresh": True})

            if auto_upload_callback:
                try:
                    await auto_upload_callback(final_out)
                except Exception as we:
                    self.emit(project_id, "WARN", f"微云上传未成功（不影响本地成片下载）：{we}", {"refresh": True})

        return self._start_bg(project_id, "合并本地完整成片 (MP4)", _merge)

    # ---------- Step 6a: Generate 3-Platform Publishing Copy (XHS / WeChat Channels / Douyin) ----------
    def trigger_publish_copy(self, project_id: str, extra_hint: str = "") -> Dict[str, Any]:
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        hint_line = f"\n用户补充要求：{extra_hint.strip()}" if extra_hint.strip() else ""
        prompt = (
            f"请基于本项目（`{pdir}`）的口播稿与分镜方案，专门针对【小红书号】【微信视频号】【抖音号】三个平台分别撰写高点击率、高转化的发布文案，"
            f"并**直接写入 `{pdir}/project.json` 的 `publish.platforms` 字段**（保留 `project.json` 中其他所有字段完全不变！）。\n\n"
            f"写入的 JSON 结构必须严格为：\n"
            f'```json\n"platforms": {{\n'
            f'  "xiaohongshu": {{"title": "≤20字实用主题标题", "body": "分段清晰、真诚专业、适合深圳家长的干货正文", "tags": "#深圳家长 #少儿科创 ...", "pinned_comment": "补充一个操作步骤或留空"}},\n'
            f'  "wechat_channels": {{"title": "权威克制适合朋友圈转发的标题", "body": "走心有信任感的短视频描述", "tags": "#深圳教育 #AI素养 ...", "pinned_comment": "补充案例背景或留空"}},\n'
            f'  "douyin": {{"title": "强钩子反差悬念标题", "body": "短句高节奏易读正文", "tags": "#深圳 #AI教育 ...", "pinned_comment": "补充实用要点或留空"}}\n'
            f"}}\n```\n"
            "标题、正文、标签和置顶评论均不得出现私信、加微信、保奖、稳进等话术。无新增信息时置顶评论填空字符串。"
            f"{hint_line}\n\n口播稿参考：\n{meta.get('script', '')}"
        )
        return self._start_bg(project_id, "生成三平台发布文案（小红书/视频号/抖音）", lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 6b: Generate High-CTR Video Covers (default 2 variants + style reference image) ----------
    def trigger_generate_covers(
        self,
        project_id: str,
        hook_text: str = "",
        no_person: bool = True,
        count: int = 2,
        style_ref_id: Optional[str] = "cover_ref_default",
    ) -> Dict[str, Any]:
        meta = self.project_mgr.load_meta(project_id)
        pdir = self.project_mgr._project_dir(project_id)
        cover_dir = pdir / "封面"
        cover_dir.mkdir(parents=True, exist_ok=True)
        count = max(1, min(4, int(count or 2)))

        # Resolve cover style reference image (user uploaded or built-in default style)
        style_ref_item = None
        if style_ref_id and style_ref_id != "none":
            style_ref_item = self.asset_mgr.get_item("cover_refs", style_ref_id)
            if not style_ref_item:
                all_refs = self.asset_mgr.list_all().get("cover_refs", [])
                style_ref_item = next((x for x in all_refs if x.get("is_default")), all_refs[0] if all_refs else None)

        person_rule = (
            "【严格无人物要求】封面绝对不要出现任何人物形象或人脸，纯靠高冲击力3D大字排版、红蓝信任胶囊标签、真实温暖桌面作品/道具与图标吸引家长点击！"
            if no_person
            else f"如需带讲师人物，请严格以 `{pdir}/分镜预览图_每2秒/01_00m00s.png` 为参考锁定五官和服装。"
        )
        hook_rule = (
            f"用户指定主钩子/设计要求：{hook_text.strip()}"
            if hook_text.strip()
            else "请自动提炼本条口播稿最戳深圳家长痛点的超强主钩子（顶部短引子 + 2行超大主标题 + 副标题胶囊 + 2个权威标签 + 底部内容摘要）。"
        )
        if style_ref_item and style_ref_item.get("abs_path"):
            style_rule = (
                f"- **【核心风格参考图（必须强参考）】**：`{style_ref_item['abs_path']}`（名称：{style_ref_item['name']}）\n"
                f"  * 调用 `gen_storyboard_images.py` 生成每一套封面时，**必须将该参考图作为 `ref_image` / `--ref` 传入**，高度复刻其视觉构图、字体质感、高饱和配色层级与爆款教育干货海报氛围；\n"
                f"  * 严格继承参考图的版式基因：顶部白边红字反问/反转气泡 + 超大 3D 立体描边亮黄金色简体大字主标 + 白底黑黄副标题胶囊 + 红蓝双色权威信任标签 + 下半屏明亮暖木桌面的真实作品/设备/手绘笔记实物道具 + 底部深色圆角提示条；\n"
                f"  * **严禁照抄参考图里的旧文字或无关道具**！所有文字、数字、标签、手机屏幕内容与桌面道具必须 **100% 替换为当前本项目的真实主题与口播核心卖点**！\n"
                f"- **仅生成 {count} 套精品方案供对比选优**（控制生图成本）：A 版「经典原味高饱和爆款版（高度贴合参考图光影、金黄立体大字与明亮桌面实物感）」、B 版「强对比变体版（保留同级高点击率排版结构，微调主标配色/桌面核心道具构图视角以提供清晰对比选择）」。"
            )
        else:
            style_rule = (
                f"- **仅生成 {count} 套不同视觉风格供对比选择**：A 版「亮黄3D大字+红蓝胶囊+明亮实物桌面爆款教育风」、B 版「深海蓝金强反差权威数据海报风」。"
            )

        prompt = (
            f"请为本项目（`{pdir}`）设计并并发生成 **{count} 套高点击率竖屏 9:16 视频封面（1152×2048，纯 RGB24 PNG）**，"
            f"保存到 `{cover_dir}/` 目录（命名为 `cover_A_风格名.png`、`cover_B_风格名.png` 等），同时兼顾小红书/视频号/抖音 3:4 居中安全裁切区（核心大字与关键道具集中在画面中上部安全区，避免被平台 UI 遮挡！）。\n\n"
            f"- {person_rule}\n"
            f"- {hook_rule}\n"
            f"{style_rule}\n"
            f"- 必须调用 `gen_storyboard_images.py`（使用配置中的生图模型 `{meta.get('image_model', 'gpt-image-2.6-sunburst')}`，并发执行）生成；**严禁使用 PIL/ImageMagick/HTML/代码脚本自绘纯色卡片冒充或覆盖 AI 封面**，也严禁用未看图的 OCR 脚本盲改覆盖！\n"
            f"- 生成后将首张封面相对路径（如 `封面/cover_A_xxx.png`）写入 `project.json` 的 `publish.selected_cover`（若尚未选定）。\n\n"
            f"口播稿参考：\n{meta.get('script', '')}"
        )
        return self._start_bg(project_id, f"并发生成 {count} 套视频封面", lambda job: self._run_agy(job, project_id, prompt))

    # ---------- Step 6c: Refine a single cover ----------
    def trigger_refine_cover(self, project_id: str, rel_path: str, feedback: str) -> Dict[str, Any]:
        target = self.project_mgr.resolve_project_file(project_id, rel_path)
        self.project_mgr.backup_cover(project_id, rel_path)

        async def _redraw_cover(job: JobState):
            cfg = self.cfg_mgr.load()
            meta = self.project_mgr.load_meta(project_id)
            skill_dir = Path(cfg.get("skill_dir", "/Users/watson/.gemini/config/skills/short-video-production"))
            script = skill_dir / "scripts" / "gen_storyboard_images.py"
            edit_prompt = (
                f"基于参考封面图，保留整体高级排版和 3:4 居中安全区，严格按以下意见局部修改：{feedback}。"
                f"{CONTENT_RULE}参考图已有的诱导互动元素也要去除，确保简体中文清晰无错字，无水印。"
            )
            cmd = [
                "python3",
                str(script),
                "--single",
                "--ref",
                str(target),
                "--out",
                str(target),
                "--model",
                meta.get("image_model", "gpt-image-2.6-sunburst"),
                "--prompt",
                edit_prompt,
            ]
            self.emit(project_id, "INFO", f"正在按意见重绘封面 {target.name}（旧版已备份至 _history）...")
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            job.proc = proc
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                ln = raw.decode("utf-8", errors="replace").strip()
                if ln:
                    self.emit(project_id, "LOG", ln)
            rc = await proc.wait()
            if rc != 0 and job.status != "cancelled":
                raise RuntimeError(f"封面重绘失败 (exit {rc})")

        return self._start_bg(project_id, f"精修封面 {target.name}", _redraw_cover)

    # ---------- Hybrid 720P Mode: Render 720P Motion Clips (¥0) + Single Packed Talking AI Call + Jianying ZIP ----------
    def trigger_hybrid_render(
        self,
        project_id: str,
        motion_only: bool = False,
        sec_per_frame: float = 2.0,
        motion_style: str = "smooth_push",
    ) -> Dict[str, Any]:
        async def _run_hybrid(job: JobState):
            cfg = self.cfg_mgr.load()
            ffmpeg = cfg.get("ffmpeg_bin", "/Users/watson/.local/bin/ffmpeg")
            detail = self.project_mgr.get_project_detail(project_id)
            pdir = self.project_mgr._project_dir(project_id)
            hdir = pdir / "混合省钱素材"
            hdir.mkdir(parents=True, exist_ok=True)
            hybrid = detail["hybrid"]
            blocks = hybrid["blocks"]

            # Step A: Render ALL non-talking motion blocks locally in crisp 720x1280 @ 24fps (¥0.00!)
            motion_blocks = [b for b in blocks if b["mode"] == "motion"]
            from .hybrid_voice import require_lines
            require_lines(motion_blocks)
            self.emit(
                project_id,
                "INFO",
                f"【极省混合模式 720P】共 {len(motion_blocks)} 段代码动效（零视频 Token 费）+ {hybrid['talking_blocks']} 段真人口播（合计约 {hybrid['packed_talking_sec']}s）",
            )
            for b in motion_blocks:
                frame_paths = []
                for fr in b["frames"]:
                    fp = pdir / "分镜预览图_每2秒" / fr["filename"]
                    clean_fp = fp.with_name(f"{fp.stem}_clean.png")
                    frame_paths.append(clean_fp if clean_fp.exists() else fp)
                out_mp4 = hdir / b["output_filename"]
                self.emit(project_id, "INFO", f"正在渲染 720P 动效段：{out_mp4.name}（{len(frame_paths)} 帧）...")
                await render_motion_block_720p(
                    ffmpeg_bin=ffmpeg,
                    frame_paths=frame_paths,
                    output_mp4=out_mp4,
                    sec_per_frame=(b['duration_sec'] / b['frame_count'] if b.get('duration_locked') else sec_per_frame),
                    motion_style=motion_style,
                    log_cb=lambda m: self.emit(project_id, "LOG", m),
                )

            if motion_blocks:
                from .hybrid_voice import prepare
                dubbed = await prepare(self, job, project_id)
                for block, clip in zip(motion_blocks, dubbed):
                    block['dubbed_path'] = clip

            # Step B: If not motion_only, pack ALL talking blocks into ONE single dry-voice Seedance 720P call!
            talking_blocks = [b for b in blocks if b["mode"] == "talking"]
            if not motion_only and talking_blocks:
                packed_sec = hybrid["packed_talking_sec"]
                rec_model = (detail.get("video_strategy") or {}).get("talking_model") or hybrid["recommended_model"]
                est_cost = hybrid["estimated_ai_cost"]
                packed_out = hdir / f"00_口播合集原片_{packed_sec}s.mp4"
                ctx = self._context_block(project_id)

                tb_lines = []
                for idx_t, tb in enumerate(talking_blocks, 1):
                    fns = ", ".join(fr["filename"] for fr in tb["frames"])
                    tb_lines.append(
                        f"  - 口播段 {idx_t}（目标导出 {tb['output_filename']}，约 {tb['duration_sec']}s，原时间 {tb['start_label']}–{tb['end_label']}，对应参考图：{fns}）"
                    )
                tb_desc = "\n".join(tb_lines)

                prompt = (
                    f"请为本项目执行【极省混合模式 · 单次打包真人口播 720P 生成】！\n"
                    f"我们要把全片所有真人口播片段打包在 **1 次 `{rec_model}`（720p，总时长 {packed_sec} 秒，预计仅 ¥{est_cost}）** 调用中一次性生成，严禁浪费钱生成非口播画面！\n\n"
                    f"需要打包进这 1 次 {packed_sec}s 视频中的真人口播段如下：\n{tb_desc}\n\n"
                    f"关键制作铁律：\n"
                    f"1. **纯干声无背景音乐**：Prompt 中必须明确要求 `NO background music, pure clean studio dry Mandarin male voice only`（方便用户后续在剪映统一加 BGM 并和自己录制的音频无缝衔接）；\n"
                    f"2. **克隆讲师本人 5 秒干声音色**（Audio 1 仅作静音音色参考，严禁串入 Audio 1 原词）；\n"
                    f"3. **每段口播之间留 0.5 秒清晰停顿与切换**，严格按 `视频拍摄与分镜方案.md` 中对应时间点的精确中文台词写入引号内，总参考图不超过 9 张；\n"
                    f"4. 编写 `{pdir}/video_plan_talking_packed.json`（仅 1 个段名 `talking_packed`），调用 `gen_video.py run --model {rec_model} --resolution 720p --segments talking_packed --voice-ref <5s干声> --out-dir {hdir}`；\n"
                    f"5. 下载完成后，把生成的 `{hdir}/talking_packed.mp4` 复制一份命名为 `{packed_out}`，并用 ffmpeg 抽音频听审确认全部口播无错音、无串词。\n\n"
                    f"项目配置：\n{ctx}"
                )
                self.emit(project_id, "INFO", f"正在启动 Antigravity 打包生成 {packed_sec}s 纯干声真人口播（{rec_model} · 预计 ¥{est_cost}）...")
                await self._run_agy(job, project_id, prompt)

                raw_packed = hdir / "talking_packed.mp4"
                src_packed = packed_out if packed_out.exists() else raw_packed
                if src_packed.exists():
                    if not packed_out.exists():
                        shutil.copy2(src_packed, packed_out)
                    self.emit(project_id, "INFO", "正在按静默停顿自动切分为带序号的独立口播片段...")
                    await split_packed_talking_video(
                        ffmpeg_bin=ffmpeg,
                        packed_mp4=packed_out,
                        talking_blocks=talking_blocks,
                        out_dir=hdir,
                        log_cb=lambda m: self.emit(project_id, "LOG", m),
                    )
                else:
                    self.emit(project_id, "WARN", "未检测到打包口播视频文件，已跳过自动切分（请检查上方日志）。")

            # Step C: Build Jianying ready-to-import ZIP bundle
            meta = self.project_mgr.load_meta(project_id)
            sel_cov = (meta.get("publish") or {}).get("selected_cover")
            cov_path = None
            if sel_cov:
                try:
                    cov_path = self.project_mgr.resolve_project_file(project_id, sel_cov)
                except Exception:
                    cov_path = None
            zip_p = build_jianying_bundle(pdir, meta, hybrid, cov_path)
            self.emit(project_id, "INFO", f"📦 剪映素材包已打包完成：{zip_p.name}（统一 720×1280 @ 24fps）")

        label = '720P动效、本机配音与同步检查' if motion_only else '混合模式：动效配音与同步检查 + 口播AI'
        return self._start_bg(project_id, label, _run_hybrid)
