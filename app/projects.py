import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from .motion_engine import compute_hybrid_blocks

SKIP_DIRS = {
    "_studio",
    "short-video-production-skill",
    "MiniMax-H3 视频生成 - 幻灵AI_files",
    "视频通用协议接入 - 幻灵AI_files",
    "分镜预览图",
    "分镜预览图_每2秒",
    "成片分段",
    "成片对比_HappyWan",
    "成片对比_Seedance2.5",
}


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", "_", name.strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    # Cap UTF-8 byte length safely (macOS APFS max 255 bytes; leave room for timestamp suffix)
    if len(cleaned.encode("utf-8")) > 120:
        out = []
        used = 0
        for ch in cleaned:
            b = len(ch.encode("utf-8"))
            if used + b > 120:
                break
            out.append(ch)
            used += b
        cleaned = "".join(out).strip("._ ")
    return cleaned or f"视频项目_{int(time.time())}"


class ProjectManager:
    def __init__(self, workspace_root: Path):
        self.workspace_root = Path(workspace_root).expanduser().resolve()

    def _project_dir(self, project_id: str) -> Path:
        if (not project_id or project_id.startswith(".") or project_id.casefold() == "_studio"
                or project_id in SKIP_DIRS or "/" in project_id or "\\" in project_id
                or ".." in project_id or "\x00" in project_id):
            raise ValueError("Invalid project id")
        p = (self.workspace_root / project_id).resolve()
        if p.parent != self.workspace_root or (self.workspace_root / project_id).is_symlink():
            raise ValueError("Path escapes workspace")
        return p

    def require_project(self, project_id: str) -> None:
        if not self._is_video_project_dir(self._project_dir(project_id)):
            raise FileNotFoundError("项目不存在")

    def _meta_path(self, pdir: Path) -> Path:
        return pdir / "project.json"

    def _is_video_project_dir(self, pdir: Path) -> bool:
        if not pdir.is_dir() or pdir.is_symlink() or pdir.name.startswith(".") or pdir.name in SKIP_DIRS:
            return False
        if (pdir / "project.json").exists():
            return True
        if (pdir / "视频拍摄与分镜方案.md").exists() or (pdir / "分镜预览图_每2秒").exists():
            return True
        return False

    def _discover_video_dirs(self, pdir: Path) -> List[Path]:
        dirs = [d for d in pdir.iterdir() if d.is_dir() and (d.name.startswith("成片") or d.name == "videos")]
        # Prefer Seedance / newest first
        dirs.sort(key=lambda d: (0 if "Seedance" in d.name else 1, -d.stat().st_mtime))
        return dirs

    def _scan_frames(self, pdir: Path, project_id: str) -> List[Dict[str, Any]]:
        fdir = pdir / "分镜预览图_每2秒"
        if not fdir.exists():
            return []
        manifest_map: Dict[str, Dict[str, Any]] = {}
        mpath = pdir / "storyboard_manifest.json"
        if mpath.exists():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                flist = mdata.get("frames", []) if isinstance(mdata, dict) else mdata
                for item in flist:
                    if isinstance(item, dict) and item.get("filename"):
                        manifest_map[item["filename"]] = item
            except Exception:
                pass

        # Collect numbered frames, prefer *_clean.png if exists? No, show main PNGs and mark clean if needed
        pngs = sorted(
            [p for p in fdir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.name.endswith("_clean.png")],
            key=lambda p: p.name,
        )
        hist_root = fdir / "_history"
        frames = []
        for idx, p in enumerate(pngs, 1):
            stem = p.stem
            # Parse time label like 01_00m00s -> 00:00
            m = re.search(r"(\d{2})m(\d{2})s", stem)
            time_label = f"{m.group(1)}:{m.group(2)}" if m else f"{(idx-1)*2:02d}s"
            versions = []
            hdir = hist_root / stem
            if hdir.exists():
                for hp in sorted(hdir.iterdir(), key=lambda x: x.name):
                    if hp.is_file() and hp.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        versions.append({
                            "filename": hp.name,
                            "url": f"/api/projects/{quote(project_id)}/file/分镜预览图_每2秒/_history/{quote(stem)}/{quote(hp.name)}?t={int(hp.stat().st_mtime)}",
                            "mtime": int(hp.stat().st_mtime),
                        })
            frames.append({
                "index": idx,
                "filename": p.name,
                "time_label": time_label,
                "size": p.stat().st_size,
                "mtime": int(p.stat().st_mtime),
                "url": f"/api/projects/{quote(project_id)}/file/分镜预览图_每2秒/{quote(p.name)}?t={int(p.stat().st_mtime)}",
                "prompt": manifest_map.get(p.name, {}).get("prompt", ""),
                "history": versions,
            })
        return frames

    def _scan_videos(self, pdir: Path, project_id: str) -> Dict[str, Any]:
        segments = []
        finals = []
        seen_final_rel = set()

        def _classify_source_label(rel_dir: str, fname: str) -> str:
            low = f"{rel_dir}/{fname}".lower()
            if "混合" in low or "hybrid" in low:
                return "⚡ 极省混合 720P"
            if "全片ai" in low or "seedance" in low or "happywan" in low or "minimax" in low:
                return "💎 全片 AI 成片"
            return "🎬 本地完整成片"

        def _make_entry(rel_dir: str, mp4: Path) -> Dict[str, Any]:
            rel_path = f"{rel_dir}/{mp4.name}" if rel_dir else mp4.name
            return {
                "name": mp4.stem,
                "filename": mp4.name,
                "folder": rel_dir or "根目录",
                "rel_path": rel_path,
                "source_label": _classify_source_label(rel_dir, mp4.name),
                "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                "mtime": int(mp4.stat().st_mtime),
                "url": f"/api/projects/{quote(project_id)}/file/{quote(rel_path)}?t={int(mp4.stat().st_mtime)}",
            }

        # 1. Scan Full-AI video dirs (成片* / videos) for both segments and finals
        for vdir in self._discover_video_dirs(pdir):
            rel_dir = vdir.name
            for mp4 in sorted(vdir.glob("*.mp4"), key=lambda x: x.name):
                entry = _make_entry(rel_dir, mp4)
                if "完整" in mp4.name or "final" in mp4.name.lower():
                    if entry["rel_path"] not in seen_final_rel:
                        seen_final_rel.add(entry["rel_path"])
                        finals.append(entry)
                else:
                    segments.append(entry)

        # 2. Scan Hybrid 720P output folder (混合省钱素材/) for merged final videos!
        hdir = pdir / "混合省钱素材"
        if hdir.is_dir():
            for mp4 in sorted(hdir.glob("*.mp4"), key=lambda x: x.name):
                if "完整" in mp4.name or "final" in mp4.name.lower():
                    entry = _make_entry("混合省钱素材", mp4)
                    if entry["rel_path"] not in seen_final_rel:
                        seen_final_rel.add(entry["rel_path"])
                        finals.append(entry)

        # 3. Also scan any root-level *完整*.mp4 / *final*.mp4
        for mp4 in sorted(pdir.glob("*.mp4"), key=lambda x: x.name):
            if "完整" in mp4.name or "final" in mp4.name.lower():
                entry = _make_entry("", mp4)
                if entry["rel_path"] not in seen_final_rel:
                    seen_final_rel.add(entry["rel_path"])
                    finals.append(entry)

        finals.sort(key=lambda x: -x["mtime"])
        return {"segments": segments, "finals": finals}

    def _infer_stage(self, meta: Dict[str, Any], has_plan: bool, frames: List[Dict], videos: Dict[str, Any]) -> str:
        if meta.get("cos", {}).get("url"):
            return "cos_done"
        if meta.get("weiyun", {}).get("share_url"):
            return "weiyun_done"
        if videos["finals"]:
            return "final_ready"
        if videos["segments"]:
            return "video_review"
        if len(frames) >= 4:
            return "storyboard_review"
        if len(frames) >= 1:
            return "anchor_review"
        if has_plan:
            return "plan_review"
        return "draft"

    def _scan_covers(self, pdir: Path, project_id: str) -> List[Dict[str, Any]]:
        covers: List[Dict[str, Any]] = []
        seen = set()
        # Scan dedicated 封面/ or 封面图/ folders + root *封面*.png
        candidates: List[tuple] = []
        for sub in ("封面", "封面图", "covers"):
            cdir = pdir / sub
            if cdir.is_dir():
                for p in sorted(cdir.iterdir(), key=lambda x: x.name):
                    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        candidates.append((f"{sub}/{p.name}", p))
        for p in sorted(pdir.iterdir(), key=lambda x: x.name):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg") and ("封面" in p.name or "cover" in p.name.lower()):
                candidates.append((p.name, p))
        for rel, p in candidates:
            if rel in seen:
                continue
            seen.add(rel)
            covers.append({
                "filename": p.name,
                "rel_path": rel,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "mtime": int(p.stat().st_mtime),
                "url": f"/api/projects/{quote(project_id)}/file/{quote(rel)}?t={int(p.stat().st_mtime)}",
            })
        covers.sort(key=lambda x: -x["mtime"])
        return covers

    @staticmethod
    def _parse_plan_options(plan_md: str) -> List[Dict[str, Any]]:
        """Extract selectable video production options (e.g. 方案 A / 方案 B / 方案 C) from 视频拍摄与分镜方案.md."""
        if not plan_md:
            return []
        matches = list(re.finditer(r"^#{2,4}\s*(方案\s*[A-Za-z0-9一二三四]+[^\n]*)$", plan_md, flags=re.MULTILINE))
        options: List[Dict[str, Any]] = []
        for i, m in enumerate(matches):
            raw_title = re.sub(r"[*_`]+", "", m.group(1)).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(plan_md)
            section = plan_md[start:end]
            # Stop at next major heading or divider if present
            cut = re.search(r"^(?:---|##\s|###\s+(?!方案))", section, flags=re.MULTILINE)
            if cut:
                section = section[:cut.start()]
            # Extract price hint
            pm = re.search(r"¥\s*\d+(?:\.\d+)?", raw_title) or re.search(r"¥\s*\d+(?:\.\d+)?", section)
            cost_label = pm.group(0).replace(" ", "") if pm else ""
            # Infer video mode: hybrid_720p vs full_ai
            combined = f"{raw_title}\n{section[:500]}"
            is_hybrid = any(k in combined for k in ("混合", "极省", "hybrid_720p", "仅真人口播", "代码动效", "仅出真人"))
            video_mode = "hybrid_720p" if is_hybrid else "full_ai"
            # Build concise summary from first meaningful non-table lines
            summary_lines = []
            for ln in section.splitlines():
                s = ln.strip()
                if not s or s.startswith("|") or s.startswith(">") or s.startswith("---"):
                    continue
                s = re.sub(r"[*_`]+", "", s).lstrip("*-• ").strip()
                if s:
                    summary_lines.append(s)
                if len(summary_lines) >= 2:
                    break
            key_m = re.search(r"方案\s*([A-Za-z0-9一二三四]+)", raw_title)
            opt_key = f"plan_{key_m.group(1).lower()}" if key_m else f"plan_{i+1}"
            options.append({
                "key": opt_key,
                "title": raw_title,
                "cost_label": cost_label,
                "video_mode": video_mode,
                "mode_label": "仅真人口播走 AI + 代码动效" if video_mode == "hybrid_720p" else "全片 AI 视频模型直出",
                "summary": " ".join(summary_lines)[:180],
            })
        return options

    @staticmethod
    def _estimate_expected_frames(pdir: Path, plan_md: str) -> int:
        candidates = []
        if plan_md:
            # Count numbered rows in storyboard table like `| **01** | 00:00 |`
            rows = re.findall(r"^\|\s*\*{0,2}\d{2}\*{0,2}\s*\|\s*\d{2}:\d{2}\s*\|", plan_md, flags=re.MULTILINE)
            if len(rows) >= 2:
                candidates.append(len(rows))
            m = re.search(r"共\s*(\d+)\s*帧", plan_md)
            if m:
                candidates.append(int(m.group(1)))
        mpath = pdir / "storyboard_manifest.json"
        if mpath.exists():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                flist = mdata.get("frames", []) if isinstance(mdata, dict) else mdata
                if isinstance(flist, list) and len(flist) > 0:
                    candidates.append(len(flist))
            except Exception:
                pass
        return max(candidates) if candidates else 0

    @staticmethod
    def _default_publish() -> Dict[str, Any]:
        return {
            "selected_cover": "",
            "cover_prompt_note": "无需人物形象，竖屏 9:16 高点击率教育干货大字海报风格，重点数字与核心钩子大字突出，简洁无乱码，绝不出现私信字样",
            "platforms": {
                "xiaohongshu": {"title": "", "body": "", "tags": "", "pinned_comment": ""},
                "wechat_channels": {"title": "", "body": "", "tags": "", "pinned_comment": ""},
                "douyin": {"title": "", "body": "", "tags": "", "pinned_comment": ""},
            },
        }

    def load_meta(self, project_id: str) -> Dict[str, Any]:
        pdir = self._project_dir(project_id)
        if not pdir.exists():
            raise FileNotFoundError(f"Project not found: {project_id}")
        mpath = self._meta_path(pdir)
        if mpath.exists():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        else:
            meta = {
                "id": pdir.name,
                "title": pdir.name,
                "script": "",
                "avatar_id": None,
                "outfit_id": "outfit_keep",
                "voice_id": "voice_real_5s",
                "evidence_ids": [],
                "agent_model": "gemini-4-neon-high",
                "image_model": "gpt-image-2.6-sunburst",
                "video_strategy": {
                    "mode": "cost_optimal_30s",
                    "job_model": "seedance-2.5-job-w",
                    "sec_model": "seedance-2.5-sec-a",
                },
                "conversation_id": None,
                "created_at": int(pdir.stat().st_mtime),
                "updated_at": int(pdir.stat().st_mtime),
                "weiyun": {},
                "segment_notes": {},
                "estimated_cost": None,
            }
        meta["id"] = pdir.name
        pub = meta.get("publish") or {}
        default_pub = self._default_publish()
        merged_platforms = {}
        for k, dv in default_pub["platforms"].items():
            merged_platforms[k] = {**dv, **(pub.get("platforms", {}).get(k) or {})}
        meta["publish"] = {
            "selected_cover": pub.get("selected_cover", ""),
            "cover_prompt_note": pub.get("cover_prompt_note", default_pub["cover_prompt_note"]),
            "platforms": merged_platforms,
        }
        meta.setdefault("frame_modes", {})
        meta.setdefault("video_mode", "hybrid_720p")
        meta.setdefault("storyboard_grid_mode", "grid_4in1")
        meta.setdefault("selected_plan_option", "")
        meta.setdefault("selected_plan_title", "")
        meta.setdefault("video_strategy", {})
        meta["video_strategy"].setdefault("mode", "cost_optimal_30s")
        meta["video_strategy"].setdefault("job_model", "seedance-2.5-job-w")
        meta["video_strategy"].setdefault("sec_model", "seedance-2.5-sec-a")
        meta["video_strategy"].setdefault("video_model", "")
        meta["video_strategy"].setdefault("talking_model", "")
        meta.setdefault("cos", {})
        meta.setdefault("cos_files", {})
        return meta

    def save_meta(self, project_id: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        pdir = self._project_dir(project_id)
        pdir.mkdir(parents=True, exist_ok=True)
        meta["updated_at"] = int(time.time())
        tmp = self._meta_path(pdir).with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._meta_path(pdir))
        return meta

    def create_project(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_name = payload.get("folder_name") or payload.get("title") or ""
        folder_name = sanitize_folder_name(raw_name)
        pdir = self._project_dir(folder_name)
        if pdir.exists():
            folder_name = f"{folder_name}_{time.time_ns()}"
            pdir = self._project_dir(folder_name)
        pdir.mkdir(parents=True, exist_ok=False)
        (pdir / "分镜预览图_每2秒").mkdir(exist_ok=True)
        (pdir / "成片_Seedance2.5").mkdir(exist_ok=True)
        (pdir / "logs").mkdir(exist_ok=True)

        now = int(time.time())
        meta = {
            "id": folder_name,
            "title": (payload.get("title") or folder_name).strip(),
            "script": (payload.get("script") or "").strip(),
            "avatar_id": payload.get("avatar_id"),
            "outfit_id": payload.get("outfit_id") or "outfit_keep",
            "voice_id": payload.get("voice_id", "voice_real_5s"),
            "evidence_ids": payload.get("evidence_ids") or [],
            "agent_model": payload.get("agent_model") or "gemini-4-neon-high",
            "image_model": payload.get("image_model") or "gpt-image-2.6-sunburst",
            "storyboard_grid_mode": payload.get("storyboard_grid_mode") or "grid_4in1",
            "video_strategy": {
                "mode": "cost_optimal_30s",
                "job_model": "seedance-2.5-job-w",
                "sec_model": "seedance-2.5-sec-a",
                "video_model": "",
                "talking_model": "",
                **(payload.get("video_strategy") or {}),
            },
            "extra_requirements": (payload.get("extra_requirements") or "").strip(),
            "conversation_id": None,
            "created_at": now,
            "updated_at": now,
            "weiyun": {},
            "segment_notes": {},
            "estimated_cost": None,
        }
        self.save_meta(folder_name, meta)
        return self.get_project_detail(folder_name)

    def list_projects(self) -> List[Dict[str, Any]]:
        items = []
        for pdir in self.workspace_root.iterdir():
            if not self._is_video_project_dir(pdir):
                continue
            pid = pdir.name
            meta = self.load_meta(pid)
            plan_path = pdir / "视频拍摄与分镜方案.md"
            frames = self._scan_frames(pdir, pid)
            videos = self._scan_videos(pdir, pid)
            covers = self._scan_covers(pdir, pid)
            stage = self._infer_stage(meta, plan_path.exists(), frames, videos)
            sel_cov = meta.get("publish", {}).get("selected_cover")
            sel_cov_obj = next((c for c in covers if c["rel_path"] == sel_cov), covers[0] if covers else None)
            cover_url = sel_cov_obj["url"] if sel_cov_obj else (frames[0]["url"] if frames else None)
            pub_platforms = meta.get("publish", {}).get("platforms", {})
            has_publish_copy = any((v.get("title") or "").strip() for v in pub_platforms.values())
            items.append({
                "id": pid,
                "title": meta.get("title") or pid,
                "stage": stage,
                "frame_count": len(frames),
                "segment_count": len(videos["segments"]),
                "cover_count": len(covers),
                "has_publish_copy": has_publish_copy,
                "has_final": len(videos["finals"]) > 0,
                "cover_url": cover_url,
                "updated_at": meta.get("updated_at") or int(pdir.stat().st_mtime),
                "created_at": meta.get("created_at") or int(pdir.stat().st_mtime),
                "weiyun": meta.get("weiyun") or {},
                "cos": meta.get("cos") or {},
                "estimated_cost": meta.get("estimated_cost"),
                "agent_model": meta.get("agent_model", "gemini-4-neon-high"),
                "script_preview": (meta.get("script") or "")[:90],
            })
        items.sort(key=lambda x: -x["updated_at"])
        return items

    def get_project_detail(self, project_id: str) -> Dict[str, Any]:
        pdir = self._project_dir(project_id)
        meta = self.load_meta(project_id)
        plan_path = pdir / "视频拍摄与分镜方案.md"
        plan_md = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
        frames = self._scan_frames(pdir, project_id)
        videos = self._scan_videos(pdir, project_id)
        covers = self._scan_covers(pdir, project_id)
        stage = self._infer_stage(meta, bool(plan_md), frames, videos)
        if not meta["publish"]["selected_cover"] and covers:
            meta["publish"]["selected_cover"] = covers[0]["rel_path"]

        # Auto-infer talking vs motion modes per frame if not explicitly saved yet
        frame_modes = dict(meta.get("frame_modes") or {})
        mpath = pdir / "storyboard_manifest.json"
        ref_map: Dict[str, Any] = {}
        if mpath.exists():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                flist = mdata.get("frames", []) if isinstance(mdata, dict) else mdata
                for item in flist:
                    if isinstance(item, dict) and item.get("filename"):
                        ref_map[item["filename"]] = item.get("ref_image")
            except Exception:
                pass
        for fr in frames:
            fn = fr["filename"]
            if fn not in frame_modes:
                if fn.startswith("01_") or (ref_map.get(fn) and "01_00m00s" in str(ref_map.get(fn))):
                    frame_modes[fn] = "talking"
                else:
                    frame_modes[fn] = "motion"
            fr["mode"] = frame_modes[fn]

        hybrid_summary = compute_hybrid_blocks(frames, frame_modes, block_durations=meta.get('block_durations'))
        video_strategy = meta.get('video_strategy') or {}
        selected_talking_model = (video_strategy.get('talking_model') or '').strip()
        if selected_talking_model and hybrid_summary.get('talking_blocks'):
            hybrid_summary['recommended_model'] = selected_talking_model
            hybrid_summary['model_selection'] = '用户指定'
        else:
            hybrid_summary['model_selection'] = '按时长自动选择'
        from .hybrid_voice import assign_lines
        assign_lines(hybrid_summary['blocks'], plan_md, meta.get('script') or '', meta.get('motion_lines'))
        # Scan existing rendered hybrid 720P clips & Jianying bundle
        hdir = pdir / "混合省钱素材"
        hybrid_clips = []
        jianying_zip = None
        if hdir.exists():
            active_names = {b['output_filename'] for b in hybrid_summary['blocks']}
            for mp4 in sorted(hdir.glob("*.mp4"), key=lambda x: x.name):
                if mp4.name not in active_names:
                    continue
                rel = f"混合省钱素材/{mp4.name}"
                hybrid_clips.append({
                    "name": mp4.stem,
                    "filename": mp4.name,
                    "rel_path": rel,
                    "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                    "mtime": int(mp4.stat().st_mtime),
                    "url": f"/api/projects/{quote(project_id)}/file/{quote(rel)}?t={int(mp4.stat().st_mtime)}",
                })
            zips = sorted(hdir.glob("剪映素材包_*.zip"), key=lambda x: -x.stat().st_mtime)
            if zips:
                z = zips[0]
                zrel = f"混合省钱素材/{z.name}"
                jianying_zip = {
                    "filename": z.name,
                    "size_mb": round(z.stat().st_size / (1024 * 1024), 2),
                    "url": f"/api/projects/{quote(project_id)}/file/{quote(zrel)}?download=true&t={int(z.stat().st_mtime)}",
                }

        # Load any video_plan*.json
        video_plans = sorted(pdir.glob("video_plan*.json"), key=lambda x: -x.stat().st_mtime)
        video_plan = None
        if video_plans:
            try:
                video_plan = json.loads(video_plans[0].read_text(encoding="utf-8"))
            except Exception:
                video_plan = None

        plan_options = self._parse_plan_options(plan_md)
        expected_frames = max(self._estimate_expected_frames(pdir, plan_md), len(frames))

        return {
            **meta,
            "frame_modes": frame_modes,
            "hybrid": {
                **hybrid_summary,
                "clips": hybrid_clips,
                "jianying_zip": jianying_zip,
            },
            "folder_path": str(pdir),
            "stage": stage,
            "plan_md": plan_md,
            "plan_options": plan_options,
            "expected_frames": expected_frames,
            "frames": frames,
            "covers": covers,
            "videos": videos,
            "video_plan": video_plan,
        }

    def backup_cover(self, project_id: str, rel_path: str) -> Optional[Path]:
        src = self.resolve_project_file(project_id, rel_path)
        hdir = src.parent / "_history" / src.stem
        hdir.mkdir(parents=True, exist_ok=True)
        ver = len(list(hdir.glob("v*"))) + 1
        dst = hdir / f"v{ver}_{int(time.time())}{src.suffix}"
        shutil.copy2(src, dst)
        return dst

    def backup_frame(self, project_id: str, filename: str) -> Optional[Path]:
        pdir = self._project_dir(project_id)
        src = pdir / "分镜预览图_每2秒" / filename
        if not src.exists():
            return None
        hdir = pdir / "分镜预览图_每2秒" / "_history" / src.stem
        hdir.mkdir(parents=True, exist_ok=True)
        existing = list(hdir.glob("v*"))
        ver = len(existing) + 1
        dst = hdir / f"v{ver}_{int(time.time())}{src.suffix}"
        shutil.copy2(src, dst)
        return dst

    def rollback_frame(self, project_id: str, filename: str, history_filename: str) -> bool:
        pdir = self._project_dir(project_id)
        if Path(history_filename).name != history_filename or Path(history_filename).suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            return False
        cur = self._frame_path(project_id, filename)
        folder = pdir / "分镜预览图_每2秒" / "_history" / cur.stem
        hist = (folder / history_filename).resolve()
        if hist.parent != folder or not hist.is_file():
            return False
        self.backup_frame(project_id, filename)
        shutil.copy2(hist, cur)
        return True

    def _frame_path(self, project_id: str, filename: str) -> Path:
        if not filename or Path(filename).name != filename or Path(filename).suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise ValueError("无效的分镜文件名")
        pdir = self._project_dir(project_id)
        fdir = pdir / "分镜预览图_每2秒"
        target = (fdir / filename).resolve()
        if target.parent != fdir or (fdir / filename).is_symlink():
            raise ValueError("分镜文件必须位于分镜预览图目录")
        return target

    def replace_frame(self, project_id: str, filename: str, source_filename: Optional[str] = None) -> Dict[str, Any]:
        target = self._frame_path(project_id, filename)
        if not target.exists():
            raise FileNotFoundError("目标分镜图不存在")
        if source_filename:
            source = self._frame_path(project_id, source_filename)
            if source == target or not source.exists():
                raise FileNotFoundError("可复用的分镜图不存在")
            self.backup_frame(project_id, filename)
            shutil.copy2(source, target)
            return {"ok": True, "action": "copied", "source_filename": source_filename}
        self.backup_frame(project_id, filename)
        target.unlink()
        return {"ok": True, "action": "deleted", "filename": filename}

    def delete_frame(self, project_id: str, filename: str) -> Dict[str, Any]:
        target = self._frame_path(project_id, filename)
        if not target.exists():
            raise FileNotFoundError("分镜图不存在")
        self.backup_frame(project_id, filename)
        target.unlink()
        return {"ok": True, "filename": filename}

    def upload_frame(self, project_id: str, filename: str, original_name: str, content: bytes) -> Dict[str, Any]:
        target = self._frame_path(project_id, filename)
        if target.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise ValueError("仅支持 PNG/JPG 分镜图")
        if not content:
            raise ValueError("上传图片为空")
        try:
            from PIL import Image
            import io
            with Image.open(io.BytesIO(content)) as im:
                if im.width < 100 or im.height < 100:
                    raise ValueError("图片尺寸过小")
                rgb = im.convert("RGB")
                self.backup_frame(project_id, filename) if target.exists() else None
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.suffix.lower() == ".png":
                    rgb.save(target, format="PNG")
                else:
                    rgb.save(target, format="JPEG", quality=95)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"无法读取图片：{exc}")
        return {"ok": True, "action": "uploaded", "filename": filename, "original_name": original_name}

    def delete_project(self, project_id: str) -> bool:
        pdir = self._project_dir(project_id)
        if not pdir.exists():
            return False
        trash = self.workspace_root / "_studio" / "_trash"
        trash.mkdir(parents=True, exist_ok=True)
        dst = trash / f"{project_id}_{int(time.time())}"
        shutil.move(str(pdir), str(dst))
        return True

    def resolve_project_file(self, project_id: str, rel_path: str) -> Path:
        pdir = self._project_dir(project_id)
        if ".." in rel_path.split("/"):
            raise FileNotFoundError("Invalid relative path")
        target = (pdir / rel_path).resolve()
        if Path(rel_path).is_absolute() or pdir not in target.parents:
            raise FileNotFoundError("Escapes project dir")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("File not found")
        return target
