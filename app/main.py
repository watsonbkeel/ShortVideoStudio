import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent_runner import AgentRunner
from .assets import AssetManager
from .auth import (
    COOKIE_NAME,
    check_rate_limit,
    clear_login_fails,
    clear_session_cookie,
    create_session_token,
    make_auth_dependency,
    record_login_fail,
    set_session_cookie,
    verify_session_token,
)
from .config import STUDIO_CODE_DIR, StudioConfigManager
from .cos_uploader import list_cos_buckets, test_cos_connection, upload_file_to_cos
from .custom_llm_agent import test_custom_llm_connection
from .motion_engine import build_jianying_bundle, mux_custom_audio_onto_clip
from .projects import ProjectManager
from .weiyun import WeiyunAuthRequiredError, WeiyunUploader

cfg_mgr = StudioConfigManager()
asset_mgr = AssetManager(cfg_mgr.studio_dir, cfg_mgr.workspace_root)
project_mgr = ProjectManager(cfg_mgr.workspace_root)
agent_runner = AgentRunner(cfg_mgr, asset_mgr, project_mgr)
weiyun_uploader = WeiyunUploader(cfg_mgr.studio_dir)
require_auth = make_auth_dependency(cfg_mgr)

app = FastAPI(title="Short Video Studio", version="1.0.0")
static_dir = STUDIO_CODE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------- Models ----------
class LoginReq(BaseModel):
    password: str


class PasswordUpdateReq(BaseModel):
    old_password: str
    new_password: str


class CreateProjectReq(BaseModel):
    title: str
    folder_name: Optional[str] = None
    script: str
    avatar_id: Optional[str] = None
    outfit_id: Optional[str] = "outfit_keep"
    voice_id: Optional[str] = "voice_real_5s"
    evidence_ids: List[str] = []
    agent_model: Optional[str] = "gemini-4-neon-high"
    image_model: Optional[str] = "gpt-image-2.6-sunburst"
    storyboard_grid_mode: Optional[str] = "grid_4in1"  # grid_4in1 | single
    video_strategy: Optional[Dict[str, Any]] = None
    extra_requirements: Optional[str] = ""
    auto_start_plan: bool = True


class FeedbackReq(BaseModel):
    feedback: str = ""
    ref_override: Optional[str] = None
    use_agent: bool = False


class RollbackReq(BaseModel):
    history_filename: str


class BatchRefineItem(BaseModel):
    filename: str
    feedback: str
    ref_override: Optional[str] = None


class BatchRefineFramesReq(BaseModel):
    items: List[BatchRefineItem]
    max_concurrency: int = 4


class PlanChoiceReq(BaseModel):
    video_mode: str  # full_ai | hybrid_720p
    selected_plan_option: Optional[str] = ""
    selected_plan_title: Optional[str] = ""


class StoryboardModeReq(BaseModel):
    storyboard_grid_mode: str  # grid_4in1 | single


class RefineSegmentReq(BaseModel):
    feedback: str
    model_override: Optional[str] = None
    patch_mode: str = "full"  # full | patch


class MergeReq(BaseModel):
    segment_rel_paths: List[str]
    auto_upload_weiyun: bool = False


class PublishUpdateReq(BaseModel):
    selected_cover: Optional[str] = None
    cover_prompt_note: Optional[str] = None
    platforms: Optional[Dict[str, Dict[str, str]]] = None


class GenerateCoversReq(BaseModel):
    hook_text: str = ""
    no_person: bool = True
    count: int = 2
    style_ref_id: Optional[str] = "cover_ref_default"


class RefineCoverReq(BaseModel):
    rel_path: str
    feedback: str


class FrameModesReq(BaseModel):
    frame_modes: Dict[str, str]
    video_mode: Optional[str] = None


class VoiceChoiceReq(BaseModel):
    voice_id: str
    motion_lines: Dict[str, str] = {}


class HybridRenderReq(BaseModel):
    motion_only: bool = False
    sec_per_frame: float = 2.0
    motion_style: str = "smooth_push"  # smooth_push | steady_dissolve | gentle_slide


class TextOutfitReq(BaseModel):
    name: str
    description: str


class UpdateSettingsReq(BaseModel):
    default_agent_model: Optional[str] = None
    default_video_strategy: Optional[Dict[str, Any]] = None
    weiyun: Optional[Dict[str, Any]] = None
    cos: Optional[Dict[str, Any]] = None
    llm_orchestrator: Optional[Dict[str, Any]] = None
    image_provider: Optional[Dict[str, Any]] = None
    video_provider: Optional[Dict[str, Any]] = None


class TestCosReq(BaseModel):
    secret_id: Optional[str] = None
    secret_key: Optional[str] = None
    region: Optional[str] = None
    bucket: Optional[str] = None
    prefix: Optional[str] = None
    custom_domain: Optional[str] = None
    public_read: Optional[bool] = None
    sign_expire_hours: Optional[int] = None


class TestCustomLLMReq(BaseModel):
    api_format: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    reasoning_effort: Optional[str] = None


# ---------- Frontend Entry ----------
@app.get("/", response_class=HTMLResponse)
async def index():
    return (static_dir / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    return {"ok": True, "service": "short-video-studio"}


# ---------- Auth ----------
@app.get("/api/auth/status")
async def auth_status(request: Request):
    tok = request.cookies.get(COOKIE_NAME)
    secret = cfg_mgr.load().get("session_secret", "")
    return {"authenticated": verify_session_token(tok, secret)}


@app.post("/api/auth/login")
async def auth_login(req: LoginReq, request: Request, response: Response):
    check_rate_limit(request)
    if not cfg_mgr.verify_password(req.password):
        record_login_fail(request)
        raise HTTPException(status_code=401, detail="密码错误，请重试。")
    clear_login_fails(request)
    token = create_session_token(cfg_mgr.load()["session_secret"])
    set_session_cookie(response, token)
    return {"ok": True}


@app.post("/api/auth/logout")
async def auth_logout(response: Response):
    clear_session_cookie(response)
    return {"ok": True}


@app.post("/api/auth/password", dependencies=[Depends(require_auth)])
async def change_password(req: PasswordUpdateReq, response: Response):
    if not cfg_mgr.verify_password(req.old_password):
        raise HTTPException(status_code=400, detail="原密码不正确。")
    if len(req.new_password.strip()) < 4:
        raise HTTPException(status_code=400, detail="新密码至少 4 位。")
    cfg_mgr.update_password(req.new_password.strip())
    token = create_session_token(cfg_mgr.load()["session_secret"])
    set_session_cookie(response, token)
    return {"ok": True}


# ---------- Settings & Models ----------
@app.get("/api/settings", dependencies=[Depends(require_auth)])
async def get_settings():
    return {
        **cfg_mgr.get_public_settings(),
        "agy_models": cfg_mgr.list_agy_models(),
        "weiyun_runtime": weiyun_uploader.get_status(),
    }


@app.put("/api/settings", dependencies=[Depends(require_auth)])
async def update_settings(req: UpdateSettingsReq):
    cfg = cfg_mgr.load()
    if req.default_agent_model:
        cfg["default_agent_model"] = req.default_agent_model
    if req.default_video_strategy is not None:
        cfg["default_video_strategy"] = {**cfg.get("default_video_strategy", {}), **req.default_video_strategy}
    if req.weiyun is not None:
        cfg["weiyun"] = {**cfg.get("weiyun", {}), **req.weiyun}
    if req.cos is not None:
        cur_cos = {**cfg_mgr._default_cos_config(), **(cfg.get("cos") or {})}
        upd_cos = dict(req.cos)
        new_skey = upd_cos.pop("secret_key", None)
        if new_skey and "..." not in new_skey and new_skey != "****":
            cur_cos["secret_key"] = new_skey.strip()
        new_sid = upd_cos.pop("secret_id", None)
        if new_sid is not None and "..." not in new_sid and new_sid != "****":
            cur_cos["secret_id"] = new_sid.strip()
        upd_cos.pop("secret_id_masked", None)
        upd_cos.pop("secret_key_masked", None)
        upd_cos.pop("configured", None)
        cur_cos.update(upd_cos)
        cfg["cos"] = cur_cos
    if req.llm_orchestrator is not None:
        cur_orch = {**cfg_mgr._default_llm_orchestrator(), **(cfg.get("llm_orchestrator") or {})}
        upd_orch = dict(req.llm_orchestrator)
        new_key = upd_orch.pop("api_key", None)
        if new_key and "..." not in new_key and new_key != "****":
            cur_orch["api_key"] = new_key.strip()
        upd_orch.pop("api_key_masked", None)
        upd_orch.pop("has_api_key", None)
        cur_orch.update(upd_orch)
        cfg["llm_orchestrator"] = cur_orch
    cfg_mgr.save(cfg)

    sc = cfg_mgr.load_skill_config()
    sc_dirty = False
    if req.image_provider is not None:
        cur = sc.get("image_provider", {})
        upd = dict(req.image_provider)
        # Keep existing API key if omitted or masked
        new_key = upd.pop("api_key", None)
        if new_key and "..." not in new_key and new_key != "****":
            cur["api_key"] = new_key.strip()
        upd.pop("api_key_masked", None)
        cur.update(upd)
        sc["image_provider"] = cur
        sc_dirty = True
    if req.video_provider is not None:
        cur = sc.get("video_provider", {})
        upd = dict(req.video_provider)
        new_key = upd.pop("api_key", None)
        if new_key and "..." not in new_key and new_key != "****":
            cur["api_key"] = new_key.strip()
        upd.pop("api_key_masked", None)
        cur.update(upd)
        sc["video_provider"] = cur
        sc_dirty = True
    if sc_dirty:
        cfg_mgr.save_skill_config(sc)

    return cfg_mgr.get_public_settings()


@app.post("/api/settings/cos-buckets", dependencies=[Depends(require_auth)])
async def fetch_cos_buckets(req: TestCosReq):
    saved = {**cfg_mgr._default_cos_config(), **(cfg_mgr.load().get("cos") or {})}
    sid = req.secret_id.strip() if (req.secret_id and "..." not in req.secret_id and req.secret_id != "****") else saved.get("secret_id", "")
    skey = req.secret_key.strip() if (req.secret_key and "..." not in req.secret_key and req.secret_key != "****") else saved.get("secret_key", "")
    try:
        buckets = await list_cos_buckets(sid, skey)
        return {"ok": True, "buckets": buckets}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"拉取存储桶失败：{e}")


@app.post("/api/settings/test-cos", dependencies=[Depends(require_auth)])
async def test_cos(req: TestCosReq):
    saved = {**cfg_mgr._default_cos_config(), **(cfg_mgr.load().get("cos") or {})}
    merged = dict(saved)
    if req.secret_id and "..." not in req.secret_id and req.secret_id != "****":
        merged["secret_id"] = req.secret_id.strip()
    if req.secret_key and "..." not in req.secret_key and req.secret_key != "****":
        merged["secret_key"] = req.secret_key.strip()
    if req.region:
        merged["region"] = req.region.strip()
    if req.bucket:
        merged["bucket"] = req.bucket.strip()
    if req.prefix is not None:
        merged["prefix"] = req.prefix.strip()
    if req.custom_domain is not None:
        merged["custom_domain"] = req.custom_domain.strip()
    if req.public_read is not None:
        merged["public_read"] = req.public_read
    if req.sign_expire_hours is not None:
        merged["sign_expire_hours"] = req.sign_expire_hours
    try:
        return await test_cos_connection(merged)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"腾讯云 COS 测试失败：{e}")


@app.post("/api/settings/test-custom-llm", dependencies=[Depends(require_auth)])
async def test_custom_llm(req: TestCustomLLMReq):
    saved = {**cfg_mgr._default_llm_orchestrator(), **(cfg_mgr.load().get("llm_orchestrator") or {})}
    merged = dict(saved)
    if req.api_format:
        merged["api_format"] = req.api_format
    if req.base_url:
        merged["base_url"] = req.base_url
    if req.model:
        merged["model"] = req.model
    if req.reasoning_effort:
        merged["reasoning_effort"] = req.reasoning_effort
    if req.api_key and "..." not in req.api_key and req.api_key != "****":
        merged["api_key"] = req.api_key.strip()
    try:
        return await test_custom_llm_connection(merged)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"自配大模型测试失败：{e}")


@app.post("/api/settings/test-video-models", dependencies=[Depends(require_auth)])
async def fetch_live_video_models():
    sc = cfg_mgr.load_skill_config()
    vp = sc.get("video_provider", {})
    base = vp.get("base_url", "").rstrip("/")
    key = vp.get("api_key", "")
    if not base or not key:
        raise HTTPException(status_code=400, detail="未配置视频服务商 base_url 或 api_key")
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{base}/v1/videos/models", headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"拉取模型失败 HTTP {r.status_code}: {r.text[:200]}")
        return r.json()


# ---------- Assets (Avatars / Outfits / Voices / Evidence) ----------
@app.get("/api/assets", dependencies=[Depends(require_auth)])
async def list_assets():
    return asset_mgr.list_all()


@app.post("/api/assets/upload", dependencies=[Depends(require_auth)])
async def upload_asset(
    category: str = Form(...),
    name: str = Form(""),
    description: str = Form(""),
    is_default: bool = Form(False),
    file: UploadFile = File(...),
):
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="单个素材文件不能超过 50MB")
    return asset_mgr.add_file_asset(
        category=category,
        name=name or (file.filename or "未命名素材"),
        orig_filename=file.filename or "asset.png",
        content=content,
        description=description,
        is_default=is_default,
    )


@app.post("/api/assets/outfits/text", dependencies=[Depends(require_auth)])
async def add_text_outfit(req: TextOutfitReq):
    return asset_mgr.add_text_outfit(req.name, req.description)


@app.post("/api/assets/{category}/{item_id}/default", dependencies=[Depends(require_auth)])
async def set_default_asset(category: str, item_id: str):
    ok = asset_mgr.set_default(category, item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="素材不存在")
    return {"ok": True}


@app.delete("/api/assets/{category}/{item_id}", dependencies=[Depends(require_auth)])
async def delete_asset(category: str, item_id: str):
    ok = asset_mgr.delete_asset(category, item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="素材不存在")
    return {"ok": True}


@app.get("/api/assets/file/{category}/{filename}", dependencies=[Depends(require_auth)])
async def serve_asset_file(category: str, filename: str):
    try:
        p = asset_mgr.resolve_file(category, filename)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(p)


# ---------- Projects ----------
@app.get("/api/projects", dependencies=[Depends(require_auth)])
async def list_projects():
    items = project_mgr.list_projects()
    for it in items:
        it["job"] = agent_runner.get_job_status(it["id"])
    return {"projects": items}


@app.post("/api/projects", dependencies=[Depends(require_auth)])
async def create_project(req: CreateProjectReq):
    try:
        detail = project_mgr.create_project(req.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"创建项目文件夹失败：{e}")
    if req.auto_start_plan and req.script.strip():
        try:
            agent_runner.trigger_plan(detail["id"])
        except Exception as e:
            agent_runner.emit(detail["id"], "ERROR", f"自动启动策划任务失败：{e}")
    detail["job"] = agent_runner.get_job_status(detail["id"])
    return detail


@app.get("/api/projects/{project_id}", dependencies=[Depends(require_auth)])
async def get_project(project_id: str):
    try:
        detail = project_mgr.get_project_detail(project_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="项目不存在")
    from .hybrid_voice import display_voice, FOLDER, model_name
    voice = asset_mgr.get_item('voices', detail.get('voice_id'))
    ref = Path(voice['abs_path']) if voice and voice.get('abs_path') else None
    hybrid = detail['hybrid']
    display_voice(project_mgr._project_dir(project_id) / FOLDER, project_id, hybrid['blocks'], hybrid['clips'], detail.get('voice_id'), ref)
    hybrid['review_model'] = model_name(cfg_mgr.load(), detail)
    detail["job"] = agent_runner.get_job_status(project_id)
    detail["logs"] = agent_runner.recent_logs(project_id, limit=100)
    return detail


@app.delete("/api/projects/{project_id}", dependencies=[Depends(require_auth)])
async def delete_project(project_id: str):
    await agent_runner.cancel_job(project_id)
    ok = project_mgr.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"ok": True}


@app.get("/api/projects/{project_id}/file/{rel_path:path}", dependencies=[Depends(require_auth)])
async def serve_project_file(project_id: str, rel_path: str, download: bool = False):
    try:
        p = project_mgr.resolve_project_file(project_id, rel_path)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="文件不存在")
    media_type, _ = mimetypes.guess_type(str(p))
    if download:
        return FileResponse(p, media_type=media_type or "application/octet-stream", filename=f"{project_id}_{p.name}")
    return FileResponse(p, media_type=media_type or "application/octet-stream")


# ---------- Gated Workflow Actions ----------
@app.put("/api/projects/{project_id}/plan-choice", dependencies=[Depends(require_auth)])
async def update_plan_choice(project_id: str, req: PlanChoiceReq):
    if req.video_mode not in ("full_ai", "hybrid_720p"):
        raise HTTPException(status_code=400, detail="无效的视频出片模式，应为 full_ai 或 hybrid_720p")
    meta = project_mgr.load_meta(project_id)
    meta["video_mode"] = req.video_mode
    meta["selected_plan_option"] = (req.selected_plan_option or "").strip()
    meta["selected_plan_title"] = (req.selected_plan_title or "").strip()
    project_mgr.save_meta(project_id, meta)
    mode_cn = "极省混合 720P（仅真人口播走 AI）" if req.video_mode == "hybrid_720p" else "全片 AI 视频模型直出"
    label = meta["selected_plan_title"] or mode_cn
    agent_runner.emit(project_id, "INFO", f"已选定视频制作方案：{label}（模式：{mode_cn}）")
    return {
        "ok": True,
        "video_mode": meta["video_mode"],
        "selected_plan_option": meta["selected_plan_option"],
        "selected_plan_title": meta["selected_plan_title"],
    }


@app.post("/api/projects/{project_id}/actions/plan", dependencies=[Depends(require_auth)])
async def action_plan(project_id: str, req: FeedbackReq):
    try:
        return agent_runner.trigger_plan(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/anchor", dependencies=[Depends(require_auth)])
async def action_anchor(project_id: str, req: FeedbackReq):
    try:
        return agent_runner.trigger_anchor(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.put("/api/projects/{project_id}/storyboard-mode", dependencies=[Depends(require_auth)])
async def update_storyboard_mode(project_id: str, req: StoryboardModeReq):
    if req.storyboard_grid_mode not in ("grid_4in1", "single"):
        raise HTTPException(status_code=400, detail="无效的分镜生图模式，应为 grid_4in1 或 single")
    meta = project_mgr.load_meta(project_id)
    meta["storyboard_grid_mode"] = req.storyboard_grid_mode
    project_mgr.save_meta(project_id, meta)
    cn = "4合1 省钱四宫格自动切图（720×1280）" if req.storyboard_grid_mode == "grid_4in1" else "逐帧单张高清（1152×2048）"
    agent_runner.emit(project_id, "INFO", f"分镜生图模式已切换为：{cn}")
    return {"ok": True, "storyboard_grid_mode": req.storyboard_grid_mode}


@app.post("/api/projects/{project_id}/actions/storyboard", dependencies=[Depends(require_auth)])
async def action_storyboard(project_id: str):
    try:
        return agent_runner.trigger_storyboard_batch(project_id)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/batch-refine", dependencies=[Depends(require_auth)])
async def action_batch_refine_frames(project_id: str, req: BatchRefineFramesReq):
    valid_items = [it.model_dump() for it in req.items if it.filename.strip() and it.feedback.strip()]
    if not valid_items:
        raise HTTPException(status_code=400, detail="请至少选择一张分镜图并填写对应的修改意见。")
    try:
        return agent_runner.trigger_batch_refine_frames(project_id, valid_items, req.max_concurrency)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/{filename}/refine", dependencies=[Depends(require_auth)])
async def action_refine_frame(project_id: str, filename: str, req: FeedbackReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写针对该帧的具体修改意见。")
    try:
        return agent_runner.trigger_refine_frame(
            project_id, filename, req.feedback.strip(), req.ref_override, req.use_agent
        )
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/{filename}/rollback", dependencies=[Depends(require_auth)])
async def action_rollback_frame(project_id: str, filename: str, req: RollbackReq):
    ok = project_mgr.rollback_frame(project_id, filename, req.history_filename)
    if not ok:
        raise HTTPException(status_code=404, detail="历史版本不存在")
    agent_runner.emit(project_id, "INFO", f"已将 {filename} 回滚至历史版本 {req.history_filename}", {"refresh": True})
    return {"ok": True}


@app.post("/api/projects/{project_id}/actions/videos", dependencies=[Depends(require_auth)])
async def action_videos(project_id: str):
    try:
        return agent_runner.trigger_videos(project_id)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/segments/{segment_name}/refine", dependencies=[Depends(require_auth)])
async def action_refine_segment(project_id: str, segment_name: str, req: RefineSegmentReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写针对该视频分段的具体修改意见。")
    try:
        return agent_runner.trigger_refine_segment(
            project_id, segment_name, req.feedback.strip(), req.model_override, req.patch_mode
        )
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


async def _do_weiyun_upload(project_id: str, final_file: Path):
    cfg = cfg_mgr.load()
    wy_cfg = cfg.get("weiyun", {})
    folder_path = wy_cfg.get("folder_path") or ["AI+小程序培训课件", "宣传", "寒假招生"]
    extract_code = wy_cfg.get("extract_code") or "chen"
    upload_name = f"{project_id}_完整成片.mp4"
    res = await weiyun_uploader.upload_and_share(
        local_file=final_file,
        folder_path=folder_path,
        extract_code=extract_code,
        upload_name=upload_name,
        log_cb=lambda m: agent_runner.emit(project_id, "INFO", f"[微云] {m}"),
    )
    meta = project_mgr.load_meta(project_id)
    meta["weiyun"] = res
    project_mgr.save_meta(project_id, meta)


@app.post("/api/projects/{project_id}/actions/merge", dependencies=[Depends(require_auth)])
async def action_merge(project_id: str, req: MergeReq):
    try:
        # Merge and Weiyun upload are now decoupled by default so Weiyun issues never block local MP4 creation/download
        cb = (lambda fp: _do_weiyun_upload(project_id, fp)) if req.auto_upload_weiyun else None
        return agent_runner.trigger_merge_final(project_id, req.segment_rel_paths, auto_upload_callback=cb)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/upload-cos", dependencies=[Depends(require_auth)])
async def action_upload_cos(project_id: str, rel_path: Optional[str] = None):
    detail = project_mgr.get_project_detail(project_id)
    finals = detail["videos"]["finals"]
    target_rel = rel_path or (finals[0]["rel_path"] if finals else None)
    if not target_rel:
        raise HTTPException(status_code=400, detail="当前项目尚无完整成片可上传，请先合并本地成片。")
    final_file = project_mgr.resolve_project_file(project_id, target_rel)
    cos_cfg = {**cfg_mgr._default_cos_config(), **(cfg_mgr.load().get("cos") or {})}
    if not (cos_cfg.get("secret_id") and cos_cfg.get("secret_key") and cos_cfg.get("region") and cos_cfg.get("bucket")):
        raise HTTPException(status_code=400, detail="尚未配置腾讯云 COS（请先在「模型与云存储配置」填写 SecretId、SecretKey、地域和 Bucket）。")

    async def _cos_upload_job(job):
        last_pct = -1

        def _on_prog(sent: int, total: int):
            nonlocal last_pct
            pct = int(round((sent / float(total)) * 100)) if total > 0 else 0
            if pct >= last_pct + 5 or sent >= total:
                last_pct = pct
                mb_sent = round(sent / (1024 * 1024), 1)
                mb_tot = round(total / (1024 * 1024), 1)
                agent_runner.update_progress(
                    project_id,
                    job,
                    pct,
                    100,
                    label=f"正在上传腾讯云 COS：{mb_sent} / {mb_tot} MB ({pct}%)",
                )

        obj_name = f"{project_id}/{project_id}_{final_file.name}"
        res = await upload_file_to_cos(
            cos_cfg=cos_cfg,
            local_file=final_file,
            object_name=obj_name,
            log_cb=lambda m: agent_runner.emit(project_id, "INFO", f"[腾讯云COS] {m}"),
            progress_cb=_on_prog,
        )
        res["rel_path"] = target_rel
        meta = project_mgr.load_meta(project_id)
        meta["cos"] = res
        cos_files = dict(meta.get("cos_files") or {})
        cos_files[target_rel] = res
        meta["cos_files"] = cos_files
        project_mgr.save_meta(project_id, meta)

    try:
        return agent_runner._start_bg(project_id, "上传成片至腾讯云 COS", _cos_upload_job)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/upload-weiyun", dependencies=[Depends(require_auth)])
async def action_upload_weiyun(project_id: str, rel_path: Optional[str] = None):
    detail = project_mgr.get_project_detail(project_id)
    finals = detail["videos"]["finals"]
    target_rel = rel_path or (finals[0]["rel_path"] if finals else None)
    if not target_rel:
        raise HTTPException(status_code=400, detail="当前项目尚无完整成片可上传，请先合并成片。")
    final_file = project_mgr.resolve_project_file(project_id, target_rel)

    async def _upload_job(_job):
        await _do_weiyun_upload(project_id, final_file)

    try:
        return agent_runner._start_bg(project_id, "上传腾讯微云并生成提取码链接", _upload_job)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/cancel", dependencies=[Depends(require_auth)])
async def action_cancel(project_id: str):
    ok = await agent_runner.cancel_job(project_id)
    return {"cancelled": ok}


# ---------- Step 6: Multi-Platform Publishing (Xiaohongshu / WeChat Channels / Douyin) & Covers ----------
@app.put("/api/projects/{project_id}/publish", dependencies=[Depends(require_auth)])
async def update_publish(project_id: str, req: PublishUpdateReq):
    meta = project_mgr.load_meta(project_id)
    pub = meta["publish"]
    if req.selected_cover is not None:
        pub["selected_cover"] = req.selected_cover
    if req.cover_prompt_note is not None:
        pub["cover_prompt_note"] = req.cover_prompt_note
    if req.platforms is not None:
        for pk, pv in req.platforms.items():
            if pk in pub["platforms"] and isinstance(pv, dict):
                pub["platforms"][pk].update(pv)
    meta["publish"] = pub
    project_mgr.save_meta(project_id, meta)
    return {"ok": True, "publish": pub}


@app.post("/api/projects/{project_id}/actions/publish-copy", dependencies=[Depends(require_auth)])
async def action_publish_copy(project_id: str, req: FeedbackReq):
    try:
        return agent_runner.trigger_publish_copy(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/generate-covers", dependencies=[Depends(require_auth)])
async def action_generate_covers(project_id: str, req: GenerateCoversReq):
    try:
        return agent_runner.trigger_generate_covers(
            project_id, req.hook_text, req.no_person, req.count, req.style_ref_id
        )
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/covers/refine", dependencies=[Depends(require_auth)])
async def action_refine_cover(project_id: str, req: RefineCoverReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写封面修改意见。")
    try:
        return agent_runner.trigger_refine_cover(project_id, req.rel_path, req.feedback.strip())
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/covers/upload", dependencies=[Depends(require_auth)])
async def upload_custom_cover(project_id: str, file: UploadFile = File(...)):
    pdir = project_mgr._project_dir(project_id)
    cdir = pdir / "封面"
    cdir.mkdir(parents=True, exist_ok=True)
    fname = file.filename or "custom_cover.png"
    dst = cdir / fname
    dst.write_bytes(await file.read())
    meta = project_mgr.load_meta(project_id)
    meta["publish"]["selected_cover"] = f"封面/{fname}"
    project_mgr.save_meta(project_id, meta)
    return {"ok": True, "rel_path": f"封面/{fname}"}


# ---------- Hybrid 720P Mode (Talking AI + Code Motion + Jianying Export) ----------
@app.put("/api/projects/{project_id}/frame-modes", dependencies=[Depends(require_auth)])
async def update_frame_modes(project_id: str, req: FrameModesReq):
    meta = project_mgr.load_meta(project_id)
    fm = dict(meta.get("frame_modes") or {})
    if any(v in ('motion', 'talking') and v != fm.get(k) for k,v in req.frame_modes.items()):
        # Overrides are keyed by block number and cannot be reused after regrouping.
        if meta.get('motion_lines'):
            meta.setdefault('motion_lines_history', []).append(meta.pop('motion_lines'))
    for k, v in req.frame_modes.items():
        if v in ("talking", "motion"):
            fm[k] = v
    meta["frame_modes"] = fm
    if req.video_mode in ("hybrid_720p", "full_ai"):
        meta["video_mode"] = req.video_mode
    project_mgr.save_meta(project_id, meta)
    detail = project_mgr.get_project_detail(project_id)
    return {"ok": True, "hybrid": detail["hybrid"], "frame_modes": detail["frame_modes"]}


@app.put('/api/projects/{project_id}/hybrid/voice', dependencies=[Depends(require_auth)])
async def save_hybrid_voice(project_id: str, req: VoiceChoiceReq):
    from .hybrid_voice import get_ref
    if agent_runner.get_job_status(project_id).get('status') == 'running':
        raise HTTPException(status_code=409, detail='请等当前任务结束再修改音色')
    try:
        get_ref(asset_mgr, req.voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    d = project_mgr.get_project_detail(project_id)
    keys = {str(b['block_index']) for b in d['hybrid']['blocks'] if b['mode']=='motion'}
    if any(k not in keys or len(s)>1000 for k,s in req.motion_lines.items()):
        raise HTTPException(status_code=400, detail='时间轴已变化或台词过长')
    meta = project_mgr.load_meta(project_id)
    meta.update(voice_id=req.voice_id, motion_lines={k:s.strip() for k,s in req.motion_lines.items() if s.strip()})
    project_mgr.save_meta(project_id, meta)
    return {'ok':True}


@app.post('/api/projects/{project_id}/actions/hybrid-dub', dependencies=[Depends(require_auth)])
async def action_dub(project_id: str, block_index: Optional[int] = None):
    try:
        return agent_runner.trigger_dub(project_id, block_index)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/projects/{project_id}/actions/hybrid-render", dependencies=[Depends(require_auth)])
async def action_hybrid_render(project_id: str, req: HybridRenderReq):
    try:
        return agent_runner.trigger_hybrid_render(project_id, req.motion_only, req.sec_per_frame, req.motion_style)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/export-jianying", dependencies=[Depends(require_auth)])
async def action_export_jianying(project_id: str):
    detail = project_mgr.get_project_detail(project_id)
    pdir = project_mgr._project_dir(project_id)
    sel_cov = (detail.get("publish") or {}).get("selected_cover")
    cov_path = None
    if sel_cov:
        try:
            cov_path = project_mgr.resolve_project_file(project_id, sel_cov)
        except Exception:
            cov_path = None
    from .hybrid_voice import get_ref, published, FOLDER
    hdir = pdir / FOLDER
    for b in detail['hybrid']['blocks']:
        if b['mode']=='motion' and (hdir / '_voice').exists():
            ref = get_ref(asset_mgr, detail.get('voice_id'))
            b['dubbed_path'] = published(hdir,b,detail['voice_id'],ref,hdir / b['output_filename'])
            if not b['dubbed_path'] and b['output_filename'] not in detail.get('manual_audio', {}):
                raise HTTPException(status_code=409, detail='尚有未校准的动效段，请先完成配音检查')
    zip_p = build_jianying_bundle(pdir, detail, detail["hybrid"], cov_path)
    return {"ok": True, "filename": zip_p.name, "size_mb": round(zip_p.stat().st_size / (1024 * 1024), 2)}


@app.post("/api/projects/{project_id}/hybrid/mux-audio", dependencies=[Depends(require_auth)])
async def mux_hybrid_audio(
    project_id: str,
    rel_path: str = Form(...),
    file: UploadFile = File(...),
):
    cfg = cfg_mgr.load()
    ffmpeg = cfg.get("ffmpeg_bin", "/Users/watson/.local/bin/ffmpeg")
    video_mp4 = project_mgr.resolve_project_file(project_id, rel_path)
    tmp_audio = video_mp4.parent / f"_user_audio_{file.filename or 'rec.mp3'}"
    tmp_audio.write_bytes(await file.read())
    try:
        await mux_custom_audio_onto_clip(ffmpeg, video_mp4, tmp_audio, video_mp4)
        meta = project_mgr.load_meta(project_id)
        meta.setdefault('manual_audio', {})[video_mp4.name] = video_mp4.stat().st_mtime_ns
        project_mgr.save_meta(project_id, meta)
    finally:
        tmp_audio.unlink(missing_ok=True)
    agent_runner.emit(project_id, "INFO", f"已将自录音频合入 720P 动效段：{video_mp4.name}", {"refresh": True})
    return {"ok": True}


# ---------- Live SSE Stream ----------
@app.get("/api/projects/{project_id}/events", dependencies=[Depends(require_auth)])
async def project_events(project_id: str, request: Request):
    q = agent_runner.subscribe(project_id)

    async def gen():
        try:
            yield f"data: {json.dumps({'level': 'SYS', 'message': '已连接实时日志流'}, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            agent_runner.unsubscribe(project_id, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------- Weiyun Auth & Remote QR Renewal ----------
@app.get("/api/weiyun/status", dependencies=[Depends(require_auth)])
async def weiyun_status():
    return weiyun_uploader.get_status()


@app.post("/api/weiyun/check", dependencies=[Depends(require_auth)])
async def weiyun_check():
    return await weiyun_uploader.check_login()


@app.post("/api/weiyun/qr-login", dependencies=[Depends(require_auth)])
async def weiyun_qr_login():
    return await weiyun_uploader.start_remote_qr_login()


@app.get("/api/weiyun/qr", dependencies=[Depends(require_auth)])
async def weiyun_qr_image():
    if not weiyun_uploader.qr_path.exists():
        raise HTTPException(status_code=404, detail="二维码尚未生成")
    return FileResponse(weiyun_uploader.qr_path, media_type="image/png")
