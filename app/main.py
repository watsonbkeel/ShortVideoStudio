import asyncio
import json
import mimetypes
import secrets
from contextvars import ContextVar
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
    check_rate_limit,
    clear_login_fails,
    clear_session_cookie,
    create_session_token,
    session_account,
    record_login_fail,
    set_session_cookie,
)
from .config import STUDIO_CODE_DIR, StudioConfigManager
from .cos_uploader import list_cos_buckets, test_cos_connection, upload_file_to_cos
from .custom_llm_agent import test_custom_llm_connection
from .motion_engine import build_jianying_bundle, mux_custom_audio_onto_clip
from .projects import ProjectManager
from .weiyun import WeiyunAuthRequiredError, WeiyunUploader

cfg_mgr = StudioConfigManager()
weiyun_uploader = WeiyunUploader(cfg_mgr.studio_dir)


def build_runner(root: Path, *, owner: bool) -> AgentRunner:
    assets = AssetManager(root / '_studio', root, personal_seeds=owner)
    return AgentRunner(cfg_mgr, assets, ProjectManager(root))


runners = {'owner': build_runner(cfg_mgr.workspace_root, owner=True)}
if cfg_mgr.member_path.is_file():
    member_root = cfg_mgr.studio_dir / 'members' / 'member'
    member_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if member_root.resolve() != member_root:
        raise RuntimeError('成员目录不允许使用符号链接')
    runners['member'] = build_runner(member_root, owner=False)

# Bound by the async dependency; asyncio tasks and SSE inherit their request's
# context. No default: an unbound request must never reach the owner's files.
current: ContextVar[AgentRunner] = ContextVar('studio_runner')


async def require_auth(request: Request):
    account = session_account(cfg_mgr, request)
    expected = request.headers.get('x-studio-account')
    if account not in runners or (expected and expected != account):
        raise HTTPException(401, '未登录或登录状态已改变，请重新输入密码。')
    runner = runners[account]
    route = request.scope['route'].path
    if account != 'owner':
        allowed = (route == '/api/auth/password' or (route == '/api/settings' and request.method == 'GET')
                   or route.startswith('/api/assets') or route.startswith('/api/projects'))
        if not allowed or route.endswith(('/actions/upload-weiyun', '/actions/upload-cos')):
            raise HTTPException(403, '仅主账号可管理系统配置或使用主账号云存储。')
    if 'project_id' in request.path_params:
        try:
            runner.project_mgr.require_project(request.path_params['project_id'])
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, '项目不存在')
    token = current.set(runner)
    try:
        yield account
    finally:
        current.reset(token)


app = FastAPI(title="Short Video Studio", version="1.0.0")


@app.middleware('http')
async def private_responses(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        if '/file/' in request.url.path:
            response.headers['Content-Security-Policy'] = "sandbox; default-src 'none'; media-src 'self'; img-src 'self'"
    return response


@app.on_event('startup')
async def resume_local_dub():
    # Explicit one-time operator request only. Never start paid video jobs on page load.
    import os
    project_id = os.environ.pop('STUDIO_DUB_ONCE', '')
    if project_id:
        startup_runner = runners['owner']
        detail = startup_runner.project_mgr.get_project_detail(project_id)
        if detail.get('video_mode') != 'hybrid_720p':
            raise ValueError('仅支持续跑混合模式配音')
        if os.environ.pop('STUDIO_REFRESH_MOTION_ONCE', '') == '1':
            startup_runner.emit(project_id, 'INFO', '按修订分镜重建动效，按句子边界进行分组审片。', {'refresh': True})
            startup_runner.trigger_hybrid_render(project_id, motion_only=True)
        else:
            startup_runner.emit(project_id, 'INFO', '继续本机配音，逐组记录审片结果，复用现有动效。', {'refresh': True})
            startup_runner.trigger_dub(project_id)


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


class ReplaceFrameReq(BaseModel):
    source_filename: Optional[str] = None


class PlanChoiceReq(BaseModel):
    video_mode: str  # full_ai | hybrid_720p
    selected_plan_option: Optional[str] = ""
    selected_plan_title: Optional[str] = ""
    video_model: Optional[str] = None
    talking_model: Optional[str] = None


class VideoGenerationReq(BaseModel):
    model: Optional[str] = None


class VideoModelConfigReq(BaseModel):
    model_id: str
    config: Dict[str, Any] = {}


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
    account = session_account(cfg_mgr, request)
    return {"authenticated": account in runners, "account": account if account in runners else None}


@app.post("/api/auth/login")
async def auth_login(req: LoginReq, request: Request, response: Response):
    check_rate_limit(request)
    account, secret = cfg_mgr.authenticate(req.password)
    if account not in runners:
        record_login_fail(request)
        raise HTTPException(status_code=401, detail="密码错误，请重试。")
    clear_login_fails(request)
    set_session_cookie(response, create_session_token(secret))
    return {"ok": True, "account": account}


@app.post("/api/auth/logout")
async def auth_logout(response: Response):
    clear_session_cookie(response)
    return {"ok": True}


@app.post("/api/auth/password")
async def change_password(req: PasswordUpdateReq, request: Request, response: Response, account: str = Depends(require_auth)):
    check_rate_limit(request)
    if not cfg_mgr.matches(req.old_password, dict(cfg_mgr.accounts())[account]):
        record_login_fail(request)
        raise HTTPException(status_code=400, detail="原密码不正确。")
    if len(req.new_password.strip()) < 4:
        raise HTTPException(status_code=400, detail="新密码至少 4 位。")
    try:
        secret = cfg_mgr.update_password(req.new_password.strip(), account)
    except ValueError as exc:
        record_login_fail(request)
        raise HTTPException(400, str(exc))
    clear_login_fails(request)
    set_session_cookie(response, create_session_token(secret))
    return {"ok": True}


# ---------- Settings & Models ----------
@app.get("/api/settings")
async def get_settings(account: str = Depends(require_auth)):
    if account != 'owner':
        cfg = cfg_mgr.load()
        providers = cfg_mgr.load_skill_config()
        models = (providers.get('video_provider') or {}).get('models') or {}
        strategy = cfg.get('default_video_strategy') or {}
        orch = cfg.get('llm_orchestrator') or {}
        return {
            'default_agent_model': cfg.get('default_agent_model'),
            'agy_models': cfg_mgr.list_agy_models(),
            'llm_orchestrator': {k: orch.get(k) for k in ('provider', 'model', 'agy_effort')},
            'default_video_strategy': {k: strategy.get(k) for k in ('job_model', 'sec_model')},
            'image_provider': {'default_model': (providers.get('image_provider') or {}).get('default_model')},
            'video_provider': {'models': {key: {'recommended_for': (m or {}).get('recommended_for')} for key, m in models.items()}},
        }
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


@app.put("/api/settings/video-models/{model_id}", dependencies=[Depends(require_auth)])
async def update_video_model_config(model_id: str, req: VideoModelConfigReq):
    model_id = model_id.strip()
    if not model_id or model_id != req.model_id.strip():
        raise HTTPException(status_code=400, detail="模型 ID 不合法或不一致")
    sc = cfg_mgr.load_skill_config()
    vp = sc.setdefault("video_provider", {})
    models = vp.setdefault("models", {})
    current = dict(models.get(model_id) or {})
    current.update(req.config or {})
    models[model_id] = current
    cfg_mgr.save_skill_config(sc)
    return {"ok": True, "model_id": model_id, "config": current}


@app.delete("/api/settings/video-models/{model_id}", dependencies=[Depends(require_auth)])
async def delete_video_model_config(model_id: str):
    sc = cfg_mgr.load_skill_config()
    models = (sc.get("video_provider") or {}).get("models") or {}
    if model_id not in models:
        raise HTTPException(status_code=404, detail="模型不存在")
    del models[model_id]
    cfg_mgr.save_skill_config(sc)
    return {"ok": True, "model_id": model_id}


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
    return current.get().asset_mgr.list_all()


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
    try:
        return current.get().asset_mgr.add_file_asset(
            category=category, name=name or (file.filename or '未命名素材'),
            orig_filename=file.filename or 'asset.png', content=content,
            description=description, is_default=is_default,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/assets/outfits/text", dependencies=[Depends(require_auth)])
async def add_text_outfit(req: TextOutfitReq):
    return current.get().asset_mgr.add_text_outfit(req.name, req.description)


@app.post("/api/assets/{category}/{item_id}/default", dependencies=[Depends(require_auth)])
async def set_default_asset(category: str, item_id: str):
    ok = current.get().asset_mgr.set_default(category, item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="素材不存在")
    return {"ok": True}


@app.delete("/api/assets/{category}/{item_id}", dependencies=[Depends(require_auth)])
async def delete_asset(category: str, item_id: str):
    ok = current.get().asset_mgr.delete_asset(category, item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="素材不存在")
    return {"ok": True}


@app.get("/api/assets/file/{category}/{filename}", dependencies=[Depends(require_auth)])
async def serve_asset_file(category: str, filename: str):
    try:
        p = current.get().asset_mgr.resolve_file(category, filename)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(p)


# ---------- Projects ----------
@app.get("/api/projects", dependencies=[Depends(require_auth)])
async def list_projects():
    items = current.get().project_mgr.list_projects()
    for it in items:
        it["job"] = current.get().get_job_status(it["id"])
    return {"projects": items}


@app.post("/api/projects", dependencies=[Depends(require_auth)])
async def create_project(req: CreateProjectReq):
    try:
        data = req.model_dump()
        runner = current.get()
        if runner.restricted:
            for field, category in [('voice_id', 'voices'), ('avatar_id', 'avatars')]:
                if not runner.asset_mgr.get_item(category, data.get(field)):
                    data[field] = None
        elif not data.get('voice_id'):
            data['voice_id'] = 'voice_real_5s'
        detail = runner.project_mgr.create_project(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"创建项目文件夹失败：{e}")
    if req.auto_start_plan and req.script.strip():
        try:
            current.get().trigger_plan(detail["id"])
        except Exception as e:
            current.get().emit(detail["id"], "ERROR", f"自动启动策划任务失败：{e}")
    detail["job"] = current.get().get_job_status(detail["id"])
    return detail


@app.get("/api/projects/{project_id}", dependencies=[Depends(require_auth)])
async def get_project(project_id: str):
    try:
        detail = current.get().project_mgr.get_project_detail(project_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="项目不存在")
    from .hybrid_voice import display_voice, FOLDER, model_name
    voice = current.get().asset_mgr.get_item('voices', detail.get('voice_id'))
    ref = Path(voice['abs_path']) if voice and voice.get('abs_path') else None
    hybrid = detail['hybrid']
    display_voice(current.get().project_mgr._project_dir(project_id) / FOLDER, project_id, hybrid['blocks'], hybrid['clips'], detail.get('voice_id'), ref)
    hybrid['review_model'] = model_name(cfg_mgr.load(), detail)
    detail["job"] = current.get().get_job_status(project_id)
    detail["logs"] = current.get().recent_logs(project_id, limit=100)
    return detail


@app.delete("/api/projects/{project_id}", dependencies=[Depends(require_auth)])
async def delete_project(project_id: str):
    await current.get().cancel_job(project_id)
    ok = current.get().project_mgr.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"ok": True}


@app.get("/api/projects/{project_id}/file/{rel_path:path}", dependencies=[Depends(require_auth)])
async def serve_project_file(project_id: str, rel_path: str, download: bool = False):
    try:
        p = current.get().project_mgr.resolve_project_file(project_id, rel_path)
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
    meta = current.get().project_mgr.load_meta(project_id)
    meta["video_mode"] = req.video_mode
    meta["selected_plan_option"] = (req.selected_plan_option or "").strip()
    meta["selected_plan_title"] = (req.selected_plan_title or "").strip()
    if req.video_model is not None:
        meta.setdefault("video_strategy", {})["video_model"] = req.video_model.strip()
    if req.talking_model is not None:
        meta.setdefault("video_strategy", {})["talking_model"] = req.talking_model.strip()
    current.get().project_mgr.save_meta(project_id, meta)
    mode_cn = "极省混合 720P（仅真人口播走 AI）" if req.video_mode == "hybrid_720p" else "全片 AI 视频模型直出"
    label = meta["selected_plan_title"] or mode_cn
    current.get().emit(project_id, "INFO", f"已选定视频制作方案：{label}（模式：{mode_cn}）")
    return {
        "ok": True,
        "video_mode": meta["video_mode"],
        "selected_plan_option": meta["selected_plan_option"],
        "selected_plan_title": meta["selected_plan_title"],
    }


@app.post("/api/projects/{project_id}/actions/plan", dependencies=[Depends(require_auth)])
async def action_plan(project_id: str, req: FeedbackReq):
    try:
        return current.get().trigger_plan(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/anchor", dependencies=[Depends(require_auth)])
async def action_anchor(project_id: str, req: FeedbackReq):
    try:
        return current.get().trigger_anchor(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.put("/api/projects/{project_id}/storyboard-mode", dependencies=[Depends(require_auth)])
async def update_storyboard_mode(project_id: str, req: StoryboardModeReq):
    if req.storyboard_grid_mode not in ("grid_4in1", "single"):
        raise HTTPException(status_code=400, detail="无效的分镜生图模式，应为 grid_4in1 或 single")
    meta = current.get().project_mgr.load_meta(project_id)
    meta["storyboard_grid_mode"] = req.storyboard_grid_mode
    current.get().project_mgr.save_meta(project_id, meta)
    cn = "4合1 省钱四宫格自动切图（720×1280）" if req.storyboard_grid_mode == "grid_4in1" else "逐帧单张高清（1152×2048）"
    current.get().emit(project_id, "INFO", f"分镜生图模式已切换为：{cn}")
    return {"ok": True, "storyboard_grid_mode": req.storyboard_grid_mode}


@app.post("/api/projects/{project_id}/actions/storyboard", dependencies=[Depends(require_auth)])
async def action_storyboard(project_id: str):
    try:
        return current.get().trigger_storyboard_batch(project_id)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/batch-refine", dependencies=[Depends(require_auth)])
async def action_batch_refine_frames(project_id: str, req: BatchRefineFramesReq):
    valid_items = [it.model_dump() for it in req.items if it.filename.strip() and it.feedback.strip()]
    if not valid_items:
        raise HTTPException(status_code=400, detail="请至少选择一张分镜图并填写对应的修改意见。")
    try:
        return current.get().trigger_batch_refine_frames(project_id, valid_items, req.max_concurrency)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/{filename}/refine", dependencies=[Depends(require_auth)])
async def action_refine_frame(project_id: str, filename: str, req: FeedbackReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写针对该帧的具体修改意见。")
    try:
        return current.get().trigger_refine_frame(
            project_id, filename, req.feedback.strip(), req.ref_override, req.use_agent
        )
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/frames/{filename}/rollback", dependencies=[Depends(require_auth)])
async def action_rollback_frame(project_id: str, filename: str, req: RollbackReq):
    ok = current.get().project_mgr.rollback_frame(project_id, filename, req.history_filename)
    if not ok:
        raise HTTPException(status_code=404, detail="历史版本不存在")
    current.get().emit(project_id, "INFO", f"已将 {filename} 回滚至历史版本 {req.history_filename}", {"refresh": True})
    return {"ok": True}


@app.post("/api/projects/{project_id}/frames/{filename}/replace", dependencies=[Depends(require_auth)])
async def action_replace_frame(project_id: str, filename: str, req: ReplaceFrameReq):
    try:
        return current.get().project_mgr.replace_frame(project_id, filename, req.source_filename)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/projects/{project_id}/frames/{filename}/upload", dependencies=[Depends(require_auth)])
async def upload_replacement_frame(project_id: str, filename: str, file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="分镜图片不能超过 20MB")
    try:
        return current.get().project_mgr.upload_frame(project_id, filename, file.filename or filename, content)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/projects/{project_id}/frames/{filename}", dependencies=[Depends(require_auth)])
async def delete_frame(project_id: str, filename: str):
    try:
        return current.get().project_mgr.delete_frame(project_id, filename)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/projects/{project_id}/actions/videos", dependencies=[Depends(require_auth)])
async def action_videos(project_id: str, req: Optional[VideoGenerationReq] = None):
    try:
        return current.get().trigger_videos(project_id, req.model if req else None)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/segments/{segment_name}/refine", dependencies=[Depends(require_auth)])
async def action_refine_segment(project_id: str, segment_name: str, req: RefineSegmentReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写针对该视频分段的具体修改意见。")
    try:
        return current.get().trigger_refine_segment(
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
        log_cb=lambda m: current.get().emit(project_id, "INFO", f"[微云] {m}"),
    )
    meta = current.get().project_mgr.load_meta(project_id)
    meta["weiyun"] = res
    current.get().project_mgr.save_meta(project_id, meta)


@app.post("/api/projects/{project_id}/actions/merge", dependencies=[Depends(require_auth)])
async def action_merge(project_id: str, req: MergeReq):
    if req.auto_upload_weiyun and current.get().restricted:
        raise HTTPException(403, '仅主账号可使用云存储。')
    try:
        # Merge and Weiyun upload are now decoupled by default so Weiyun issues never block local MP4 creation/download
        cb = (lambda fp: _do_weiyun_upload(project_id, fp)) if req.auto_upload_weiyun else None
        return current.get().trigger_merge_final(project_id, req.segment_rel_paths, auto_upload_callback=cb)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/upload-cos", dependencies=[Depends(require_auth)])
async def action_upload_cos(project_id: str, rel_path: Optional[str] = None):
    detail = current.get().project_mgr.get_project_detail(project_id)
    finals = detail["videos"]["finals"]
    target_rel = rel_path or (finals[0]["rel_path"] if finals else None)
    if not target_rel:
        raise HTTPException(status_code=400, detail="当前项目尚无完整成片可上传，请先合并本地成片。")
    final_file = current.get().project_mgr.resolve_project_file(project_id, target_rel)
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
                current.get().update_progress(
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
            log_cb=lambda m: current.get().emit(project_id, "INFO", f"[腾讯云COS] {m}"),
            progress_cb=_on_prog,
        )
        res["rel_path"] = target_rel
        meta = current.get().project_mgr.load_meta(project_id)
        meta["cos"] = res
        cos_files = dict(meta.get("cos_files") or {})
        cos_files[target_rel] = res
        meta["cos_files"] = cos_files
        current.get().project_mgr.save_meta(project_id, meta)

    try:
        return current.get()._start_bg(project_id, "上传成片至腾讯云 COS", _cos_upload_job)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/upload-weiyun", dependencies=[Depends(require_auth)])
async def action_upload_weiyun(project_id: str, rel_path: Optional[str] = None):
    detail = current.get().project_mgr.get_project_detail(project_id)
    finals = detail["videos"]["finals"]
    target_rel = rel_path or (finals[0]["rel_path"] if finals else None)
    if not target_rel:
        raise HTTPException(status_code=400, detail="当前项目尚无完整成片可上传，请先合并成片。")
    final_file = current.get().project_mgr.resolve_project_file(project_id, target_rel)

    async def _upload_job(_job):
        await _do_weiyun_upload(project_id, final_file)

    try:
        return current.get()._start_bg(project_id, "上传腾讯微云并生成提取码链接", _upload_job)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/cancel", dependencies=[Depends(require_auth)])
async def action_cancel(project_id: str):
    ok = await current.get().cancel_job(project_id)
    return {"cancelled": ok}


# ---------- Step 6: Multi-Platform Publishing (Xiaohongshu / WeChat Channels / Douyin) & Covers ----------
@app.put("/api/projects/{project_id}/publish", dependencies=[Depends(require_auth)])
async def update_publish(project_id: str, req: PublishUpdateReq):
    meta = current.get().project_mgr.load_meta(project_id)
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
    current.get().project_mgr.save_meta(project_id, meta)
    return {"ok": True, "publish": pub}


@app.post("/api/projects/{project_id}/actions/publish-copy", dependencies=[Depends(require_auth)])
async def action_publish_copy(project_id: str, req: FeedbackReq):
    try:
        return current.get().trigger_publish_copy(project_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/generate-covers", dependencies=[Depends(require_auth)])
async def action_generate_covers(project_id: str, req: GenerateCoversReq):
    try:
        return current.get().trigger_generate_covers(
            project_id, req.hook_text, req.no_person, req.count, req.style_ref_id
        )
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/covers/refine", dependencies=[Depends(require_auth)])
async def action_refine_cover(project_id: str, req: RefineCoverReq):
    if not req.feedback.strip():
        raise HTTPException(status_code=400, detail="请填写封面修改意见。")
    try:
        return current.get().trigger_refine_cover(project_id, req.rel_path, req.feedback.strip())
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/covers/upload", dependencies=[Depends(require_auth)])
async def upload_custom_cover(project_id: str, file: UploadFile = File(...)):
    pdir = current.get().project_mgr._project_dir(project_id)
    cdir = pdir / "封面"
    cdir.mkdir(parents=True, exist_ok=True)
    fname = file.filename or 'custom_cover.png'
    if (Path(fname).name != fname or '\\' in fname or cdir.is_symlink()
            or Path(fname).suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}):
        raise HTTPException(400, '请上传 PNG、JPG 或 WebP 格式的封面')
    dst = cdir / fname
    if dst.exists() or dst.is_symlink():
        dst = cdir / f'{dst.stem}_{secrets.token_hex(5)}{dst.suffix}'
        fname = dst.name
    content = await file.read(50 * 1024 * 1024 + 1)
    if not content or len(content) > 50 * 1024 * 1024:
        raise HTTPException(400, '请上传不超过 50 MB 的封面图片')
    with dst.open('xb') as output:
        output.write(content)
    meta = current.get().project_mgr.load_meta(project_id)
    meta["publish"]["selected_cover"] = f"封面/{fname}"
    current.get().project_mgr.save_meta(project_id, meta)
    return {"ok": True, "rel_path": f"封面/{fname}"}


# ---------- Hybrid 720P Mode (Talking AI + Code Motion + Jianying Export) ----------
@app.put("/api/projects/{project_id}/frame-modes", dependencies=[Depends(require_auth)])
async def update_frame_modes(project_id: str, req: FrameModesReq):
    meta = current.get().project_mgr.load_meta(project_id)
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
    current.get().project_mgr.save_meta(project_id, meta)
    detail = current.get().project_mgr.get_project_detail(project_id)
    return {"ok": True, "hybrid": detail["hybrid"], "frame_modes": detail["frame_modes"]}


@app.put('/api/projects/{project_id}/hybrid/voice', dependencies=[Depends(require_auth)])
async def save_hybrid_voice(project_id: str, req: VoiceChoiceReq):
    from .hybrid_voice import get_ref
    if current.get().get_job_status(project_id).get('status') == 'running':
        raise HTTPException(status_code=409, detail='请等当前任务结束再修改音色')
    try:
        get_ref(current.get().asset_mgr, req.voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    d = current.get().project_mgr.get_project_detail(project_id)
    keys = {str(b['block_index']) for b in d['hybrid']['blocks'] if b['mode']=='motion'}
    if any(k not in keys or len(s)>1000 for k,s in req.motion_lines.items()):
        raise HTTPException(status_code=400, detail='时间轴已变化或台词过长')
    meta = current.get().project_mgr.load_meta(project_id)
    meta.update(voice_id=req.voice_id, motion_lines={k:s.strip() for k,s in req.motion_lines.items() if s.strip()})
    current.get().project_mgr.save_meta(project_id, meta)
    return {'ok':True}


@app.post('/api/projects/{project_id}/actions/hybrid-dub', dependencies=[Depends(require_auth)])
async def action_dub(project_id: str, block_index: Optional[int] = None):
    try:
        return current.get().trigger_dub(project_id, block_index)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/projects/{project_id}/actions/hybrid-render", dependencies=[Depends(require_auth)])
async def action_hybrid_render(project_id: str, req: HybridRenderReq):
    try:
        return current.get().trigger_hybrid_render(project_id, req.motion_only, req.sec_per_frame, req.motion_style)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/projects/{project_id}/actions/export-jianying", dependencies=[Depends(require_auth)])
async def action_export_jianying(project_id: str):
    detail = current.get().project_mgr.get_project_detail(project_id)
    pdir = current.get().project_mgr._project_dir(project_id)
    sel_cov = (detail.get("publish") or {}).get("selected_cover")
    cov_path = None
    if sel_cov:
        try:
            cov_path = current.get().project_mgr.resolve_project_file(project_id, sel_cov)
        except Exception:
            cov_path = None
    from .hybrid_voice import get_ref, published, FOLDER
    hdir = pdir / FOLDER
    for b in detail['hybrid']['blocks']:
        if b['mode']=='motion' and (hdir / '_voice').exists():
            ref = get_ref(current.get().asset_mgr, detail.get('voice_id'))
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
    video_mp4 = current.get().project_mgr.resolve_project_file(project_id, rel_path)
    suffix = Path(file.filename or 'rec.mp3').suffix.lower()
    if video_mp4.suffix.lower() != '.mp4' or suffix not in {'.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.webm', '.aiff'}:
        raise HTTPException(400, '请选择视频片段和有效的音频文件')
    tmp_audio = video_mp4.parent / f'_user_audio_{secrets.token_hex(10)}{suffix}'
    with tmp_audio.open('xb') as output:
        output.write(await file.read())
    try:
        await mux_custom_audio_onto_clip(ffmpeg, video_mp4, tmp_audio, video_mp4)
        meta = current.get().project_mgr.load_meta(project_id)
        meta.setdefault('manual_audio', {})[video_mp4.name] = video_mp4.stat().st_mtime_ns
        current.get().project_mgr.save_meta(project_id, meta)
    finally:
        tmp_audio.unlink(missing_ok=True)
    current.get().emit(project_id, "INFO", f"已将自录音频合入 720P 动效段：{video_mp4.name}", {"refresh": True})
    return {"ok": True}


# ---------- Live SSE Stream ----------
@app.get("/api/projects/{project_id}/events", dependencies=[Depends(require_auth)])
async def project_events(project_id: str, request: Request):
    runner = current.get()
    q = runner.subscribe(project_id)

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
            runner.unsubscribe(project_id, q)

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
