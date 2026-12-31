import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path
from typing import Any, Dict, List

STUDIO_CODE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE_ROOT = Path(
    os.environ.get(
        "STUDIO_WORKSPACE_ROOT",
        "/Users/watson/Documents/宣传推广/寒假冲刺/5天培训获奖",
    )
)
DEFAULT_SKILL_DIR = Path("/Users/watson/.gemini/config/skills/short-video-production")
DEFAULT_AGY_BIN = "/Users/watson/.local/bin/agy"
DEFAULT_FFMPEG_BIN = "/Users/watson/.local/bin/ffmpeg"
DEFAULT_INIT_PASSWORD = os.environ.get("STUDIO_PASSWORD", "")


def hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex()


def mask_secret(val: str) -> str:
    if not val or len(val) < 10:
        return "****" if val else ""
    return f"{val[:6]}...{val[-4:]}"


def get_tailscale_ip() -> str:
    for cmd in (["tailscale", "ip", "-4"], ["/Applications/Tailscale.app/Contents/MacOS/Tailscale", "ip", "-4"]):
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=3).decode().strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return ""


class StudioConfigManager:
    def __init__(self, workspace_root: Path = DEFAULT_WORKSPACE_ROOT):
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.studio_dir = self.workspace_root / "_studio"
        self.studio_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.studio_dir / "studio_config.json"
        self.skill_config_path = DEFAULT_SKILL_DIR / "config.json"
        self._ensure_config()

    def _ensure_config(self) -> None:
        if self.config_path.exists():
            return
        if not DEFAULT_INIT_PASSWORD:
            raise RuntimeError(
                "首次启动需要设置初始登录密码：请设置环境变量 STUDIO_PASSWORD 后重试。"
            )
        salt = secrets.token_hex(16)
        cfg = {
            "workspace_root": str(self.workspace_root),
            "skill_dir": str(DEFAULT_SKILL_DIR),
            "agy_bin": DEFAULT_AGY_BIN,
            "ffmpeg_bin": DEFAULT_FFMPEG_BIN,
            "port": int(os.environ.get("STUDIO_PORT", "8765")),
            "password_salt": salt,
            "password_hash": hash_password(DEFAULT_INIT_PASSWORD, salt),
            "session_secret": secrets.token_hex(32),
            "default_agent_model": "gemini-4-neon-high",
            "default_video_strategy": {
                "mode": "cost_optimal_30s",
                "job_model": "seedance-2.5-job-w",
                "job_price": 6.0,
                "job_max_sec": 30,
                "sec_model": "seedance-2.5-sec-a",
                "sec_price": 0.32,
                "resolution": "720p",
            },
            "weiyun": {
                "folder_path": ["AI+小程序培训课件", "宣传", "寒假招生"],
                "extract_code": "chen",
                "auto_upload": False,
            },
            "cos": self._default_cos_config(),
            "llm_orchestrator": self._default_llm_orchestrator(),
        }
        self._write_json(self.config_path, cfg)

    @staticmethod
    def _default_cos_config() -> Dict[str, Any]:
        return {
            "secret_id": "",
            "secret_key": "",
            "region": "ap-guangzhou",
            "bucket": "",
            "prefix": "short-videos/寒假招生",
            "custom_domain": "",
            "public_read": False,
            "sign_expire_hours": 168,
        }

    @staticmethod
    def _default_llm_orchestrator() -> Dict[str, Any]:
        return {
            "provider": "agy",  # agy | custom_api
            "agy_effort": "auto",  # auto | none | low | medium | high | xhigh | max
            "fallback_to_custom": False,
            "api_format": "openai",  # openai | anthropic
            "base_url": "https://aitoken.men/v1",
            "api_key": "",
            "model": "gpt-5.2",
            "reasoning_effort": "high",  # auto | none | low | medium | high | xhigh | max
            "max_tokens": 16384,
        }

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write_json(path: Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.' + secrets.token_hex(8) + '.tmp')
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    def load(self) -> Dict[str, Any]:
        return self._read_json(self.config_path)

    def save(self, data: Dict[str, Any]) -> Dict[str, Any]:
        self._write_json(self.config_path, data)
        return data

    @property
    def member_path(self) -> Path:
        return self.studio_dir / "member_credentials.json"

    def accounts(self):
        yield "owner", self.load()
        if self.member_path.is_file():
            yield "member", self._read_json(self.member_path)

    def provision_member(self, password: str) -> None:
        if len(password.strip()) < 4 or self.verify_password(password):
            raise ValueError("请为新账号指定独立密码")
        # Exclusive creation: a redeploy must never reset a changed password.
        fd = os.open(self.member_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._credentials(password), f)

    @staticmethod
    def _credentials(password: str) -> Dict[str, str]:
        salt = secrets.token_hex(16)
        return {"password_salt": salt, "password_hash": hash_password(password, salt),
                "session_secret": secrets.token_hex(32)}

    @staticmethod
    def matches(password: str, cfg: Dict[str, Any]) -> bool:
        expected = cfg.get("password_hash", "")
        salt = cfg.get("password_salt", "")
        if not expected or not salt:
            return False
        actual = hash_password(password, salt)
        return secrets.compare_digest(actual, expected)

    def verify_password(self, password: str) -> bool:
        return self.matches(password, self.load())

    def authenticate(self, password: str):
        matches = [(name, cfg["session_secret"]) for name, cfg in self.accounts()
                   if self.matches(password, cfg)]
        return matches[0] if len(matches) == 1 else (None, None)

    def update_password(self, new_password: str, account: str = "owner") -> str:
        accounts = dict(self.accounts())
        if any(self.matches(new_password, cfg) for name, cfg in accounts.items() if name != account):
            raise ValueError("该密码不可用，请换一个密码。")
        cfg = accounts[account]
        cfg.update(self._credentials(new_password))
        self._write_json(self.config_path if account == "owner" else self.member_path, cfg)
        return cfg["session_secret"]

    def load_skill_config(self) -> Dict[str, Any]:
        if not self.skill_config_path.exists():
            return {"image_provider": {}, "video_provider": {"models": {}}, "tools": {}}
        return self._read_json(self.skill_config_path)

    def save_skill_config(self, skill_cfg: Dict[str, Any]) -> Dict[str, Any]:
        self._write_json(self.skill_config_path, skill_cfg)
        return skill_cfg

    def get_public_settings(self) -> Dict[str, Any]:
        cfg = self.load()
        sc = self.load_skill_config()
        sc.setdefault("video_provider", {}).setdefault("models", {})
        img = dict(sc.get("image_provider", {}))
        img["api_key_masked"] = mask_secret(img.get("api_key", ""))
        img.pop("api_key", None)

        vid = dict(sc.get("video_provider", {}))
        vid["api_key_masked"] = mask_secret(vid.get("api_key", ""))
        vid.pop("api_key", None)

        orch = {**self._default_llm_orchestrator(), **(cfg.get("llm_orchestrator") or {})}
        orch["api_key_masked"] = mask_secret(orch.get("api_key", ""))
        orch["has_api_key"] = bool((orch.get("api_key") or "").strip())
        orch.pop("api_key", None)

        cos_c = {**self._default_cos_config(), **(cfg.get("cos") or {})}
        cos_c["secret_id_masked"] = mask_secret(cos_c.get("secret_id", ""))
        cos_c["secret_key_masked"] = mask_secret(cos_c.get("secret_key", ""))
        cos_c["configured"] = bool(
            (cos_c.get("secret_id") or "").strip()
            and (cos_c.get("secret_key") or "").strip()
            and (cos_c.get("region") or "").strip()
            and (cos_c.get("bucket") or "").strip()
        )
        cos_c.pop("secret_key", None)

        video_strategy = {
            "mode": "cost_optimal_30s",
            "job_model": "seedance-2.5-job-w",
            "sec_model": "seedance-2.5-sec-a",
            **(cfg.get("default_video_strategy") or {}),
        }
        return {
            "workspace_root": cfg.get("workspace_root", str(self.workspace_root)),
            "skill_dir": cfg.get("skill_dir", str(DEFAULT_SKILL_DIR)),
            "port": cfg.get("port", 8765),
            "tailscale_ip": get_tailscale_ip(),
            "default_agent_model": cfg.get("default_agent_model", "gemini-4-neon-high"),
            "default_video_strategy": video_strategy,
            "weiyun": cfg.get("weiyun", {}),
            "cos": cos_c,
            "llm_orchestrator": orch,
            "image_provider": img,
            "video_provider": vid,
        }

    def list_agy_models(self) -> List[Dict[str, str]]:
        agy_bin = self.load().get("agy_bin", DEFAULT_AGY_BIN)
        try:
            out = subprocess.check_output([agy_bin, "models"], stderr=subprocess.DEVNULL, timeout=15).decode()
            models = []
            for line in out.splitlines():
                line = line.strip()
                if "\t" in line:
                    mid, label = line.split("\t", 1)
                    models.append({"id": mid.strip(), "label": label.strip()})
            if models:
                return models
        except Exception:
            pass
        return [
            {"id": "gemini-4-neon-high", "label": "Gemini Neon (High)"},
            {"id": "gemini-4-neon-xhigh", "label": "Gemini Neon (XHigh)"},
            {"id": "gemini-4-neon-medium", "label": "Gemini Neon (Medium)"},
            {"id": "gemini-helium-high", "label": "Gemini Helium (High)"},
        ]
