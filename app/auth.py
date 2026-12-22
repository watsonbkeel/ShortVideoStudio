import hashlib
import hmac
import secrets
import time
from collections import defaultdict
from typing import Dict, List, Optional

from fastapi import Cookie, HTTPException, Request, Response

from .config import StudioConfigManager

COOKIE_NAME = "svs_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
MAX_FAILS = 5
LOCKOUT_SECONDS = 600

# ip -> list of failed unix timestamps
_failed_attempts: Dict[str, List[float]] = defaultdict(list)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request) -> None:
    ip = _client_ip(request)
    now = time.time()
    recent = [t for t in _failed_attempts[ip] if now - t < LOCKOUT_SECONDS]
    _failed_attempts[ip] = recent
    if len(recent) >= MAX_FAILS:
        wait_min = int((LOCKOUT_SECONDS - (now - recent[0])) / 60) + 1
        raise HTTPException(
            status_code=429,
            detail=f"密码错误次数过多，请约 {wait_min} 分钟后再试。",
        )


def record_login_fail(request: Request) -> None:
    _failed_attempts[_client_ip(request)].append(time.time())


def clear_login_fails(request: Request) -> None:
    _failed_attempts.pop(_client_ip(request), None)


def _sign(payload: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def create_session_token(secret: str) -> str:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    nonce = secrets.token_hex(12)
    payload = f"{exp}.{nonce}"
    sig = _sign(payload, secret)
    return f"{payload}.{sig}"


def verify_session_token(token: Optional[str], secret: str) -> bool:
    if not token or not secret:
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    exp_s, nonce, sig = parts
    try:
        if int(exp_s) < int(time.time()):
            return False
    except ValueError:
        return False
    expected = _sign(f"{exp_s}.{nonce}", secret)
    return hmac.compare_digest(sig, expected)


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=COOKIE_NAME, path="/")


def make_auth_dependency(cfg_mgr: StudioConfigManager):
    def require_auth(svs_session: Optional[str] = Cookie(default=None)):
        secret = cfg_mgr.load().get("session_secret", "")
        if not verify_session_token(svs_session, secret):
            raise HTTPException(status_code=401, detail="未登录或登录已过期，请重新输入密码。")
        return True

    return require_auth
