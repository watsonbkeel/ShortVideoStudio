import hashlib
import hmac
import mimetypes
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

import httpx

COS_SERVICE_HOST = "service.cos.myqcloud.com"


def _cos_host(bucket: str, region: str) -> str:
    return f"{bucket.strip()}.cos.{region.strip()}.myqcloud.com"


def _cos_quote(val: str) -> str:
    """COS XML API v5 standard RFC3986 percent-encoding (uppercase hex like %2F)."""
    return quote(str(val), safe="-_.~")


def _build_cos_signature(
    secret_id: str,
    secret_key: str,
    method: str,
    uri_path: str,
    host: str,
    expire_seconds: int = 3600,
    extra_headers: Optional[Dict[str, str]] = None,
    query_params: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build Tencent Cloud COS XML API v5 authorization & query signature (q-sign-algorithm=sha1)."""
    now = int(time.time())
    start_ts = now - 60
    end_ts = now + max(60, int(expire_seconds))
    key_time = f"{start_ts};{end_ts}"

    sign_key = hmac.new(
        secret_key.encode("utf-8"),
        key_time.encode("utf-8"),
        hashlib.sha1,
    ).hexdigest()

    # Canonical headers (sorted lowercase keys, lowercase hex URL-encoded values)
    hdrs: Dict[str, str] = {"host": host}
    if extra_headers:
        for k, v in extra_headers.items():
            hdrs[k.lower().strip()] = str(v).strip()
    sorted_hdr_keys = sorted(hdrs.keys())
    header_list = ";".join(sorted_hdr_keys)
    http_headers = "&".join(f"{_cos_quote(k)}={_cos_quote(hdrs[k])}" for k in sorted_hdr_keys)

    # Canonical query params
    qmap: Dict[str, str] = {}
    if query_params:
        for k, v in query_params.items():
            qmap[k.lower().strip()] = str(v)
    sorted_q_keys = sorted(qmap.keys())
    param_list = ";".join(sorted_q_keys)
    http_params = "&".join(f"{_cos_quote(k)}={_cos_quote(qmap[k])}" for k in sorted_q_keys)

    # COS V5 spec: uri_path must start with '/' and be unquoted UTF-8
    norm_path = uri_path if uri_path.startswith("/") else f"/{uri_path}"
    http_string = f"{method.lower()}\n{norm_path}\n{http_params}\n{http_headers}\n"
    sha1_http = hashlib.sha1(http_string.encode("utf-8")).hexdigest()
    string_to_sign = f"sha1\n{key_time}\n{sha1_http}\n"
    signature = hmac.new(
        sign_key.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha1,
    ).hexdigest()

    auth = (
        f"q-sign-algorithm=sha1"
        f"&q-ak={secret_id}"
        f"&q-sign-time={key_time}"
        f"&q-key-time={key_time}"
        f"&q-header-list={header_list}"
        f"&q-url-param-list={param_list}"
        f"&q-signature={signature}"
    )
    return {
        "authorization": auth,
        "key_time": key_time,
        "signature": signature,
        "end_ts": str(end_ts),
    }


def _validate_cos_cfg(cos_cfg: Dict[str, Any]) -> Dict[str, Any]:
    sid = (cos_cfg.get("secret_id") or "").strip()
    skey = (cos_cfg.get("secret_key") or "").strip()
    region = (cos_cfg.get("region") or "").strip()
    bucket = (cos_cfg.get("bucket") or "").strip()
    if not sid or not skey or not region or not bucket:
        raise ValueError("腾讯云 COS 配置不完整，请先填写 SecretId、SecretKey、地域（Region）和存储桶（Bucket-APPID）。")
    if "-" not in bucket:
        raise ValueError("腾讯云 COS 存储桶名称格式通常为「桶名-APPID」（例如 video-1251234567），请核对。")
    return {
        "secret_id": sid,
        "secret_key": skey,
        "region": region,
        "bucket": bucket,
        "prefix": (cos_cfg.get("prefix") or "short-videos").strip().strip("/"),
        "custom_domain": (cos_cfg.get("custom_domain") or "").strip().rstrip("/"),
        "public_read": bool(cos_cfg.get("public_read", False)),
        "sign_expire_hours": max(1, min(8760, int(cos_cfg.get("sign_expire_hours") or 168))),
    }


async def list_cos_buckets(secret_id: str, secret_key: str) -> List[Dict[str, str]]:
    sid = (secret_id or "").strip()
    skey = (secret_key or "").strip()
    if not sid or not skey:
        raise ValueError("请先填写 SecretId 和 SecretKey。")
    sig = _build_cos_signature(
        secret_id=sid,
        secret_key=skey,
        method="GET",
        uri_path="/",
        host=COS_SERVICE_HOST,
        expire_seconds=600,
    )
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(
            f"https://{COS_SERVICE_HOST}/",
            headers={"Host": COS_SERVICE_HOST, "Authorization": sig["authorization"]},
        )
    if r.status_code != 200:
        raise RuntimeError(f"拉取存储桶列表失败 HTTP {r.status_code}: {r.text[:260]}")
    buckets: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(r.text)
        for b in root.findall(".//Bucket"):
            name = (b.findtext("Name") or "").strip()
            loc = (b.findtext("Location") or "").strip()
            if name:
                buckets.append({"bucket": name, "region": loc})
    except Exception as e:
        raise RuntimeError(f"解析存储桶 XML 失败：{e}")
    return buckets


async def test_cos_connection(cos_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _validate_cos_cfg(cos_cfg)
    host = _cos_host(cfg["bucket"], cfg["region"])
    url = f"https://{host}/"
    sig = _build_cos_signature(
        secret_id=cfg["secret_id"],
        secret_key=cfg["secret_key"],
        method="HEAD",
        uri_path="/",
        host=host,
        expire_seconds=600,
    )
    t0 = time.time()
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.head(url, headers={"Host": host, "Authorization": sig["authorization"]})
    ms = int((time.time() - t0) * 1000)
    if r.status_code == 200:
        return {
            "ok": True,
            "latency_ms": ms,
            "bucket": cfg["bucket"],
            "region": cfg["region"],
            "message": f"存储桶 {cfg['bucket']} ({cfg['region']}) 连通正常！",
        }
    if r.status_code == 403:
        # Try listing buckets owned by this key so we can immediately tell the user if bucket belongs to another APPID!
        owned_hint = ""
        try:
            owned = await list_cos_buckets(cfg["secret_id"], cfg["secret_key"])
            if owned:
                names = "、".join(f"{b['bucket']} ({b['region']})" for b in owned[:5])
                owned_hint = f" 当前密钥有权限的存储桶为：{names}（请核对 APPID 或点击「拉取我的存储桶」一键选择）。"
        except Exception:
            pass
        raise RuntimeError(
            f"无权访问存储桶 {cfg['bucket']} (HTTP 403 AccessDenied)：请确认密钥与存储桶属于同一腾讯云账号且具备读写权限。{owned_hint}"
        )
    if r.status_code == 404:
        raise RuntimeError(f"存储桶不存在 (HTTP 404)：请检查 Bucket（{cfg['bucket']}）与地域（{cfg['region']}）是否匹配。")
    raise RuntimeError(f"COS 连接失败 HTTP {r.status_code}")


async def upload_file_to_cos(
    cos_cfg: Dict[str, Any],
    local_file: Path,
    object_name: str,
    log_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    cfg = _validate_cos_cfg(cos_cfg)
    if not local_file.exists():
        raise FileNotFoundError(f"待上传文件不存在：{local_file}")

    prefix = cfg["prefix"]
    clean_name = object_name.lstrip("/")
    object_key = f"{prefix}/{clean_name}" if prefix else clean_name
    uri_path = f"/{object_key}"
    encoded_path = quote(uri_path, safe="/")

    host = _cos_host(cfg["bucket"], cfg["region"])
    put_url = f"https://{host}{encoded_path}"
    file_size = local_file.stat().st_size
    content_type, _ = mimetypes.guess_type(str(local_file))
    content_type = content_type or "application/octet-stream"

    # Sign Host header only (standard COS V5 practice — avoids Content-Type/chunked mismatch on large uploads)
    sig = _build_cos_signature(
        secret_id=cfg["secret_id"],
        secret_key=cfg["secret_key"],
        method="PUT",
        uri_path=uri_path,
        host=host,
        expire_seconds=3600,
    )

    if log_cb:
        log_cb(f"正在上传至腾讯云 COS：{cfg['bucket']} ({cfg['region']}) → {object_key} ({round(file_size / (1024 * 1024), 2)} MB)")

    async def _file_chunks():
        sent = 0
        chunk_size = 512 * 1024
        with local_file.open("rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                sent += len(chunk)
                if progress_cb:
                    progress_cb(sent, file_size)
                yield chunk

    headers = {
        "Host": host,
        "Content-Type": content_type,
        "Content-Length": str(file_size),
        "Authorization": sig["authorization"],
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=600.0, write=600.0, pool=30.0)) as client:
        r = await client.put(put_url, headers=headers, content=_file_chunks())

    if r.status_code not in (200, 201, 204):
        hint = ""
        if r.status_code == 403 and "AccessDenied" in r.text:
            try:
                owned = await list_cos_buckets(cfg["secret_id"], cfg["secret_key"])
                if owned and not any(b["bucket"] == cfg["bucket"] for b in owned):
                    names = "、".join(f"{b['bucket']} ({b['region']})" for b in owned[:5])
                    hint = f"\n👉 检测到当前 SecretId 不拥有桶 {cfg['bucket']}，该密钥名下可用存储桶：{names}。请到「模型与云存储配置」切换存储桶后重试！"
            except Exception:
                pass
        raise RuntimeError(f"腾讯云 COS 上传失败 HTTP {r.status_code}: {r.text[:300]}{hint}")

    # Build direct / pre-signed download URL
    base_domain = cfg["custom_domain"] if cfg["custom_domain"] else f"https://{host}"
    if not base_domain.startswith("http"):
        base_domain = f"https://{base_domain}"
    public_url = f"{base_domain}{encoded_path}"

    expire_sec = cfg["sign_expire_hours"] * 3600
    if cfg["public_read"]:
        download_url = public_url
        expires_at = None
    else:
        get_host = base_domain.replace("https://", "").replace("http://", "").split("/")[0]
        get_sig = _build_cos_signature(
            secret_id=cfg["secret_id"],
            secret_key=cfg["secret_key"],
            method="GET",
            uri_path=uri_path,
            host=get_host,
            expire_seconds=expire_sec,
        )
        download_url = f"{public_url}?{get_sig['authorization']}"
        expires_at = int(get_sig["end_ts"])

    result = {
        "provider": "tencent_cos",
        "bucket": cfg["bucket"],
        "region": cfg["region"],
        "object_key": object_key,
        "filename": local_file.name,
        "size_mb": round(file_size / (1024 * 1024), 2),
        "url": download_url,
        "public_url": public_url,
        "public_read": cfg["public_read"],
        "sign_expire_hours": cfg["sign_expire_hours"],
        "expires_at": expires_at,
        "uploaded_at": int(time.time()),
    }
    if log_cb:
        log_cb(f"✅ 腾讯云 COS 上传完成！对象路径：{object_key}")
    return result
