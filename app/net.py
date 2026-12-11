"""Small HTTP helpers built on the standard library (no extra dependencies).

Tokens are attached with add_unredirected_header so they are never forwarded
to a different host after a redirect (e.g. to a CDN).
"""
from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request

from .config import load_settings

USER_AGENT = "LocalLLMStudio/1.0 (+local app)"

try:
    import certifi  # bundled CA certificates, fixes SSL errors on some macOS Python installs

    _CAFILE = os.environ.get("SSL_CERT_FILE") or certifi.where()
except ImportError:  # pragma: no cover
    _CAFILE = os.environ.get("SSL_CERT_FILE")

SSL_CTX = ssl.create_default_context(cafile=_CAFILE) if _CAFILE else ssl.create_default_context()
_opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=SSL_CTX))


class HttpError(Exception):
    def __init__(self, status: int, message: str, headers=None):
        super().__init__(message)
        self.status = status
        self.headers = headers or {}


def _auth_for(url: str) -> str | None:
    host = urllib.parse.urlparse(url).hostname or ""
    s = load_settings()
    if host in ("huggingface.co", "hf.co") and s.get("hf_token"):
        return f"Bearer {s['hf_token']}"
    if host == "api.github.com" and s.get("github_token"):
        return f"Bearer {s['github_token']}"
    return None


def build_request(url: str, method: str = "GET", headers: dict | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, method=method)
    req.add_header("User-Agent", USER_AGENT)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    auth = _auth_for(url)
    if auth:
        req.add_unredirected_header("Authorization", auth)
    return req


def open_url(url: str, method: str = "GET", headers: dict | None = None, timeout: float = 30):
    req = build_request(url, method, headers)
    try:
        return _opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read(2000).decode("utf-8", "replace")
        except Exception:
            pass
        raise HttpError(e.code, body or str(e), dict(e.headers or {})) from None
    except urllib.error.URLError as e:
        raise HttpError(0, f"Network error: {e.reason}") from None
    except TimeoutError:
        raise HttpError(0, "Network timeout") from None


def get_json(url: str, headers: dict | None = None, timeout: float = 30):
    with open_url(url, headers=headers, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_text(url: str, headers: dict | None = None, timeout: float = 30, limit: int = 2_000_000) -> str:
    with open_url(url, headers=headers, timeout=timeout) as r:
        return r.read(limit).decode("utf-8", "replace")


def head_size(url: str) -> int | None:
    """Content length of a URL after redirects (None if unknown)."""
    try:
        with open_url(url, method="HEAD", timeout=20) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except HttpError:
        return None
