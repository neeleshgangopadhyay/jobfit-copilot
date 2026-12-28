"""One small HTTP helper for every source: JSON, HTML text, or file bytes, with
a disk cache, a timeout and polite retries. Standard library only (urllib).

Why a disk cache: re-running the same search during development should cost
nothing, and a site should not see the same request twice in a day.

Secrets: API keys can travel in query strings, so URLs are never printed or
logged whole. `redact()` strips them from every error message.

Day 3 adds `post_json` for Workday career sites, whose public search endpoint
takes a small JSON body (POST) instead of query-string parameters.

Certificates: some official sites (BEL) send an incomplete certificate chain.
Browsers fetch the missing piece; Python's own check does not, and fails with
CERTIFICATE_VERIFY_FAILED. `truststore` makes Python use the operating
system's verifier (Windows does fetch missing pieces). Verification stays ON;
it is never switched off. Without truststore installed, Python's default is used.

Rate limits: on HTTP 429 the server's Retry-After wait is honoured (max 60 s).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

try:  # use the OS certificate store when available (see module docstring)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

USER_AGENT = "Mozilla/5.0 (compatible; JobFitCopilot/0.3; personal job search)"
_SECRET_PARAMS = re.compile(r"(app_key|app_id|api_key|key|token)=[^&]+", re.IGNORECASE)


def redact(url: str) -> str:
    return _SECRET_PARAMS.sub(lambda m: f"{m.group(1)}=***", url)


class FetchError(RuntimeError):
    """Raised with a message that is safe to show (no secrets)."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def _cache_path(cache_dir: Optional[Path], key: str, suffix: str) -> Optional[Path]:
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keyed by a hash of the full request; the file never contains the URL itself.
    return cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + suffix)


def _fresh(path: Optional[Path], ttl_hours: float) -> bool:
    return bool(path and path.exists() and (time.time() - path.stat().st_mtime) < ttl_hours * 3600)


def _retry_after(exc: urllib.error.HTTPError) -> Optional[float]:
    """Seconds the server asked us to wait (Retry-After header), capped at 60."""
    value = (exc.headers or {}).get("Retry-After") if exc.headers is not None else None
    try:
        return min(float(value), 60.0) if value is not None else None
    except (TypeError, ValueError):
        return None   # an HTTP-date value: fall back to our own backoff


def fetch_bytes(
    url: str, accept: str = "*/*", timeout: float = 30.0, retries: int = 2,
    max_bytes: int = 25_000_000, data: Optional[bytes] = None,
    content_type: Optional[str] = None,
) -> bytes:
    """GET (or POST, when `data` is given) a URL and return the body.

    Retries only errors that might pass (429, 5xx, network). A 4xx such as 401
    (bad key) or 404 (wrong board name) is not retried: asking again cannot fix
    it, and hammering a site is how you get blocked. `max_bytes` stops a huge or
    endless download from filling the disk.
    """
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
    last_error: Optional[FetchError] = None
    for attempt in range(retries + 1):
        wait = 2 ** attempt * 2  # 2 s, then 4 s
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                body = resp.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise FetchError(f"Response larger than {max_bytes} bytes from {redact(url)}")
            return body
        except urllib.error.HTTPError as exc:
            last_error = FetchError(f"HTTP {exc.code} from {redact(url)}", status=exc.code)
            if exc.code != 429 and exc.code < 500:
                break
            if exc.code == 429:
                wait = _retry_after(exc) or wait * 5   # rate limited: back off harder (10 s, 20 s)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = FetchError(f"{type(exc).__name__} for {redact(url)}: {exc}")
        if attempt < retries:
            time.sleep(wait)
    assert last_error is not None
    raise last_error


def _decode_json(body: bytes, url: str) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FetchError(f"Not valid JSON from {redact(url)}: {exc}") from None


def get_json(
    url: str,
    cache_dir: Optional[Path] = None,
    ttl_hours: float = 12.0,
    timeout: float = 30.0,
    retries: int = 2,
) -> tuple[Any, bool]:
    """Fetch JSON. Returns (data, came_from_cache)."""
    cache_file = _cache_path(cache_dir, url, ".json")
    if _fresh(cache_file, ttl_hours):
        return json.loads(cache_file.read_text(encoding="utf-8")), True
    data = _decode_json(fetch_bytes(url, accept="application/json", timeout=timeout,
                                    retries=retries), url)
    if cache_file is not None:
        cache_file.write_text(json.dumps(data), encoding="utf-8")
    return data, False


def post_json(
    url: str,
    body: dict[str, Any],
    cache_dir: Optional[Path] = None,
    ttl_hours: float = 12.0,
    timeout: float = 30.0,
) -> tuple[Any, bool]:
    """POST a JSON body, get JSON back. Returns (data, came_from_cache).
    The cache key is the URL plus the body, so each search is cached separately."""
    payload = json.dumps(body, sort_keys=True)
    cache_file = _cache_path(cache_dir, url + "\n" + payload, ".json")
    if _fresh(cache_file, ttl_hours):
        return json.loads(cache_file.read_text(encoding="utf-8")), True
    raw = fetch_bytes(url, accept="application/json", timeout=timeout,
                      data=payload.encode("utf-8"), content_type="application/json")
    data = _decode_json(raw, url)
    if cache_file is not None:
        cache_file.write_text(json.dumps(data), encoding="utf-8")
    return data, False


def get_text(
    url: str, cache_dir: Optional[Path] = None, ttl_hours: float = 12.0, timeout: float = 30.0,
) -> tuple[str, bool]:
    """Fetch a web page as text. Returns (html, came_from_cache)."""
    cache_file = _cache_path(cache_dir, url, ".html")
    if _fresh(cache_file, ttl_hours):
        return cache_file.read_text(encoding="utf-8"), True
    body = fetch_bytes(url, accept="text/html,application/xhtml+xml", timeout=timeout)
    text = body.decode("utf-8", errors="replace")
    if cache_file is not None:
        cache_file.write_text(text, encoding="utf-8")
    return text, False