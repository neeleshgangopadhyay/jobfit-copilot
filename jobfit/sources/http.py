"""One small HTTP helper for every source: JSON, HTML text, or file bytes, with
a disk cache, a timeout and polite retries. Standard library only (urllib).

Why a disk cache: re-running the same search during development should cost
nothing, and a site should not see the same request twice in a day.

Secrets: API keys can travel in query strings, so URLs are never printed or
logged whole. `redact()` strips them from every error message.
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

USER_AGENT = "Mozilla/5.0 (compatible; JobFitCopilot/0.2; personal job search)"
_SECRET_PARAMS = re.compile(r"(app_key|app_id|api_key|key|token)=[^&]+", re.IGNORECASE)


def redact(url: str) -> str:
    return _SECRET_PARAMS.sub(lambda m: f"{m.group(1)}=***", url)


class FetchError(RuntimeError):
    """Raised with a message that is safe to show (no secrets)."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def _cache_path(cache_dir: Optional[Path], url: str, suffix: str) -> Optional[Path]:
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keyed by a hash of the full URL; the file never contains the URL itself.
    return cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + suffix)


def _fresh(path: Optional[Path], ttl_hours: float) -> bool:
    return bool(path and path.exists() and (time.time() - path.stat().st_mtime) < ttl_hours * 3600)


def fetch_bytes(
    url: str, accept: str = "*/*", timeout: float = 30.0, retries: int = 2,
    max_bytes: int = 25_000_000,
) -> bytes:
    """GET a URL and return the body.

    Retries only errors that might pass (429, 5xx, network). A 4xx such as 401
    (bad key) or 404 (wrong board name) is not retried: asking again cannot fix
    it, and hammering a site is how you get blocked. `max_bytes` stops a huge or
    endless download from filling the disk.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    last_error: Optional[FetchError] = None
    for attempt in range(retries + 1):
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
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = FetchError(f"{type(exc).__name__} for {redact(url)}: {exc}")
        if attempt < retries:
            time.sleep(2 ** attempt * 2)  # 2 s, then 4 s
    assert last_error is not None
    raise last_error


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
    body = fetch_bytes(url, accept="application/json", timeout=timeout, retries=retries)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FetchError(f"Not valid JSON from {redact(url)}: {exc}") from None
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