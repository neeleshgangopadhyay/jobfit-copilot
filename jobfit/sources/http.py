"""One small HTTP helper for every API source: JSON GET with a cache, a timeout
and polite retries. Standard library only (urllib).

Why a disk cache: Adzuna's free tier is about 1,000 calls a month. During
development the same search runs dozens of times; the cache makes those free.

Secrets: API keys travel in query strings for Adzuna, so URLs are never
printed or logged whole. `redact()` strips them from every error message.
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

USER_AGENT = "JobFitCopilot/0.1 (personal job search; contact via GitHub)"
_SECRET_PARAMS = re.compile(r"(app_key|app_id|api_key|key|token)=[^&]+", re.IGNORECASE)


def redact(url: str) -> str:
    return _SECRET_PARAMS.sub(lambda m: f"{m.group(1)}=***", url)


class FetchError(RuntimeError):
    """Raised with a message that is safe to show (no secrets)."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def get_json(
    url: str,
    cache_dir: Optional[Path] = None,
    ttl_hours: float = 12.0,
    timeout: float = 20.0,
    retries: int = 2,
) -> tuple[Any, bool]:
    """Fetch JSON. Returns (data, came_from_cache).

    Retries only on errors that might pass (429 rate limit, 5xx, network).
    A 4xx such as 401 (bad key) or 404 (wrong board name) is not retried:
    asking again cannot fix it, and hammering a site is how you get blocked.
    """
    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # The cache key is a hash of the full URL (keys included) so different
        # searches never collide; the file holds only the response, never the URL.
        cache_file = cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
        if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < ttl_hours * 3600:
            return json.loads(cache_file.read_text(encoding="utf-8")), True

    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    last_error: Optional[FetchError] = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if cache_file is not None:
                cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data, False
        except urllib.error.HTTPError as exc:
            last_error = FetchError(f"HTTP {exc.code} from {redact(url)}", status=exc.code)
            if exc.code != 429 and exc.code < 500:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = FetchError(f"{type(exc).__name__} for {redact(url)}: {exc}")
        if attempt < retries:
            time.sleep(2 ** attempt * 2)  # 2 s, then 4 s
    assert last_error is not None
    raise last_error