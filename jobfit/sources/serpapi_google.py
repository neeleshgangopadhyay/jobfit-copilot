"""Google Jobs results through SerpApi (licensed API, optional, off by default).

Why not scrape Google directly: since January 2025 Google's search results need
JavaScript, so plain requests (what JobSpy does) get "no job data returned",
and automated browsers get a CAPTCHA. Getting round that means evading bot
detection, which this project does not do. SerpApi is a paid service with a
free plan (250 searches/month) that returns Google Jobs results as JSON.

    GET https://serpapi.com/search.json?engine=google_jobs&q=<query>&gl=in&hl=en&api_key=...
    -> {"jobs_results": [{"title", "company_name", "location", "via",
        "description", "job_id", "detected_extensions": {"posted_at",
        "schedule_type", "salary", "work_from_home"}, "apply_options":
        [{"title", "link"}], "share_link"}, ...]}

Budget: every real (non-cached) call is counted in the api_usage table; the run
stops before going over `max_calls_per_month`. Cached responses (12 h) cost 0.
The key comes from .env (SERPAPI_API_KEY) and is redacted from every message.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlencode

from ..core.db import Database
from ..core.normalise import clean_whitespace, guess_job_type, looks_remote
from ..core.schema import Job
from .http import FetchError, get_json

SOURCE = "google_jobs"
BASE = "https://serpapi.com/search.json"


class QuotaExceeded(RuntimeError):
    pass


def build_url(query: str, api_key: str, gl: str = "in") -> str:
    return BASE + "?" + urlencode({"engine": "google_jobs", "q": query, "gl": gl,
                                   "hl": "en", "api_key": api_key})


def parse_results(payload: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    for r in (payload or {}).get("jobs_results") or []:
        try:
            ext = r.get("detected_extensions") or {}
            options = r.get("apply_options") or []
            url = (options[0].get("link") if options else None) or r.get("share_link") or ""
            title = clean_whitespace(r.get("title") or "")
            location = r.get("location") or ""
            jobs.append(Job(
                source=SOURCE,
                source_id=str(r["job_id"])[:200],
                title=title,
                company=r.get("company_name") or "",
                url=url,
                description=clean_whitespace(r.get("description") or ""),
                location=location,
                is_remote=bool(ext.get("work_from_home")) or looks_remote(title, location),
                job_type=guess_job_type(title, (ext.get("schedule_type") or "").lower().replace("-", "_").replace(" ", "_")),
                raw={"via": r.get("via"), "posted_at_text": ext.get("posted_at"),
                     "salary_text": ext.get("salary"),
                     "apply_sites": [o.get("title") for o in options if isinstance(o, dict)]},
            ))
        except (KeyError, ValueError, TypeError):
            continue
    return jobs


def queries(keywords: list[str], cities: list[str], per_city: bool) -> list[str]:
    """One query per keyword ("... in India") by default: 3 keywords = 3 calls.
    per_city=True gives keyword x city queries (more calls, more local)."""
    if per_city:
        return [f"{kw} in {city}" for kw in keywords for city in cities]
    return [f"{kw} in India" for kw in keywords]


def fetch(
    db: Database, api_key: str, keywords: list[str], cities: list[str],
    per_city: bool = False, max_calls_per_month: int = 240,
    cache_dir: Optional[Path] = None, progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    if not api_key:
        raise FetchError("SerpApi key missing: add SERPAPI_API_KEY to .env (with Notepad)")
    jobs: list[Job] = []
    for q in queries(keywords, cities, per_city):
        if db.api_calls_this_month(SOURCE) >= max_calls_per_month:
            raise QuotaExceeded(f"Google Jobs monthly budget reached ({max_calls_per_month} calls)")
        data, cached = get_json(build_url(q, api_key), cache_dir=cache_dir)
        if not cached:
            db.add_api_calls(SOURCE)          # only real network calls count
        if isinstance(data, dict) and data.get("error"):
            raise FetchError(f"SerpApi error: {str(data['error'])[:200]}")
        found = parse_results(data)
        jobs.extend(found)
        if progress:
            progress(f"google_jobs '{q}': {len(found)}{' (cached)' if cached else ''}")
    return jobs