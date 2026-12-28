"""Adzuna: an official, documented job-search API with a free developer tier.

Docs: https://developer.adzuna.com/  (India is country code "in").
Keys: ADZUNA_APP_ID and ADZUNA_APP_KEY, read from .env (never typed on a command line).

Quota: the free tier is roughly 1,000 calls a month. `max_calls_per_month` in
config/sources.json enforces a ceiling below that, counted in the database,
so a loop bug cannot burn the month's quota in one run.
"""
from __future__ import annotations

import urllib.parse
from pathlib import Path
from typing import Any, Optional

from ..core.db import Database
from ..core.normalise import clean_whitespace, guess_job_type, looks_remote
from ..core.schema import Job
from .http import FetchError, get_json

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
SOURCE = "adzuna"


class QuotaExceeded(RuntimeError):
    pass


def build_url(
    app_id: str, app_key: str, what: str, where: str, page: int = 1,
    country: str = "in", results_per_page: int = 50, max_days_old: int = 14,
) -> str:
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "results_per_page": results_per_page,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    return BASE.format(country=country, page=page) + "?" + urllib.parse.urlencode(params)


def parse_results(payload: dict[str, Any], country: str = "in") -> list[Job]:
    """Adzuna JSON -> Job objects. Skips (not crashes on) malformed entries."""
    currency = {"in": "INR", "gb": "GBP", "us": "USD"}.get(country, "")
    jobs: list[Job] = []
    for r in payload.get("results", []) or []:
        try:
            title = clean_whitespace(r.get("title", ""))
            location = (r.get("location") or {}).get("display_name", "")
            sal_min, sal_max = r.get("salary_min"), r.get("salary_max")
            jobs.append(Job(
                source=SOURCE,
                source_id=str(r["id"]),
                title=title,
                company=(r.get("company") or {}).get("display_name", ""),
                url=r.get("redirect_url", ""),
                # Adzuna returns a snippet, not the full description. Good enough
                # for first-pass ranking; the full text can be fetched for the
                # shortlisted few later.
                description=clean_whitespace(r.get("description", "")),
                location=location,
                is_remote=looks_remote(title, location),
                job_type=guess_job_type(title, r.get("contract_time", "")),
                salary_min=float(sal_min) if sal_min is not None else None,
                salary_max=float(sal_max) if sal_max is not None else None,
                salary_currency=currency if (sal_min or sal_max) else "",
                salary_period="year" if (sal_min or sal_max) else "unknown",
                # "1" means Adzuna estimated the salary; the employer did not post it.
                salary_is_estimate=str(r.get("salary_is_predicted", "0")) == "1",
                posted_at=r.get("created"),
                raw=r,
            ))
        except (KeyError, ValueError):
            continue  # one bad record must not lose the whole page
    return jobs


def fetch(
    db: Database, app_id: str, app_key: str, keywords: list[str], cities: list[str],
    pages: int = 1, country: str = "in", max_calls_per_month: int = 800,
    cache_dir: Optional[Path] = None,
) -> list[Job]:
    """Every keyword x city x page, inside the monthly call budget."""
    if not app_id or not app_key:
        raise FetchError("Adzuna keys missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
    jobs: list[Job] = []
    for what in keywords:
        for where in cities:
            for page in range(1, pages + 1):
                if db.api_calls_this_month(SOURCE) >= max_calls_per_month:
                    raise QuotaExceeded(
                        f"Adzuna monthly budget of {max_calls_per_month} calls reached; "
                        "raise it in config/sources.json only if your plan allows."
                    )
                url = build_url(app_id, app_key, what, where, page, country)
                data, cached = get_json(url, cache_dir=cache_dir)
                if not cached:
                    db.add_api_calls(SOURCE)  # only real network calls count
                page_jobs = parse_results(data, country)
                jobs.extend(page_jobs)
                if len(page_jobs) == 0:
                    break  # no more pages for this search
    return jobs