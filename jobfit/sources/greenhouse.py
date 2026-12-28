"""Greenhouse public Job Board API: one company's open roles, no key needed.

Docs: https://developers.greenhouse.io/job-board.html
  GET https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true
Reading is public. Only *submitting an application* needs the employer's own
key, and this project never submits anything: the user applies on the page.

Board tokens are the slug in a company's careers URL, e.g.
boards.greenhouse.io/stripe -> "stripe". Choose them in config/sources.json.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from ..core.normalise import clean_whitespace, guess_job_type, html_to_text, looks_remote
from ..core.schema import Job
from .http import get_json

BASE = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"


def parse_board(payload: dict[str, Any], token: str, company: str) -> list[Job]:
    jobs: list[Job] = []
    for r in payload.get("jobs", []) or []:
        try:
            title = clean_whitespace(r.get("title", ""))
            location = (r.get("location") or {}).get("name", "")
            jobs.append(Job(
                source=f"greenhouse:{token}",
                source_id=str(r["id"]),
                title=title,
                company=company or r.get("company_name", "") or token,
                url=r.get("absolute_url", ""),
                description=html_to_text(r.get("content", "")),
                location=location,
                is_remote=looks_remote(title, location),
                job_type=guess_job_type(title),
                # Prefer when the job was first published; fall back to last update.
                posted_at=r.get("first_published") or r.get("updated_at"),
                raw={k: v for k, v in r.items() if k != "content"},  # content already kept as text
            ))
        except (KeyError, ValueError):
            continue
    return jobs


def fetch(
    boards: list[dict[str, str]], cache_dir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    """boards: [{"token": "stripe", "company": "Stripe"}, ...]

    `progress` prints one line per company. A large board (every role a company
    has, with full descriptions) can take a while to download the first time;
    a line per board shows the run is working, not stuck.
    """
    jobs: list[Job] = []
    for b in boards:
        token = b["token"].strip()
        if progress:
            progress(f"greenhouse:{token} downloading...")
        data, cached = get_json(BASE.format(token=token), cache_dir=cache_dir)
        found = parse_board(data, token, b.get("company", ""))
        if progress:
            progress(f"greenhouse:{token} {len(found)} jobs{' (cached)' if cached else ''}")
        jobs.extend(found)
    return jobs