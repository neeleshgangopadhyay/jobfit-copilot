"""Ashby public Job Posting API: one company's board in one request, no key.

Docs: https://developers.ashbyhq.com/docs/public-job-posting-api
  GET https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true

Ashby's documented job fields include no `id`, so the job's URL is used as its
stable id: it is unique per posting and does not change between fetches.
`includeCompensation=true` adds published pay, which the salary filter uses.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from ..core.normalise import clean_whitespace, html_to_text, looks_remote
from ..core.schema import Job
from .http import get_json

BASE = "https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true"

_EMPLOYMENT = {"FullTime": "full_time", "PartTime": "part_time", "Intern": "internship",
               "Contract": "contract", "Temporary": "contract"}


def _salary(comp: dict[str, Any]) -> tuple[Optional[float], Optional[float], str, str]:
    """First 'Salary' component -> (min, max, currency, period). Equity and
    bonus components are ignored: they are not comparable with a stipend."""
    for c in (comp or {}).get("summaryComponents") or []:
        if c.get("compensationType") != "Salary":
            continue
        interval = (c.get("interval") or "").upper()
        period = ("year" if "YEAR" in interval else "month" if "MONTH" in interval
                  else "hour" if "HOUR" in interval else "unknown")
        lo, hi = c.get("minValue"), c.get("maxValue")
        return (float(lo) if lo is not None else None, float(hi) if hi is not None else None,
                c.get("currencyCode") or "", period)
    return None, None, "", "unknown"


def parse_board(payload: dict[str, Any], board: str, company: str) -> list[Job]:
    jobs: list[Job] = []
    for r in payload.get("jobs", []) or []:
        try:
            if r.get("isListed") is False:
                continue  # unlisted postings are not meant to be public
            title = clean_whitespace(r.get("title", ""))
            location = r.get("location", "") or ""
            url = r.get("jobUrl") or r.get("applyUrl") or ""
            lo, hi, cur, period = _salary(r.get("compensation") or {})
            jobs.append(Job(
                source=f"ashby:{board}",
                source_id=r.get("id") or url,
                title=title,
                company=company or board,
                url=url,
                description=r.get("descriptionPlain") or html_to_text(r.get("descriptionHtml", "")),
                location=location,
                is_remote=bool(r.get("isRemote")) or r.get("workplaceType") == "Remote"
                or looks_remote(title, location),
                job_type=_EMPLOYMENT.get(r.get("employmentType", ""), "unknown"),
                salary_min=lo, salary_max=hi, salary_currency=cur, salary_period=period,
                posted_at=r.get("publishedAt"),
                raw={k: v for k, v in r.items() if k not in ("descriptionHtml", "descriptionPlain")},
            ))
        except (KeyError, ValueError, TypeError):
            continue
    return jobs


def fetch(
    boards: list[dict[str, str]], cache_dir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    """boards: [{"board": "ramp", "company": "Ramp"}, ...]"""
    jobs: list[Job] = []
    for b in boards:
        board = b["board"].strip()
        data, _ = get_json(BASE.format(board=board), cache_dir=cache_dir)
        found = parse_board(data, board, b.get("company", ""))
        if progress:
            progress(f"ashby:{board} {len(found)} jobs")
        jobs.extend(found)
    return jobs