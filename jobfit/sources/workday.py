"""Workday career sites (NVIDIA, Adobe, Salesforce, and many large companies).

Every Workday career site (https://{tenant}.{wdN}.myworkdayjobs.com/{site})
loads its job list from the same public, keyless endpoint its own search box
calls (the "CXS" API):
    POST https://{tenant}.{wdN}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs
         body {"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": "intern"}
    -> {"total": N, "jobPostings": [{"title", "externalPath", "locationsText",
        "postedOn", "bulletFields": [req id, ...]}, ...]}
and one job's details from:
    GET  https://{tenant}.{wdN}.myworkdayjobs.com/wday/cxs/{tenant}/{site}{externalPath}
    -> {"jobPostingInfo": {"title", "jobDescription" (HTML), "location",
        "additionalLocations": [...], "timeType", "startDate", "externalUrl", ...}}
NVIDIA's robots.txt allows its public site path for all crawlers; we only read
what the public careers page shows.

These companies list thousands of jobs worldwide, so this adapter:
  1. searches each company once per search text (default "intern"),
  2. keeps postings whose location mentions India, or says "N Locations"
     (multi-location: may include India),
  3. fetches details only for those (capped per company), and keeps a posting
     only if India appears in its full location list.

Politeness (after NVIDIA answered HTTP 429 on the first real run): a pause of
`delay` seconds before every request, and each company is fetched on its own,
so one company rate-limiting us does not stop the others. The run fails only
if every company failed.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.normalise import clean_whitespace, guess_job_type, html_to_text, looks_remote
from ..core.schema import Job
from .http import FetchError, get_json, post_json

INDIA = re.compile(r"\b(india|bengaluru|bangalore|hyderabad|pune|mumbai|delhi|gurugram|gurgaon|"
                   r"noida|chennai|kolkata|ahmedabad|kochi|thiruvananthapuram|jaipur|indore|bhopal)\b",
                   re.IGNORECASE)
_MULTI = re.compile(r"^\d+\s+locations?$", re.IGNORECASE)


def site_root(board: dict[str, str]) -> str:
    return f"https://{board['tenant']}.{board['wd']}.myworkdayjobs.com"


def list_url(board: dict[str, str]) -> str:
    return f"{site_root(board)}/wday/cxs/{board['tenant']}/{board['site']}/jobs"


def detail_url(board: dict[str, str], external_path: str) -> str:
    return f"{site_root(board)}/wday/cxs/{board['tenant']}/{board['site']}{external_path}"


def public_url(board: dict[str, str], external_path: str) -> str:
    return f"{site_root(board)}/en-US/{board['site']}{external_path}"


def candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Postings worth a detail request: India in the location, or multi-location."""
    out = []
    for p in (payload or {}).get("jobPostings") or []:
        loc = p.get("locationsText") or ""
        if p.get("externalPath") and (INDIA.search(loc) or _MULTI.match(loc.strip())):
            out.append(p)
    return out


def parse_detail(payload: dict[str, Any], board: dict[str, str], posting: dict[str, Any]) -> Optional[Job]:
    """One posting's details -> Job, or None if no location is in India."""
    info = (payload or {}).get("jobPostingInfo") or {}
    places = [info.get("location") or posting.get("locationsText") or ""]
    places += [p for p in info.get("additionalLocations") or [] if isinstance(p, str)]
    india = [p for p in places if p and INDIA.search(p)]
    if not india:
        return None
    title = clean_whitespace(info.get("title") or posting.get("title") or "")
    path = posting["externalPath"]
    location = "; ".join(india)
    return Job(
        source=f"workday:{board['tenant']}",
        source_id=str(info.get("jobReqId") or (posting.get("bulletFields") or [path])[0]),
        title=title,
        company=board.get("company") or board["tenant"],
        url=info.get("externalUrl") or public_url(board, path),
        description=html_to_text(info.get("jobDescription") or ""),
        location=location,
        is_remote=looks_remote(title, location) or "remote" in (info.get("remoteType") or "").lower(),
        job_type=guess_job_type(title, (info.get("timeType") or "").lower().replace(" ", "_")),
        posted_at=info.get("startDate"),
        raw={"postedOn": posting.get("postedOn"), "timeType": info.get("timeType"),
             "all_locations": places},
    )


def _fetch_board(b, search_texts, limit, pages, max_details, cache_dir, delay):
    seen: dict[str, dict[str, Any]] = {}
    for text in search_texts:
        for page in range(pages):
            body = {"appliedFacets": {}, "limit": limit, "offset": page * limit, "searchText": text}
            time.sleep(delay)
            data, _ = post_json(list_url(b), body, cache_dir=cache_dir)
            for p in candidates(data):
                seen.setdefault(p["externalPath"], p)
            if (page + 1) * limit >= int((data or {}).get("total") or 0):
                break
    jobs: list[Job] = []
    for path, posting in list(seen.items())[:max_details]:
        time.sleep(delay)
        detail, _ = get_json(detail_url(b, path), cache_dir=cache_dir)
        job = parse_detail(detail, b, posting)
        if job:
            jobs.append(job)
    return jobs, len(seen)


def fetch(
    boards: list[dict[str, str]], search_texts: tuple[str, ...] = ("intern",),
    limit: int = 20, pages: int = 3, max_details: int = 40, delay: float = 1.5,
    cache_dir: Optional[Path] = None, progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    """boards: [{"tenant": "nvidia", "wd": "wd5", "site": "NVIDIAExternalCareerSite",
                 "company": "NVIDIA"}, ...]"""
    jobs: list[Job] = []
    errors: list[str] = []
    for b in boards:
        try:
            found, n_candidates = _fetch_board(b, search_texts, limit, pages, max_details,
                                               cache_dir, delay)
        except FetchError as exc:
            errors.append(f"{b['tenant']}: {exc}")
            if progress:
                progress(f"workday:{b['tenant']} failed: {str(exc)[:90]}")
            continue
        jobs.extend(found)
        if progress:
            progress(f"workday:{b['tenant']} {n_candidates} candidates, {len(found)} in India")
    if errors and len(errors) == len(boards):
        raise FetchError("every Workday company failed; first: " + errors[0][:200])
    return jobs