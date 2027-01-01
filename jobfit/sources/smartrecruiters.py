"""SmartRecruiters public Posting API: big employers' own careers sites
(Visa, Bosch and thousands more), no key needed.

Docs: https://developers.smartrecruiters.com/docs/posting-api
  GET https://api.smartrecruiters.com/v1/companies/{company}/postings?q=intern&limit=100&offset=0
      -> {"offset", "limit", "totalFound", "content": [Posting, ...]}
      Posting: id, name, company{identifier, name}, releasedDate,
               location{city, region, country, remote}, typeOfEmployment{label},
               experienceLevel{label}, department{label}
  GET https://api.smartrecruiters.com/v1/companies/{company}/postings/{id}
      -> PostingDetails: + postingUrl, applyUrl, jobAd.sections{companyDescription,
         jobDescription, qualifications, additionalInformation: {title, text (HTML)}}

The company id is the slug in careers.smartrecruiters.com/{company}. Like the
Workday adapter: search, keep India postings, fetch details only for those
(capped), with a pause before each request.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

from ..core.normalise import clean_whitespace, guess_job_type, html_to_text, looks_remote
from ..core.schema import Job
from .http import FetchError, get_json
from .workday import INDIA

API = "https://api.smartrecruiters.com/v1/companies/{company}/postings"
PUBLIC = "https://jobs.smartrecruiters.com/{company}/{id}"


def _location(loc: dict) -> str:
    parts = [loc.get("city"), loc.get("region"), (loc.get("country") or "").upper()]
    text = ", ".join(p for p in parts if p)
    return ("Remote - " + text) if loc.get("remote") else text


def in_india(posting: dict) -> bool:
    loc = posting.get("location") or {}
    return (loc.get("country") or "").lower() == "in" or bool(INDIA.search(_location(loc)))


def to_job(posting: dict, details: dict, company_id: str, company: str) -> Job:
    sections = ((details.get("jobAd") or {}).get("sections") or {})
    parts = []
    for key in ("jobDescription", "qualifications", "additionalInformation", "companyDescription"):
        s = sections.get(key) or {}
        if s.get("text"):
            parts.append(f"{s.get('title') or ''}\n{html_to_text(s['text'])}".strip())
    title = clean_whitespace(posting.get("name", ""))
    location = _location(posting.get("location") or {})
    emp = ((posting.get("typeOfEmployment") or {}).get("label") or "").lower()
    portal_type = "internship" if "intern" in emp else "full_time" if "full" in emp else ""
    return Job(
        source=f"smartrecruiters:{company_id}",
        source_id=str(posting["id"]),
        title=title,
        company=company or (posting.get("company") or {}).get("name", "") or company_id,
        url=details.get("postingUrl") or PUBLIC.format(company=company_id, id=posting["id"]),
        description="\n\n".join(parts),
        location=location,
        is_remote=bool((posting.get("location") or {}).get("remote")) or looks_remote(title, location),
        job_type=guess_job_type(title, portal_type),
        posted_at=posting.get("releasedDate"),
        raw={"experienceLevel": (posting.get("experienceLevel") or {}).get("label"),
             "department": (posting.get("department") or {}).get("label"),
             "typeOfEmployment": (posting.get("typeOfEmployment") or {}).get("label"),
             "workplaceType": "remote" if (posting.get("location") or {}).get("remote") else ""},
    )


def fetch_company(company_id: str, company: str, search_texts=("intern",), pages: int = 3,
                  max_details: int = 40, delay: float = 1.0, cache_dir: Optional[Path] = None,
                  get: Callable = get_json) -> tuple[list[Job], int]:
    """Returns (India jobs, postings seen). `get` is replaceable in tests."""
    base = API.format(company=quote(company_id))
    seen: dict[str, dict] = {}
    for text in search_texts:
        for page in range(pages):
            if delay:
                time.sleep(delay)
            data, _ = get(f"{base}?q={quote(text)}&limit=100&offset={page * 100}", cache_dir=cache_dir)
            content = data.get("content") or []
            for p in content:
                seen.setdefault(str(p.get("id")), p)
            if len(content) < 100:
                break
    india = [p for p in seen.values() if in_india(p)][:max_details]
    jobs = []
    for p in india:
        if delay:
            time.sleep(delay)
        try:
            details, _ = get(f"{base}/{quote(str(p['id']))}", cache_dir=cache_dir)
        except FetchError:
            details = {}                                   # keep the job, without a description
        try:
            jobs.append(to_job(p, details, company_id, company))
        except (KeyError, ValueError):
            continue
    return jobs, len(seen)


def fetch(boards: list[dict[str, str]], search_texts=("intern",), pages: int = 3, max_details: int = 40,
          delay: float = 1.0, cache_dir: Optional[Path] = None,
          progress: Optional[Callable[[str], None]] = None) -> list[Job]:
    """boards: [{"company_id": "Visa", "company": "Visa"}, ...]. One company
    failing does not stop the others; the run fails only if all failed."""
    jobs, errors = [], []
    for b in boards:
        cid = b["company_id"].strip()
        try:
            found, n = fetch_company(cid, b.get("company", ""), tuple(search_texts), pages, max_details,
                                     delay, cache_dir)
            jobs.extend(found)
            if progress:
                progress(f"smartrecruiters:{cid} {n} postings, {len(found)} in India")
        except FetchError as exc:
            errors.append(f"{cid}: {exc}")
            if progress:
                progress(f"smartrecruiters:{cid} failed: {exc}")
    if errors and len(errors) == len(boards):
        raise FetchError("every company failed; " + "; ".join(errors)[:300])
    return jobs