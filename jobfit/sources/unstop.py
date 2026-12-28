"""Unstop (formerly Dare2Compete): student internships and fresher jobs.

Unstop's own search pages load their results from a public JSON endpoint, and
Unstop's robots.txt explicitly allows it for every crawler:
    Allow: /api/public/*        (while /api/* in general is disallowed)

    GET https://unstop.com/api/public/opportunity/search-result
        ?opportunity=internships|jobs&page=1&per_page=20&searchTerm=<keyword>

Response (checked against the live API on 2026-12-28):
    {"data": {"data": [ ...items... ], "total": 622, "current_page": 1,
              "last_page": 208, "per_page": 3}}
Each item has: id, title, seo_url (full link), public_url (path), end_date
(ISO, the application deadline), region ("online" = remote), organisation.name,
locations (list), address_with_country_logo.city, jobDetail {min_salary,
max_salary, paid_unpaid, pay_in ("monthly"...), type ("wfh"...), timing},
workfunction [{name}], required_skills [{skill_name}], details (HTML).

Polite use: a few pages per keyword per day (default 2 x 20), cached 12 h.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlencode

from ..core.normalise import clean_whitespace, html_to_text
from ..core.schema import Job
from .http import get_json

BASE = "https://unstop.com/api/public/opportunity/search-result"
SITE = "https://unstop.com/"
KINDS = {"internships": "internship", "jobs": "full_time"}
_PERIOD = {"monthly": "month", "month": "month", "yearly": "year", "annually": "year",
           "year": "year", "hourly": "hour", "hour": "hour"}


def build_url(kind: str, keyword: str, page: int = 1, per_page: int = 20) -> str:
    return BASE + "?" + urlencode({"opportunity": kind, "page": page,
                                   "per_page": per_page, "searchTerm": keyword})


def _location(r: dict[str, Any]) -> str:
    """Locations come as a list of strings or of {"city": ...} dicts (or empty)."""
    places: list[str] = []
    for src in (r.get("locations"), (r.get("jobDetail") or {}).get("locations")):
        for loc in src or []:
            name = loc.get("city") or loc.get("name") if isinstance(loc, dict) else loc
            if name and str(name) not in places:
                places.append(str(name))
    if not places:
        city = (r.get("address_with_country_logo") or {}).get("city")
        if city:
            places.append(city)
    return ", ".join(places)


def parse_results(payload: dict[str, Any], kind: str) -> list[Job]:
    jobs: list[Job] = []
    items = ((payload or {}).get("data") or {}).get("data") or []
    for r in items:
        try:
            detail = r.get("jobDetail") or {}
            title = clean_whitespace(r.get("title") or "")
            url = r.get("seo_url") or (SITE + r["public_url"].lstrip("/"))
            paid = detail.get("paid_unpaid") != "unpaid"
            lo, hi = detail.get("min_salary"), detail.get("max_salary")
            has_pay = paid and (lo is not None or hi is not None)
            remote = r.get("region") == "online" or detail.get("type") == "wfh"
            skills = [s.get("skill_name") or s.get("skill") for s in r.get("required_skills") or []
                      if isinstance(s, dict)]
            areas = [w.get("name") for w in r.get("workfunction") or [] if isinstance(w, dict)]
            body = html_to_text(r.get("details") or "")
            extra = []
            if areas:
                extra.append("Areas: " + ", ".join(a for a in areas if a))
            if skills:
                extra.append("Skills: " + ", ".join(s for s in skills if s))
            if not paid:
                extra.append("Unpaid")
            jobs.append(Job(
                source="unstop",
                source_id=str(r["id"]),
                title=title,
                company=(r.get("organisation") or {}).get("name", ""),
                url=url,
                description=clean_whitespace("\n".join([body] + extra)),
                location=_location(r) or ("Remote" if remote else ""),
                is_remote=remote,
                job_type=KINDS.get(kind, "unknown"),
                salary_min=float(lo) if has_pay and lo is not None else None,
                salary_max=float(hi) if has_pay and hi is not None else None,
                salary_currency="INR" if has_pay else "",
                salary_period=_PERIOD.get((detail.get("pay_in") or "").lower(), "unknown") if has_pay else "unknown",
                posted_at=r.get("approved_date") or r.get("updated_at"),
                raw={"end_date": r.get("end_date"), "region": r.get("region"),
                     "paid_unpaid": detail.get("paid_unpaid"), "skills": skills, "areas": areas,
                     "timing": detail.get("timing")},
            ))
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
    return jobs


def fetch(
    keywords: list[str], kinds: tuple[str, ...] = ("internships", "jobs"),
    pages: int = 2, per_page: int = 20, cache_dir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    jobs: list[Job] = []
    for kind in kinds:
        for kw in keywords:
            found = 0
            for page in range(1, pages + 1):
                data, _ = get_json(build_url(kind, kw, page, per_page), cache_dir=cache_dir)
                batch = parse_results(data, kind)
                jobs.extend(batch)
                found += len(batch)
                last = ((data or {}).get("data") or {}).get("last_page") or 1
                if page >= last or not batch:
                    break
            if progress:
                progress(f"unstop {kind} '{kw}': {found}")
    return jobs