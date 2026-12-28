"""Lever public Postings API: one company's open roles, no key needed.

Docs: https://github.com/lever/postings-api
  GET https://api.lever.co/v0/postings/{site}?mode=json
  EU-hosted companies answer on https://api.eu.lever.co/v0/postings/{site}
Reading is public; only *submitting* an application needs a key, which this
project never does.

The site slug is the first path segment of a careers URL:
jobs.lever.co/palantir -> "palantir".
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.normalise import clean_whitespace, guess_job_type, html_to_text, looks_remote
from ..core.schema import Job
from .http import FetchError, get_json

HOSTS = ("https://api.lever.co", "https://api.eu.lever.co")


def _period(interval: str) -> str:
    """Lever's docs do not list salaryRange.interval values, so match loosely."""
    i = (interval or "").lower()
    if "year" in i or "annual" in i:
        return "year"
    if "month" in i:
        return "month"
    if "hour" in i:
        return "hour"
    return "unknown"


def _posted(created_ms: Any) -> Optional[str]:
    """createdAt, when present, is a millisecond timestamp. It is not in the
    README's field table, so it is treated as optional."""
    try:
        return datetime.fromtimestamp(int(created_ms) / 1000, tz=timezone.utc).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def parse_postings(payload: list[dict[str, Any]], site: str, company: str) -> list[Job]:
    jobs: list[Job] = []
    for r in payload or []:
        try:
            cats = r.get("categories") or {}
            title = clean_whitespace(r.get("text", ""))
            location = cats.get("location") or ", ".join(cats.get("allLocations") or [])
            # Description = opening + body + bullet lists + closing, as plain text.
            parts = [r.get("descriptionPlain") or html_to_text(r.get("description", ""))]
            for lst in r.get("lists") or []:
                parts.append(f"{lst.get('text', '')}\n{html_to_text(lst.get('content', ''))}")
            parts.append(r.get("additionalPlain") or "")
            sal = r.get("salaryRange") or {}
            workplace = (r.get("workplaceType") or "").lower()
            jobs.append(Job(
                source=f"lever:{site}",
                source_id=str(r["id"]),
                title=title,
                company=company or site,
                url=r.get("hostedUrl") or r.get("applyUrl", ""),
                description=clean_whitespace("\n\n".join(p for p in parts if p)),
                location=location or "",
                is_remote=workplace == "remote" or looks_remote(title, location or ""),
                job_type=guess_job_type(title, cats.get("commitment", "")),
                salary_min=float(sal["min"]) if sal.get("min") is not None else None,
                salary_max=float(sal["max"]) if sal.get("max") is not None else None,
                salary_currency=sal.get("currency", "") if sal else "",
                salary_period=_period(sal.get("interval", "")) if sal else "unknown",
                posted_at=_posted(r.get("createdAt")),
                raw={k: v for k, v in r.items() if k not in ("description", "lists", "additional")},
            ))
        except (KeyError, ValueError, TypeError):
            continue
    return jobs


def fetch(
    boards: list[dict[str, str]], cache_dir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> list[Job]:
    """boards: [{"site": "palantir", "company": "Palantir"}, ...].
    Tries the global host, then the EU host if the global one says 404."""
    jobs: list[Job] = []
    for b in boards:
        site = b["site"].strip()
        payload = None
        for host in HOSTS:
            try:
                payload, _ = get_json(f"{host}/v0/postings/{site}?mode=json", cache_dir=cache_dir)
                break
            except FetchError as exc:
                if exc.status != 404:
                    raise
        if payload is None:
            raise FetchError(f"Lever site '{site}' not found on the global or EU host", status=404)
        found = parse_postings(payload, site, b.get("company", ""))
        if progress:
            progress(f"lever:{site} {len(found)} jobs")
        jobs.extend(found)
    return jobs