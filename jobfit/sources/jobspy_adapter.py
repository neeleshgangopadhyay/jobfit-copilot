"""Job portals (Indeed, Naukri, Glassdoor, Google Jobs, LinkedIn) via the
open-source `python-jobspy` library.

These portals have no public API, so JobSpy reads their public listing pages.
Rules this adapter enforces (see the project plan, "Tier B"):
  - opt-in per portal in config/sources.json; LinkedIn is OFF unless switched on
    (LinkedIn's User Agreement prohibits scraping, and it detects bots);
  - never logs in, never uses proxies to get round a block;
  - one run a day, a small number of results per search;
  - the data stays on this machine.

JobSpy is imported only inside `scrape_site`, so every other source keeps
working on a machine where it is not installed.

Field mapping was read from python-jobspy 1.5.0's own JobPost model: each row is
flat, `location` is already a string ("Delhi, India"), `job_type` is a
comma-joined string ("fulltime, internship"), and pay is
`interval` / `min_amount` / `max_amount` / `currency`.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Optional

from ..core.normalise import clean_whitespace, guess_job_type, looks_remote
from ..core.schema import Job

SUPPORTED_SITES = ("indeed", "naukri", "glassdoor", "google", "linkedin")

# Convert every pay interval onto one of our three periods.
_PERIOD = {"yearly": ("year", 1.0), "monthly": ("month", 1.0), "hourly": ("hour", 1.0),
           "weekly": ("month", 52 / 12), "daily": ("month", 260 / 12)}


def _clean(value: Any) -> Any:
    """pandas uses NaN for missing values; turn NaN (and NaT) into None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if str(value) in ("NaT", "nan", "None"):
        return None
    return value


def _job_type(value: Optional[str], title: str) -> str:
    v = (value or "").lower()
    if "internship" in v:
        return "internship"
    first = v.split(",")[0].strip() if v else ""
    portal = {"fulltime": "full_time", "parttime": "part_time", "contract": "contract",
              "temporary": "contract"}.get(first, "")
    return guess_job_type(title, portal)


def rows_to_jobs(rows: list[dict[str, Any]], site: str) -> list[Job]:
    """JobSpy rows (dicts) -> Job objects. Bad rows are skipped, not fatal."""
    jobs: list[Job] = []
    for raw in rows:
        r = {k: _clean(v) for k, v in raw.items()}
        try:
            title = clean_whitespace(r.get("title") or "")
            location = r.get("location") or ""
            url = r.get("job_url_direct") or r.get("job_url") or ""
            period, factor = _PERIOD.get((r.get("interval") or "").lower(), ("unknown", 1.0))
            lo, hi = r.get("min_amount"), r.get("max_amount")
            has_pay = lo is not None or hi is not None
            posted = r.get("date_posted")
            jobs.append(Job(
                source=f"jobspy:{site}",
                source_id=str(r.get("id") or r.get("job_url") or url),
                title=title,
                company=r.get("company") or "",
                url=url,
                description=clean_whitespace(r.get("description") or ""),
                location=location,
                is_remote=bool(r.get("is_remote")) or looks_remote(title, location),
                job_type=_job_type(r.get("job_type"), title),
                salary_min=round(float(lo) * factor, 2) if lo is not None else None,
                salary_max=round(float(hi) * factor, 2) if hi is not None else None,
                salary_currency=(r.get("currency") or "") if has_pay else "",
                salary_period=period if has_pay else "unknown",
                posted_at=str(posted) if posted else None,
                raw={k: (str(v) if v is not None and not isinstance(v, (int, float, bool, str)) else v)
                     for k, v in r.items() if k != "description"},
            ))
        except (ValueError, TypeError):
            continue
    return jobs


def scrape_site(
    site: str, search_term: str, location: str, results_wanted: int = 20,
    hours_old: int = 168, scrape: Optional[Callable[..., Any]] = None,
    fetch_description: bool = False,
) -> tuple[list[Job], Optional[str]]:
    """One portal, one search. Returns (jobs, error message or None).

    `scrape` can be replaced in tests; by default it is jobspy.scrape_jobs.
    JobSpy reports per-site failures in DataFrame.attrs["errors"] rather than
    raising, so that is read and returned as this site's error.
    """
    if site not in SUPPORTED_SITES:
        return [], f"unsupported site {site!r}"
    if scrape is None:
        try:
            from jobspy import scrape_jobs as scrape  # optional dependency
        except ImportError:
            return [], "python-jobspy is not installed (pip install python-jobspy)"
    kwargs: dict[str, Any] = dict(
        site_name=[site], search_term=search_term, location=location,
        results_wanted=results_wanted, hours_old=hours_old,
        country_indeed="india", verbose=0,
    )
    if fetch_description:
        # Naukri's search results carry no description, skills or posting
        # date: on the first real runs all 91 Naukri jobs had an empty
        # description, so the fit model saw only their titles. JobSpy can open
        # each job's own page (one more request per job). The option is
        # called fetch_description since JobSpy 1.2; older versions had
        # linkedin_fetch_description, which did it for LinkedIn only.
        try:
            params = inspect.signature(scrape).parameters
        except (TypeError, ValueError):
            params = {}
        if "fetch_description" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()):
            kwargs["fetch_description"] = True
    if site == "google":
        # Google Jobs ignores search_term; it needs its own phrasing.
        kwargs["google_search_term"] = f"{search_term} jobs in {location}"
    try:
        df = scrape(**kwargs)
    except Exception as exc:  # a portal changing its page must not stop the run
        return [], f"{type(exc).__name__}: {exc}"
    errors = (getattr(df, "attrs", {}) or {}).get("errors") or {}
    rows = df.to_dict("records") if hasattr(df, "to_dict") else list(df)
    jobs = rows_to_jobs(rows, site)
    error = str(errors.get(site)) if errors.get(site) else None
    return jobs, error