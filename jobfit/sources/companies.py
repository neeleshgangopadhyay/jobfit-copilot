"""Company radar: add a company by pasting its careers link.

Most big employers' careers sites run on a few hiring systems, and each
system serves all its companies the same way. The link tells which one:

  boards.greenhouse.io/rubrik             -> Greenhouse, token "rubrik"
  jobs.lever.co/cred                      -> Lever, site "cred"
  jobs.ashbyhq.com/sarvam                 -> Ashby, board "sarvam"
  nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite
                                          -> Workday, tenant/wd/site
  careers.smartrecruiters.com/Visa        -> SmartRecruiters, company "Visa"

Systems with no public listing (Eightfold: Microsoft, Qualcomm) are named,
not scraped: for those, Google Jobs (SerpApi) is the honest route.
check() fetches the company once so you see the result before saving;
add()/remove() edit config/sources.json, keeping sources.json.bak.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from . import ashby, greenhouse, lever, news, smartrecruiters, workday
from .http import FetchError
from .workday import INDIA

KINDS = {"greenhouse": "token", "lever": "site", "ashby": "board", "workday": "site",
         "smartrecruiters": "company_id"}
NO_PUBLIC_LISTING = {
    "eightfold.ai": "Eightfold", "careers.microsoft.com": "Eightfold (Microsoft)",
    "careers.qualcomm.com": "Eightfold (Qualcomm)", "amazon.jobs": "Amazon's own site",
    "google.com": "Google's own site", "metacareers.com": "Meta's own site",
}


def detect(url: str) -> dict:
    """{"kind", "entry"} for a supported system, else {"kind": None, "why"}."""
    url = url.strip()
    if not re.match(r"https?://", url):
        url = "https://" + url
    u = urlparse(url)
    host = u.netloc.lower().removeprefix("www.")
    path = [p for p in u.path.split("/") if p]
    first = path[0] if path else ""
    if host in ("boards.greenhouse.io", "job-boards.greenhouse.io", "boards.eu.greenhouse.io",
                "job-boards.eu.greenhouse.io") and first and first != "embed":
        return {"kind": "greenhouse", "entry": {"token": first.lower()}}
    if host == "boards-api.greenhouse.io" and len(path) >= 3 and path[:2] == ["v1", "boards"]:
        return {"kind": "greenhouse", "entry": {"token": path[2].lower()}}
    if host in ("jobs.lever.co", "jobs.eu.lever.co") and first:
        return {"kind": "lever", "entry": {"site": first.lower()}}
    if host == "jobs.ashbyhq.com" and first:
        return {"kind": "ashby", "entry": {"board": first}}
    m = re.fullmatch(r"([a-z0-9-]+)\.(wd\d+)\.myworkdayjobs\.com", host)
    if m:
        site = next((p for p in path if not re.fullmatch(r"[a-z]{2}-[A-Z]{2}", p)), "")
        if site:
            return {"kind": "workday", "entry": {"tenant": m.group(1), "wd": m.group(2), "site": site}}
    if host in ("careers.smartrecruiters.com", "jobs.smartrecruiters.com") and first:
        return {"kind": "smartrecruiters", "entry": {"company_id": first}}
    for h, name in NO_PUBLIC_LISTING.items():
        if host == h or host.endswith("." + h):
            return {"kind": None, "why": f"{name} has no public job listing we can read. "
                    "Use Google Jobs (SerpApi) for this company, or its own email alerts."}
    return {"kind": None, "why": "This link does not show a known hiring system. Open one job on the "
            "careers page and paste that job's link: its address often names the system "
            "(greenhouse, lever, ashbyhq, myworkdayjobs, smartrecruiters)."}


def _key(kind: str, entry: dict) -> tuple:
    return (kind, entry.get("tenant", ""), entry[KINDS[kind]].lower())


def check(kind: str, entry: dict, cache_dir: Optional[Path] = None) -> dict:
    """Fetch the company once: how many jobs, how many in India, a few titles."""
    try:
        if kind == "greenhouse":
            jobs = greenhouse.fetch([entry], cache_dir=cache_dir)
        elif kind == "lever":
            jobs = lever.fetch([entry], cache_dir=cache_dir)
        elif kind == "ashby":
            jobs = ashby.fetch([entry], cache_dir=cache_dir)
        elif kind == "workday":
            jobs = workday.fetch([entry], max_details=15, cache_dir=cache_dir)
        elif kind == "smartrecruiters":
            jobs, _ = smartrecruiters.fetch_company(entry["company_id"], entry.get("company", ""),
                                                    max_details=10, cache_dir=cache_dir)
        else:
            return {"ok": False, "error": f"unknown system {kind!r}"}
    except FetchError as exc:
        return {"ok": False, "error": str(exc)}
    india = [j for j in jobs if INDIA.search(j.location or "")]
    return {"ok": True, "jobs": len(jobs), "india": len(india),
            "examples": [f"{j.title} | {j.location}" for j in (india or jobs)[:5]]}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: dict) -> None:
    if path.exists():
        shutil.copyfile(path, path.with_name(path.name + ".bak"))
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def watched(path: Path) -> list[dict]:
    """Every company board in sources.json: kind, company, entry, on/off."""
    data = _load(path)
    out = []
    for kind in KINDS:
        sec = data.get(kind) or {}
        for e in sec.get("boards") or []:
            out.append({"kind": kind, "company": e.get("company") or e.get(KINDS[kind]),
                        "entry": e, "enabled": bool(sec.get("enabled"))})
    return out


def add(path: Path, kind: str, entry: dict) -> str:
    """Add a board (switching that system on). Returns what happened."""
    data = _load(path)
    sec = data.setdefault(kind, {})
    boards = sec.setdefault("boards", [])
    if any(_key(kind, b) == _key(kind, entry) for b in boards):
        return f"{entry.get('company') or entry[KINDS[kind]]} is already on your list."
    boards.append(entry)
    sec["enabled"] = True
    if kind == "smartrecruiters":
        sec.setdefault("search_texts", ["intern"])
    _save(path, data)
    return f"Added {entry.get('company') or entry[KINDS[kind]]} ({kind}). It is fetched at the next collect."


def remove(path: Path, kind: str, entry: dict) -> None:
    data = _load(path)
    sec = data.get(kind) or {}
    sec["boards"] = [b for b in sec.get("boards") or [] if _key(kind, b) != _key(kind, entry)]
    _save(path, data)


# ------------------------------------------------- news and Google Jobs
# News sites JobFit can read. Both are WordPress sites whose robots.txt allows
# their category pages and posts (Freshershunt disallows only /feed/, Jobcode
# only /wp-admin/). Each post's own "Apply" link to the company is used.
# Paging: the first collect backfills up to max_pages pages per category,
# newest first, stopping earlier at posts older than max_age_days, and fetches
# at most backfill_posts posts per run (it continues at the next collect).
# After that only new posts are read (at most max_posts a day).
_PAGING = dict(news.PAGING)
NEWS_SITES = {
    "Freshershunt": {"name": "Freshershunt", "list_url": "https://freshershunt.in/off-campus-drive-jobs/",
                     **_PAGING},
    "Jobcode": {"name": "Jobcode", "list_urls": ["https://jobcode.in/category/internships/",
                                                 "https://jobcode.in/category/jobs/"],
                **_PAGING},
}


def news_paging(path: Path) -> dict:
    """The paging settings of the news sites switched on (they share them)."""
    sites = (_load(path).get("news") or {}).get("sites") or []
    return {k: sites[0].get(k, v) for k, v in _PAGING.items()} if sites else dict(_PAGING)


def set_news_paging(path: Path, **values) -> None:
    """Change max_pages / max_age_days ... for every news site switched on."""
    bad = set(values) - set(_PAGING)
    if bad:
        raise ValueError(f"unknown paging setting(s): {', '.join(sorted(bad))}")
    data = _load(path)
    for s in (data.get("news") or {}).get("sites") or []:
        s.update({k: int(v) for k, v in values.items()})
    _save(path, data)


NEWS_DEFAULT = {"enabled": True, "delay_seconds": 2.0,
                "sites": [NEWS_SITES["Freshershunt"]]}


def news_sites(path: Path) -> dict[str, bool]:
    """Each known news site and whether it is switched on."""
    sec = _load(path).get("news") or {}
    on = {s.get("name") for s in sec.get("sites") or []} if sec.get("enabled") else set()
    return {name: name in on for name in NEWS_SITES}


def set_news_site(path: Path, name: str, on: bool) -> None:
    """Switch one news site on or off; news is on while any site is."""
    if name not in NEWS_SITES:
        raise ValueError(f"unknown news site {name!r}; known: {', '.join(NEWS_SITES)}")
    data = _load(path)
    sec = data.get("news") or {"delay_seconds": 2.0, "sites": []}
    if not sec.get("enabled"):
        sec["sites"] = []                       # switching on from off: only what is asked for
    sites = [s for s in sec.get("sites") or [] if s.get("name") != name]
    if on:
        sites.append(json.loads(json.dumps(NEWS_SITES[name])))
    sec["sites"] = sites
    sec["enabled"] = bool(sites)
    data["news"] = sec
    _save(path, data)


def news_enabled(path: Path) -> bool:
    return bool((_load(path).get("news") or {}).get("enabled"))


def set_news(path: Path, on: bool) -> None:
    data = _load(path)
    sec = data.get("news") or json.loads(json.dumps(NEWS_DEFAULT))
    sec["enabled"] = on
    data["news"] = sec
    _save(path, data)


def google_jobs_status(path: Path, env_path: Path) -> str:
    """Whether Google Jobs can run. Reads only whether the key is SET in
    .env, never its value (keys never leave .env)."""
    on = bool((_load(path).get("google_jobs") or {}).get("enabled"))
    has_key = env_path.exists() and any(
        line.strip().startswith("SERPAPI_API_KEY=") and line.split("=", 1)[1].strip()
        for line in env_path.read_text(encoding="utf-8").splitlines())
    if on and has_key:
        return "on"
    return "needs key" if not has_key else "off"


def set_google_jobs(path: Path, on: bool) -> None:
    data = _load(path)
    sec = data.setdefault("google_jobs", {})
    sec["enabled"] = on
    _save(path, data)