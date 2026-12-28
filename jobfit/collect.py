"""Daily collection run:  python -m jobfit.collect

Steps:
  1. every enabled job source: fetch -> normalise -> store (one "run" row each)
  2. every notice page: find links -> store -> download text of new PDF notices
  3. dedup: group the same job seen on several portals

One source failing never stops the others: a blocked portal costs you that
portal, not the whole morning. Ctrl+C is recorded as "interrupted" for the
source it stopped, so the source-health panel never shows a run left hanging.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Callable

from . import config
from .core.db import Database
from .core.profile import load_profile
from .core.schema import Job
from .sources import adzuna, ashby, greenhouse, jobspy_adapter, lever, notices
from .sources.http import FetchError


def say(msg: str) -> None:
    print(msg, flush=True)   # flush so progress appears while a download runs


def _job_plans(db: Database, sources: dict, profile) -> list[tuple[str, Callable[[], list[Job]]]]:
    plans: list[tuple[str, Callable[[], list[Job]]]] = []
    progress = lambda m: say(f"         {m}")

    a = sources.get("adzuna", {})
    if a.get("enabled"):
        plans.append(("adzuna", lambda: adzuna.fetch(
            db, app_id=os.environ.get("ADZUNA_APP_ID", ""),
            app_key=os.environ.get("ADZUNA_APP_KEY", ""),
            keywords=profile.keywords, cities=profile.cities,
            pages=int(a.get("pages", 1)), country=a.get("country", "in"),
            max_calls_per_month=int(a.get("max_calls_per_month", 20)),
            cache_dir=config.CACHE_DIR / "adzuna",
        )))

    for name, module, key in (("greenhouse", greenhouse, "boards"),
                              ("lever", lever, "boards"), ("ashby", ashby, "boards")):
        s = sources.get(name, {})
        if s.get("enabled") and s.get(key):
            plans.append((name, lambda m=module, b=s[key], n=name: m.fetch(
                b, cache_dir=config.CACHE_DIR / n, progress=progress)))

    js = sources.get("jobspy", {})
    if js.get("enabled"):
        for site in js.get("sites", []):
            if site == "linkedin" and not js.get("linkedin_opt_in", False):
                say("[skip] jobspy:linkedin  off (set linkedin_opt_in to true to accept the risk)")
                continue

            def run_site(site=site):
                jobs, errors = [], []
                for kw in profile.keywords:
                    for city in profile.cities:
                        found, err = jobspy_adapter.scrape_site(
                            site, kw, city, results_wanted=int(js.get("results_wanted", 20)),
                            hours_old=int(js.get("hours_old", 168)))
                        progress(f"jobspy:{site} '{kw}' in {city}: {len(found)}"
                                 + (f"  (error: {err[:80]})" if err else ""))
                        jobs.extend(found)
                        if err:
                            errors.append(err)
                if errors and not jobs:
                    raise FetchError(f"every search failed; first error: {errors[0][:200]}")
                return jobs

            plans.append((f"jobspy:{site}", run_site))
    return plans


def run(dry_run: bool = False) -> int:
    config.load_env()
    profile = load_profile(config.CONFIG_DIR / "profile.json")
    sources = config.load_sources()
    db = Database(config.DB_PATH)
    plans = _job_plans(db, sources, profile)
    notice_cfg = sources.get("notices", {})
    if not plans and not notice_cfg.get("enabled"):
        say("No sources enabled. Turn one on in config/sources.json.")
        return 1

    failures = 0
    run_id = None
    try:
        # ---- 1. job sources
        for name, fetch in plans:
            say(f"[run]  {name}")
            run_id = db.start_run(name)
            try:
                jobs = [j for j in fetch() if not profile.is_blocked(j.company)]
                inserted, updated = (0, 0) if dry_run else db.upsert_jobs(jobs)
                db.finish_run(run_id, fetched=len(jobs), inserted=inserted, updated=updated)
                say(f"[ok]   {name:<16} fetched {len(jobs):>4}  new {inserted:>4}  updated {updated:>4}")
            except (FetchError, adzuna.QuotaExceeded) as exc:
                db.finish_run(run_id, error=str(exc))          # already redacted
                say(f"[fail] {name:<16} {exc}")
                failures += 1
            except Exception as exc:
                db.finish_run(run_id, error=f"{type(exc).__name__}: {exc}")
                say(f"[fail] {name:<16} unexpected {type(exc).__name__}: {exc}")
                failures += 1
            run_id = None

        # ---- 2. notices
        if notice_cfg.get("enabled"):
            keywords = tuple(k.lower() for k in notice_cfg.get("keywords", [])) or notices.DEFAULT_KEYWORDS
            for page in notice_cfg.get("pages", []):
                name = f"notices:{page['name']}"
                say(f"[run]  {name}")
                run_id = db.start_run(name)
                try:
                    found = notices.fetch_page(page, config.CACHE_DIR / "notices", keywords)
                    new = [] if dry_run else db.upsert_notices(found)
                    if not dry_run:
                        db.prune_notices(page["url"], {n["id"] for n in found})
                    if notice_cfg.get("download_pdfs", True):
                        for n in new:
                            if n["is_pdf"]:
                                try:
                                    db.set_notice_pdf_text(n["id"], notices.pdf_text(n["url"]))
                                except Exception as exc:   # one bad PDF must not stop the rest
                                    say(f"         could not read PDF: {type(exc).__name__}")
                    db.finish_run(run_id, fetched=len(found), inserted=len(new))
                    say(f"[ok]   {name:<16} links {len(found):>4}  new {len(new):>4}")
                    for n in new[:10]:
                        end = notices.notice_fields(n.get("context", "")).get("end_date")
                        say(f"         NEW: {n['title'][:90]}" + (f"  (closes {end})" if end else ""))
                except FetchError as exc:
                    db.finish_run(run_id, error=str(exc))
                    say(f"[fail] {name:<16} {exc}")
                    failures += 1
                run_id = None

        # ---- 3. dedup over the last 30 days
        if not dry_run:
            from .ml.dedup.rules import group_duplicates
            since = (datetime.now(timezone.utc) - timedelta(days=30)).replace(microsecond=0).isoformat()
            recent = db.list_jobs(seen_since=since, limit=50_000)
            db.save_groups(group_duplicates(recent))
            say(f"[ok]   dedup            {db.duplicate_count()} duplicate copies grouped")
    except KeyboardInterrupt:
        if run_id is not None:
            db.finish_run(run_id, error="interrupted by user (Ctrl+C)")
        say("\nStopped by Ctrl+C. Everything finished before that point was saved.")
        db.close()
        return 130

    say(f"Total jobs stored: {db.count_jobs()}  (database: {config.DB_PATH})")
    db.close()
    total = len(plans) + len(notice_cfg.get("pages", [])) * bool(notice_cfg.get("enabled"))
    return 1 if failures and failures == total else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect jobs and notices from the enabled sources.")
    parser.add_argument("--dry-run", action="store_true", help="fetch but do not store")
    sys.exit(run(dry_run=parser.parse_args().dry_run))


if __name__ == "__main__":
    main()