"""Daily collection run:  python -m jobfit.collect

For each enabled source: fetch -> normalise -> store, and record the run so the
source health panel can show what worked. One source failing never stops the
others: a blocked portal should cost you that portal, not the whole morning.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import config
from .core.db import Database
from .core.profile import load_profile
from .sources import adzuna, greenhouse
from .sources.http import FetchError


def run(dry_run: bool = False) -> int:
    config.load_env()
    profile = load_profile(config.CONFIG_DIR / "profile.json")
    sources = config.load_sources()
    db = Database(config.DB_PATH)
    failures = 0

    plans = []
    a = sources.get("adzuna", {})
    if a.get("enabled"):
        plans.append(("adzuna", lambda: adzuna.fetch(
            db,
            app_id=os.environ.get("ADZUNA_APP_ID", ""),
            app_key=os.environ.get("ADZUNA_APP_KEY", ""),
            keywords=profile.keywords,
            cities=profile.cities,
            pages=int(a.get("pages", 1)),
            country=a.get("country", "in"),
            max_calls_per_month=int(a.get("max_calls_per_month", 800)),
            cache_dir=config.CACHE_DIR / "adzuna",
        )))
    g = sources.get("greenhouse", {})
    if g.get("enabled") and g.get("boards"):
        plans.append(("greenhouse", lambda: greenhouse.fetch(
            g["boards"], cache_dir=config.CACHE_DIR / "greenhouse"
        )))

    if not plans:
        print("No sources enabled. Turn one on in config/sources.json.")
        return 1

    for name, fetch in plans:
        run_id = db.start_run(name)
        try:
            jobs = fetch()
            if dry_run:
                inserted = updated = 0
            else:
                jobs = [j for j in jobs if not profile.is_blocked(j.company)]
                inserted, updated = db.upsert_jobs(jobs)
            db.finish_run(run_id, fetched=len(jobs), inserted=inserted, updated=updated)
            print(f"[ok]   {name:<11} fetched {len(jobs):>4}  new {inserted:>4}  updated {updated:>4}")
        except (FetchError, adzuna.QuotaExceeded) as exc:
            # These messages are already redacted: safe to print and store.
            db.finish_run(run_id, error=str(exc))
            print(f"[fail] {name:<11} {exc}")
            failures += 1
        except Exception as exc:  # an unexpected bug: record its type, not a raw traceback with URLs
            db.finish_run(run_id, error=f"{type(exc).__name__}: {exc}")
            print(f"[fail] {name:<11} unexpected {type(exc).__name__}: {exc}")
            failures += 1

    print(f"Total jobs stored: {db.count_jobs()}  (database: {config.DB_PATH})")
    db.close()
    return 1 if failures == len(plans) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect jobs from the enabled sources.")
    parser.add_argument("--dry-run", action="store_true", help="fetch but do not store")
    sys.exit(run(dry_run=parser.parse_args().dry_run))


if __name__ == "__main__":
    main()