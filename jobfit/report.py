"""Quick look at what is in the database:  python -m jobfit.report

Prints
  1. jobs per source, and the last run of each source (the "source health" view)
  2. Indeed vs Glassdoor overlap: are the two portals returning the same postings?
  3. every stored notice: title, advertisement no., closing date, days left
  4. dedup re-run with the current rules, and the 8 largest duplicate groups
     (so a bad grouping rule is visible at once, as on the first Day 2 run)

Read-only except for step 4, which rewrites the job_groups table.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from . import config
from .core.db import Database
from .ml.dedup.rules import group_duplicates
from .sources.notices import notice_fields


def main() -> None:
    db = Database(config.DB_PATH)
    c = db.conn

    print("== 1. Jobs per source")
    for row in c.execute("SELECT source, COUNT(*) n FROM jobs GROUP BY source ORDER BY n DESC"):
        print(f"   {row['source']:<28} {row['n']:>5}")
    print("   last runs:")
    for r in db.last_runs():
        state = "ok" if not r["error"] else f"ERROR {r['error'][:70]}"
        if not r["finished_at"]:
            state = "never finished"
        print(f"   {r['source']:<28} fetched {r['fetched']:>5}  {state}")

    print("\n== 2. Indeed vs Glassdoor")
    def keyset(source: str) -> set[tuple[str, str, str]]:
        return {(r["title"].lower(), r["company"].lower(), r["location"].lower())
                for r in c.execute("SELECT title, company, location FROM jobs WHERE source = ?", (source,))}
    indeed, glass = keyset("jobspy:indeed"), keyset("jobspy:glassdoor")
    same = indeed & glass
    print(f"   indeed {len(indeed)}, glassdoor {len(glass)}, identical title+company+location: {len(same)}")
    for r in c.execute("SELECT url FROM jobs WHERE source = 'jobspy:glassdoor' LIMIT 3"):
        print(f"   sample glassdoor url: {r['url'][:110]}")

    print("\n== 3. Notices (soonest deadline first)")
    rows = []
    for n in db.list_notices():
        f = notice_fields(n["context"])
        rows.append((f["end_date"] or "9999-12-31", n, f))
    for end, n, f in sorted(rows, key=lambda r: r[0]):
        left = (date.fromisoformat(end) - date.today()).days if f["end_date"] else None
        when = f"closes {end} ({left} days left)" if left is not None and left >= 0 else (
            f"CLOSED {end}" if left is not None else "no closing date found")
        print(f"   - {n['title'][:95]}")
        print(f"     {when}   advt: {f['advt_no'] or '-'}")
        print(f"     {n['url'][:110]}")

    print("\n== 4. Dedup with current rules")
    jobs = db.list_jobs(limit=100_000)
    groups = group_duplicates(jobs)
    db.save_groups(groups)
    print(f"   {len(jobs)} jobs, {db.duplicate_count()} duplicate copies")
    members: dict[str, list[dict]] = defaultdict(list)
    by_id = {j["id"]: j for j in jobs}
    for jid, gid in groups.items():
        members[gid].append(by_id[jid])
    biggest = sorted((m for m in members.values() if len(m) > 1), key=len, reverse=True)[:8]
    for m in biggest:
        print(f"   group of {len(m)}:")
        for j in m[:5]:
            print(f"      {j['source']:<20} {j['title'][:45]:<45} | {j['company'][:15]:<15} | {j['location'][:30]}")
    db.close()


if __name__ == "__main__":
    main()