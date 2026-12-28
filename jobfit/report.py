"""Quick look at what is in the database:  python -m jobfit.report

Prints
  1. jobs per source, and the last run of each source (the "source health" view)
  2. Indeed vs Glassdoor overlap: are the two portals returning the same postings?
  3. notices: count per page, then open ones by deadline, then the newest
     undated ones (capped, so a page with 200 links does not flood the screen)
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

    print("\n== 3. Notices")
    all_n = db.list_notices(limit=5000)
    per_page: dict[str, int] = defaultdict(int)
    for n in all_n:
        per_page[n["page_name"]] += 1
    for name, count in sorted(per_page.items(), key=lambda kv: -kv[1]):
        print(f"   {name:<30} {count:>4}")
    today = date.today()
    dated, undated = [], []
    for n in all_n:
        f = notice_fields(n["context"])
        (dated if f["end_date"] else undated).append((n, f))
    open_ = sorted([x for x in dated if date.fromisoformat(x[1]["end_date"]) >= today],
                   key=lambda x: x[1]["end_date"])
    print(f"\n   OPEN (closing date ahead): {len(open_)}")
    for n, f in open_:
        left = (date.fromisoformat(f["end_date"]) - today).days
        print(f"   - [{n['page_name'][:14]}] {n['title'][:85]}")
        print(f"     closes {f['end_date']} ({left} days left)   advt: {f['advt_no'] or '-'}")
    print(f"\n   NO DATE FOUND: {len(undated)} (newest 15 shown; open the PDF to check)")
    for n, f in sorted(undated, key=lambda x: x[0]["first_seen"], reverse=True)[:15]:
        print(f"   - [{n['page_name'][:14]}] {n['title'][:85]}")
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