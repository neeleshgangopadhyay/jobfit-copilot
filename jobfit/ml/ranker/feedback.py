"""Mark jobs from the last ranking; the ranker learns from these marks.

    python -m jobfit.ml.ranker.feedback save 2 5      # interesting, keep
    python -m jobfit.ml.ranker.feedback skip 1 3 4    # not for me (hidden next time)
    python -m jobfit.ml.ranker.feedback applied 2     # you applied (hidden, counts most)
    python -m jobfit.ml.ranker.feedback clear 3       # take a mark back
    python -m jobfit.ml.ranker.feedback list
    python -m jobfit.ml.ranker.feedback evaluate      # NDCG@10: priorities vs learned

The numbers are positions in the LAST `rank` output. Each mark stores the
job's features as they were, so the evaluation later sees what you saw.
"""
from __future__ import annotations

import argparse

from ... import config
from ...core.db import Database
from . import store
from .model import evaluate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Mark ranked jobs: save, skip, applied, clear.")
    ap.add_argument("action", choices=("save", "skip", "applied", "clear", "list", "evaluate"))
    ap.add_argument("positions", nargs="*", type=int, help="numbers from the last ranking")
    args = ap.parse_args(argv)
    db = Database(config.DB_PATH)
    if args.action in ("save", "skip", "applied", "clear"):
        if not args.positions:
            raise SystemExit("give the job numbers from the last ranking, e.g. save 2 5")
        items = store.ranking_at(db, args.positions)
        if args.action == "clear":
            store.unmark(db, [it["job_id"] for it in items])
        else:
            store.mark(db, items, args.action)
        titles = {r[0]: r[1] for r in db.conn.execute(
            f"SELECT id, title FROM jobs WHERE id IN ({','.join('?' * len(items))})",
            [it["job_id"] for it in items])}
        for it in items:
            print(f"  {args.action:<7} #{it['position']}: {titles.get(it['job_id'], it['job_id'])[:70]}")
    marks = store.marks(db)
    counts = {a: sum(m["action"] == a for m in marks) for a in ("save", "skip", "applied")}
    print(f"Your marks: {counts['save']} saved, {counts['skip']} skipped, {counts['applied']} applied")
    if args.action == "list":
        titles = {r[0]: (r[1], r[2]) for r in db.conn.execute("SELECT id, title, company FROM jobs")}
        for m in marks:
            t, c = titles.get(m["job_id"], (m["job_id"], ""))
            print(f"  {m['day']}  {m['action']:<7} {t[:60]}  |  {c[:24]}")
    if args.action == "evaluate":
        res = evaluate(marks)
        if not res["days"]:
            print("Not enough to evaluate yet: needs marks on at least 2 different days, "
                  "with a save or applied among them.")
        else:
            print(f"NDCG@10 over {res['days']} held-out day(s): priorities {res['ndcg_prior']:.3f}, "
                  f"priorities + learned {res['ndcg_blend']:.3f}")
    db.close()


if __name__ == "__main__":
    main()