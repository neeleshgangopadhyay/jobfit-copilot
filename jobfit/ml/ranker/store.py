"""Tables for the ranker: the last ranking (so you can mark jobs by their
number) and your marks (with the features as they were when you marked).

Day 1's schema already has `feedback` (an append-only log of every click,
including "open") and `applications` (the tracker). Marks go there too:
every mark is logged in `feedback`, Save/Applied set the tracker status.
`ranker_marks` keeps only your LATEST mark per job, plus the feature
snapshot the learner and the evaluation need."""
from __future__ import annotations

import json

from ...core.db import ensure_schema
from ...core.schema import utc_now_iso

SQL = """
CREATE TABLE IF NOT EXISTS rankings (
    position  INTEGER PRIMARY KEY,   -- 1 = top of the last ranking
    job_id    TEXT NOT NULL,
    score     REAL NOT NULL,         -- final score shown
    prior     REAL NOT NULL,         -- priority-weighted part
    x         TEXT NOT NULL,         -- JSON feature vector (fit, salary, location, company, freshness, scam)
    ranked_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ranker_marks (
    job_id    TEXT PRIMARY KEY,      -- your latest mark for a job wins
    action    TEXT NOT NULL CHECK (action IN ('save', 'skip', 'applied')),
    prior     REAL NOT NULL,
    x         TEXT NOT NULL,
    day       TEXT NOT NULL,         -- YYYY-MM-DD, for leave-one-day-out evaluation
    marked_at TEXT NOT NULL
);
"""


def ensure(db) -> None:
    ensure_schema(db.conn, SQL)         # no write lock when the tables exist


def save_ranking(db, ranked: list[dict]) -> None:
    ensure(db)
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute("DELETE FROM rankings")
        conn.executemany(
            "INSERT INTO rankings (position, job_id, score, prior, x, ranked_at) VALUES (?, ?, ?, ?, ?, ?)",
            [(i, r["job"]["id"], r["score"], r["prior"], json.dumps(r["x"]), now)
             for i, r in enumerate(ranked, 1)])


def ranking_at(db, positions: list[int]) -> list[dict]:
    ensure(db)
    out = []
    for p in positions:
        row = db.conn.execute("SELECT job_id, prior, x FROM rankings WHERE position = ?", (p,)).fetchone()
        if row is None:
            raise SystemExit(f"no job at position {p} in the last ranking; run python -m jobfit.ml.ranker.rank")
        out.append({"position": p, "job_id": row[0], "prior": row[1], "x": json.loads(row[2])})
    return out


TRACKER = {"save": "saved", "applied": "applied"}


def mark(db, items: list[dict], action: str) -> None:
    ensure(db)
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO ranker_marks (job_id, action, prior, x, day, marked_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (job_id) DO UPDATE SET action = excluded.action, prior = excluded.prior, "
            "x = excluded.x, day = excluded.day, marked_at = excluded.marked_at",
            [(it["job_id"], action, it["prior"], json.dumps(it["x"]), now[:10], now) for it in items])
    for it in items:
        db.add_feedback(it["job_id"], action)                 # Day 1 click log
        if action in TRACKER:
            old = db.get_application(it["job_id"])
            # never move an "interview"/"offer" back to "saved"
            if old is None or (old["status"] == "saved" and action == "applied"):
                db.set_application(it["job_id"], TRACKER[action])


def unmark(db, job_ids: list[str]) -> None:
    ensure(db)
    with db.transaction() as conn:
        conn.executemany("DELETE FROM ranker_marks WHERE job_id = ?", [(j,) for j in job_ids])


def marks(db) -> list[dict]:
    ensure(db)
    return [{"job_id": r[0], "action": r[1], "prior": r[2], "x": json.loads(r[3]), "day": r[4]}
            for r in db.conn.execute(
                "SELECT job_id, action, prior, x, day FROM ranker_marks ORDER BY marked_at")]