"""Local SQLite storage. Everything stays on the user's machine.

Why SQLite: one file, no server, in the standard library, and fast enough for
the tens of thousands of postings a personal job search ever sees.

Tables created now (Day 1):
  jobs          every normalised posting, one row per (portal, portal id)
  source_runs   one row per adapter run: the "source health" panel reads this
  api_usage     calls per source per month, so Adzuna's free quota is never blown
  feedback      Save / Skip / Applied clicks: training data for the ranker (Day 6)
  applications  the tracker (Saved -> Applied -> Interview -> Offer/Rejected)
Notices get their own table on Day 2, when the notice watcher exists.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from .schema import Job, utc_now_iso

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id                 TEXT PRIMARY KEY,
    source             TEXT NOT NULL,
    source_id          TEXT NOT NULL,
    title              TEXT NOT NULL,
    company            TEXT NOT NULL DEFAULT '',
    url                TEXT NOT NULL,
    description        TEXT NOT NULL DEFAULT '',
    location           TEXT NOT NULL DEFAULT '',
    is_remote          INTEGER NOT NULL DEFAULT 0,
    job_type           TEXT NOT NULL DEFAULT 'unknown',
    salary_min         REAL,
    salary_max         REAL,
    salary_currency    TEXT NOT NULL DEFAULT '',
    salary_period      TEXT NOT NULL DEFAULT 'unknown',
    salary_is_estimate INTEGER NOT NULL DEFAULT 0,
    posted_at          TEXT,
    fetched_at         TEXT NOT NULL,
    first_seen         TEXT NOT NULL,
    last_seen          TEXT NOT NULL,
    raw                TEXT NOT NULL DEFAULT '{}',
    UNIQUE (source, source_id)
);
CREATE INDEX IF NOT EXISTS idx_jobs_last_seen ON jobs (last_seen);
CREATE INDEX IF NOT EXISTS idx_jobs_source    ON jobs (source);

CREATE TABLE IF NOT EXISTS source_runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    fetched     INTEGER NOT NULL DEFAULT 0,
    inserted    INTEGER NOT NULL DEFAULT 0,
    updated     INTEGER NOT NULL DEFAULT 0,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS api_usage (
    source TEXT NOT NULL,
    month  TEXT NOT NULL,          -- 'YYYY-MM'
    calls  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source, month)
);

CREATE TABLE IF NOT EXISTS feedback (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  TEXT NOT NULL REFERENCES jobs (id),
    action  TEXT NOT NULL CHECK (action IN ('save', 'skip', 'applied', 'open')),
    at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS applications (
    job_id     TEXT PRIMARY KEY REFERENCES jobs (id),
    status     TEXT NOT NULL CHECK (status IN
               ('saved', 'applied', 'interview', 'offer', 'rejected', 'withdrawn')),
    notes      TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""

# Columns we write on insert. first_seen/last_seen are managed here, not by callers.
_JOB_COLUMNS = (
    "id", "source", "source_id", "title", "company", "url", "description",
    "location", "is_remote", "job_type", "salary_min", "salary_max",
    "salary_currency", "salary_period", "salary_is_estimate", "posted_at",
    "fetched_at", "raw",
)


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row          # rows behave like dicts
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        self.conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All-or-nothing: a crash halfway through a run leaves no half-written batch."""
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---------------------------------------------------------------- jobs
    def upsert_jobs(self, jobs: list[Job]) -> tuple[int, int]:
        """Insert new postings; refresh ones already stored. Returns (inserted, updated).

        On a re-fetch we refresh the content (a description can be edited) and
        last_seen, but keep first_seen: "how long has this been open" is a useful
        signal later (stale postings are often already filled).
        """
        inserted = updated = 0
        now = utc_now_iso()
        with self.transaction() as conn:
            for job in jobs:
                row = job.to_row()
                exists = conn.execute(
                    "SELECT 1 FROM jobs WHERE id = ?", (row["id"],)
                ).fetchone()
                if exists:
                    sets = ", ".join(f"{c} = :{c}" for c in _JOB_COLUMNS if c != "id")
                    conn.execute(
                        f"UPDATE jobs SET {sets}, last_seen = :now WHERE id = :id",
                        {**{c: row[c] for c in _JOB_COLUMNS}, "now": now},
                    )
                    updated += 1
                else:
                    cols = ", ".join(_JOB_COLUMNS) + ", first_seen, last_seen"
                    marks = ", ".join(f":{c}" for c in _JOB_COLUMNS) + ", :now, :now"
                    conn.execute(
                        f"INSERT INTO jobs ({cols}) VALUES ({marks})",
                        {**{c: row[c] for c in _JOB_COLUMNS}, "now": now},
                    )
                    inserted += 1
        return inserted, updated

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _job_row(row) if row else None

    def list_jobs(
        self, source: Optional[str] = None, seen_since: Optional[str] = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM jobs WHERE 1 = 1", []
        if source:
            sql += " AND source = ?"
            args.append(source)
        if seen_since:
            sql += " AND last_seen >= ?"
            args.append(seen_since)
        sql += " ORDER BY last_seen DESC LIMIT ?"
        args.append(limit)
        return [_job_row(r) for r in self.conn.execute(sql, args)]

    def count_jobs(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    # ------------------------------------------------------- source health
    def start_run(self, source: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO source_runs (source, started_at) VALUES (?, ?)",
                (source, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def finish_run(
        self, run_id: int, fetched: int = 0, inserted: int = 0, updated: int = 0,
        error: Optional[str] = None,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE source_runs SET finished_at = ?, fetched = ?, inserted = ?, "
                "updated = ?, error = ? WHERE run_id = ?",
                (utc_now_iso(), fetched, inserted, updated, error, run_id),
            )

    def last_runs(self) -> list[dict[str, Any]]:
        """Most recent run per source, for the source health panel."""
        rows = self.conn.execute(
            "SELECT r.* FROM source_runs r JOIN ("
            "  SELECT source, MAX(run_id) AS m FROM source_runs GROUP BY source"
            ") last ON r.run_id = last.m ORDER BY r.source"
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ API quota
    def add_api_calls(self, source: str, n: int = 1, month: Optional[str] = None) -> None:
        month = month or utc_now_iso()[:7]
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO api_usage (source, month, calls) VALUES (?, ?, ?) "
                "ON CONFLICT (source, month) DO UPDATE SET calls = calls + excluded.calls",
                (source, month, n),
            )

    def api_calls_this_month(self, source: str, month: Optional[str] = None) -> int:
        month = month or utc_now_iso()[:7]
        row = self.conn.execute(
            "SELECT calls FROM api_usage WHERE source = ? AND month = ?", (source, month)
        ).fetchone()
        return int(row[0]) if row else 0

    # ---------------------------------------------- feedback and tracker
    def add_feedback(self, job_id: str, action: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO feedback (job_id, action, at) VALUES (?, ?, ?)",
                (job_id, action, utc_now_iso()),
            )

    def set_application(self, job_id: str, status: str, notes: str = "") -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO applications (job_id, status, notes, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (job_id) DO UPDATE SET "
                "status = excluded.status, notes = excluded.notes, "
                "updated_at = excluded.updated_at",
                (job_id, status, notes, utc_now_iso()),
            )

    def get_application(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM applications WHERE job_id = ?", (job_id,)
        ).fetchone()
        return dict(row) if row else None


def _job_row(row: sqlite3.Row) -> dict[str, Any]:
    """SQLite row -> plain dict with real booleans and the raw payload decoded."""
    d = dict(row)
    d["is_remote"] = bool(d["is_remote"])
    d["salary_is_estimate"] = bool(d["salary_is_estimate"])
    d["raw"] = json.loads(d["raw"] or "{}")
    return d