"""Day 7c: opening the database must not write, so the dashboard can read
while another program (collect, score, a second tab) is reading or writing."""
from __future__ import annotations

import sqlite3

import pytest

from jobfit.core import db as dbmod
from jobfit.core.db import Database
from jobfit.ml.ranker import store


@pytest.fixture
def path(tmp_path, monkeypatch):
    p = tmp_path / "j.sqlite3"
    d = Database(p)                       # first open creates the tables
    store.ensure(d)
    d.close()
    monkeypatch.setattr(dbmod, "BUSY_TIMEOUT_S", 0.5)   # keep the test fast
    return p


def test_open_and_read_while_another_program_reads(path):
    other = sqlite3.connect(path)
    other.execute("BEGIN")
    other.execute("SELECT * FROM jobs").fetchall()      # holds a read lock, like a long feed
    try:
        d = Database(path)                               # used to need a write lock here
        assert store.marks(d) == []
        d.close()
    finally:
        other.rollback()
        other.close()


def test_open_and_read_while_another_program_writes(path):
    other = sqlite3.connect(path)
    other.execute("BEGIN IMMEDIATE")                     # a collect run in the middle of a batch
    other.execute("INSERT INTO meta (key, value) VALUES ('x', 'y')")
    try:
        d = Database(path)
        assert store.marks(d) == []                      # readers still see the last commit
        d.close()
    finally:
        other.rollback()
        other.close()


def test_new_database_still_gets_every_table(tmp_path):
    d = Database(tmp_path / "new.sqlite3")
    names = {r[0] for r in d.conn.execute("SELECT name FROM sqlite_master")}
    assert {"jobs", "notices", "job_groups", "meta"} <= names
    assert d.conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "2"
    d.close()