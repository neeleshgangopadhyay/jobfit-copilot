"""Day 1 tests: schema, database, text cleaning, profile, and both adapters.

No test touches the network: the adapters are tested on recorded responses in
tests/fixtures, and the fetch path is tested with get_json replaced by a stub.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jobfit.core import normalise
from jobfit.core.db import Database
from jobfit.core.profile import Profile, load_profile, validate
from jobfit.core.schema import Job, make_job_id
from jobfit.sources import adzuna, greenhouse
from jobfit.sources.http import redact

FIXTURES = Path(__file__).parent / "fixtures"


def _job(**overrides) -> Job:
    base = dict(source="test", source_id="1", title="ML Intern", company="Acme",
                url="https://example.com/1")
    base.update(overrides)
    return Job(**base)


# ------------------------------------------------------------------ schema
def test_job_id_is_stable_and_source_specific():
    assert make_job_id("adzuna", "42") == make_job_id("Adzuna ", " 42")
    assert make_job_id("adzuna", "42") != make_job_id("greenhouse:x", "42")


@pytest.mark.parametrize("field", ["source", "source_id", "title", "url"])
def test_job_rejects_empty_required_fields(field):
    with pytest.raises(ValueError):
        _job(**{field: "  "})


def test_job_rejects_unknown_job_type():
    with pytest.raises(ValueError):
        _job(job_type="gig")


def test_job_swaps_reversed_salary_range():
    j = _job(salary_min=500.0, salary_max=100.0)
    assert (j.salary_min, j.salary_max) == (100.0, 500.0)


# ---------------------------------------------------------------- database
def test_upsert_inserts_then_updates_and_keeps_first_seen():
    db = Database(":memory:")
    assert db.upsert_jobs([_job()]) == (1, 0)
    first = db.get_job(_job().id)
    assert db.upsert_jobs([_job(description="edited")]) == (0, 1)
    again = db.get_job(_job().id)
    assert db.count_jobs() == 1
    assert again["description"] == "edited"
    assert again["first_seen"] == first["first_seen"]
    assert again["is_remote"] is False and isinstance(again["raw"], dict)


def test_api_usage_counts_per_month():
    db = Database(":memory:")
    db.add_api_calls("adzuna", 3, month="2026-12")
    db.add_api_calls("adzuna", 2, month="2026-12")
    db.add_api_calls("adzuna", 1, month="2027-01")
    assert db.api_calls_this_month("adzuna", month="2026-12") == 5
    assert db.api_calls_this_month("adzuna", month="2027-01") == 1


def test_source_runs_report_latest_per_source():
    db = Database(":memory:")
    r1 = db.start_run("adzuna"); db.finish_run(r1, fetched=5)
    r2 = db.start_run("adzuna"); db.finish_run(r2, error="HTTP 429")
    r3 = db.start_run("greenhouse"); db.finish_run(r3, fetched=9)
    last = {r["source"]: r for r in db.last_runs()}
    assert last["adzuna"]["error"] == "HTTP 429"
    assert last["greenhouse"]["fetched"] == 9


def test_feedback_and_application_need_a_real_job():
    db = Database(":memory:")
    db.upsert_jobs([_job()])
    db.add_feedback(_job().id, "save")
    db.set_application(_job().id, "applied")
    db.set_application(_job().id, "interview", notes="round 1 on Monday")
    assert db.get_application(_job().id)["status"] == "interview"
    with pytest.raises(Exception):          # foreign key: unknown job
        db.add_feedback("no-such-job", "save")
    with pytest.raises(Exception):          # CHECK constraint: unknown action
        db.add_feedback(_job().id, "like")


# --------------------------------------------------------------- normalise
def test_html_to_text_unescapes_strips_and_drops_scripts():
    raw = "&lt;p&gt;Hi &amp;amp; welcome&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;&lt;script&gt;x()&lt;/script&gt;"
    text = normalise.html_to_text(raw)
    assert "Hi & welcome" in text and "- Python" in text
    assert "x()" not in text and "<" not in text


def test_job_type_title_wins_for_internships():
    assert normalise.guess_job_type("ML Intern", "full_time") == "internship"
    assert normalise.guess_job_type("Engineer", "permanent") == "full_time"
    assert normalise.guess_job_type("Engineer", "") == "unknown"


def test_remote_check_ignores_unrelated_words():
    assert normalise.looks_remote("Data Scientist (Remote)", "India")
    assert not normalise.looks_remote("Data Scientist", "Remoteville Road, Delhi")


# ------------------------------------------------------------------ profile
def test_profile_example_is_valid(tmp_path):
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "config" / "profile.example.json").read_text(encoding="utf-8"))
    # The example points at a resume that only exists on the user's machine.
    errors = [e for e in validate(data, root) if "resume file not found" not in e]
    assert errors == []


def test_profile_validation_reports_every_problem(tmp_path):
    errors = validate({"keywords": [""], "salary_min": 5, "salary_max": 1,
                       "priorities": {"vibes": 3}, "job_types": ["gig"]}, tmp_path)
    text = " | ".join(errors)
    for expected in ("'name'", "'resume_path'", "'cities'", "salary_min is larger",
                     "unknown priority", "job type"):
        assert expected in text


def test_priorities_normalise_to_one():
    p = Profile(name="x", resume_path="r.txt", keywords=["a"], cities=["b"],
                priorities={"fit": 3, "salary": 1})
    w = p.normalised_priorities()
    assert abs(sum(w.values()) - 1) < 1e-9 and abs(w["fit"] - 0.75) < 1e-9
    assert Profile(name="x", resume_path="r", keywords=["a"], cities=["b"]) \
        .normalised_priorities()["fit"] == pytest.approx(0.2)


def test_load_profile_round_trip(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "resume.txt").write_text("Python, PyTorch", encoding="utf-8")
    cfg = tmp_path / "config" / "profile.json"
    cfg.write_text(json.dumps({"name": "N", "resume_path": "data/resume.txt",
                               "keywords": ["ml intern"], "cities": ["Delhi"],
                               "blocked_companies": ["Spammy Corp"]}), encoding="utf-8")
    p = load_profile(cfg)
    assert p.is_blocked("spammy corp ") and not p.is_blocked("Acme")


# ---------------------------------------------------------------- adapters
def test_adzuna_parse_maps_fields_and_skips_broken_records():
    payload = json.loads((FIXTURES / "adzuna_sample.json").read_text(encoding="utf-8"))
    jobs = adzuna.parse_results(payload, country="in")
    assert len(jobs) == 2                                # broken record skipped
    intern, ds = jobs
    assert intern.job_type == "internship"               # title beats "full_time"
    assert intern.salary_is_estimate is True             # Adzuna predicted it
    assert intern.salary_currency == "INR" and intern.salary_period == "year"
    assert "  " not in intern.description                # whitespace cleaned
    assert ds.is_remote and ds.salary_min is None and ds.salary_currency == ""


def test_adzuna_url_contains_params_but_redacts_keys():
    url = adzuna.build_url("MYID", "SECRETKEY", "ml intern", "Delhi")
    assert "what=ml+intern" in url and "where=Delhi" in url
    safe = redact(url)
    assert "SECRETKEY" not in safe and "MYID" not in safe


def test_adzuna_fetch_counts_only_network_calls_and_respects_budget(monkeypatch):
    payload = json.loads((FIXTURES / "adzuna_sample.json").read_text(encoding="utf-8"))
    calls = {"n": 0}

    def fake_get_json(url, cache_dir=None, **kw):
        calls["n"] += 1
        return payload, calls["n"] > 1        # first call "network", rest "cache"

    monkeypatch.setattr(adzuna, "get_json", fake_get_json)
    db = Database(":memory:")
    jobs = adzuna.fetch(db, "id", "key", ["ml"], ["Delhi", "Bengaluru"], pages=1)
    assert len(jobs) == 4 and db.api_calls_this_month("adzuna") == 1

    db.add_api_calls("adzuna", 10)
    with pytest.raises(adzuna.QuotaExceeded):
        adzuna.fetch(db, "id", "key", ["ml"], ["Delhi"], max_calls_per_month=5)


def test_greenhouse_parse_cleans_html_and_uses_first_published():
    payload = json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8"))
    jobs = greenhouse.parse_board(payload, token="example", company="Example Inc")
    intern, senior = jobs
    assert intern.source == "greenhouse:example" and intern.company == "Example Inc"
    assert intern.job_type == "internship"
    assert "RAG" in intern.description and "<" not in intern.description
    assert "track()" not in intern.description
    assert intern.posted_at.startswith("2026-12-18")
    assert senior.is_remote and "content" not in senior.raw


def test_adapters_output_stores_cleanly():
    db = Database(":memory:")
    a = adzuna.parse_results(json.loads((FIXTURES / "adzuna_sample.json").read_text(encoding="utf-8")))
    g = greenhouse.parse_board(json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8")), "example", "Example")
    assert db.upsert_jobs(a + g) == (4, 0)
    assert len(db.list_jobs(source="adzuna")) == 2