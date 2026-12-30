"""Day 6 tests: personal ranker, feedback, skill gaps (plain numpy; Windows too)."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from jobfit import config
from jobfit.core.db import Database
from jobfit.core.profile import Profile
from jobfit.core.schema import Job
from jobfit.ml.fit.score import FIT_SCORES_SQL
from jobfit.ml.ranker import feedback as FB
from jobfit.ml.ranker import features as F
from jobfit.ml.ranker import rank as R
from jobfit.ml.ranker import store
from jobfit.ml.ranker.model import (LearnedRanker, evaluate, ndcg_at_k, prior_score, scam_multiplier,
                                    weights)
from jobfit.ml.ranker.skillgap import skill_gaps
from jobfit.ml.scam.score import SCAM_SCORES_SQL

TODAY = date(2026, 12, 30)


def profile(**kw):
    base = dict(name="N", resume_path="data/resume.txt", keywords=["ml intern"],
                cities=["Delhi", "Bengaluru", "Bhopal"], remote_ok=True, experience_years=0,
                salary_min=15000, salary_currency="INR", salary_period="month",
                priorities={"fit": 5, "salary": 2, "location": 2, "company": 1, "deadline": 2},
                blocked_companies=[])
    base.update(kw)
    return Profile(**base)


# --------------------------------------------------------------- features
@pytest.mark.parametrize("job, want", [
    ({}, 0.5),                                                                  # no salary given
    ({"salary_max": 30000, "salary_period": "month", "salary_currency": "INR"}, 1.0),
    ({"salary_min": 7500, "salary_period": "month"}, 0.5),                     # half the minimum
    ({"salary_max": 360000, "salary_period": "year", "salary_currency": "INR"}, 1.0),
    ({"salary_max": 5000, "salary_period": "month", "salary_currency": "USD"}, 0.5),   # no FX guessing
])
def test_salary_feature(job, want):
    assert F.salary_feature(job, 15000) == pytest.approx(want)
    assert F.salary_feature(job, 0) == 0.5                                       # no minimum set


@pytest.mark.parametrize("loc, remote, want", [
    ("Bengaluru, India", False, 1.0), ("KA, India", False, 1.0), ("Gurugram, India", False, 1.0),
    ("Bhopal", False, 1.0), ("Remote - India", True, 0.9), ("Pune, India", False, 0.5),
    ("San Francisco", False, 0.0),
])
def test_location_feature(loc, remote, want):
    assert F.location_feature({"location": loc, "is_remote": remote}, ["Delhi", "Bengaluru", "Bhopal"], True) == want


def test_company_and_freshness():
    assert F.company_feature({"source": "greenhouse:rubrik"}) == 1.0
    assert F.company_feature({"source": "jobspy:naukri"}) == 0.5
    assert F.freshness_feature({"posted_at": "2026-12-30"}, TODAY) == pytest.approx(1.0)
    assert F.freshness_feature({"posted_at": "2026-12-16T10:00:00Z"}, TODAY) == pytest.approx(0.5)
    assert F.freshness_feature({}, TODAY) == 0.5
    assert F.freshness_feature({"posted_at": "not a date", "first_seen": "2026-12-02T00:00:00"},
                               TODAY) == pytest.approx(0.25)


def test_min_years_and_entry_filter():
    optisol = {"title": "Agentic AI & Data Engineer",
               "url": "https://www.naukri.com/job-listings-agentic-ai-data-engineer-opti-sol-solutions-chennai-3-to-8-years-231226502042"}
    intern = {"title": "Data Science Intern",
              "url": "https://www.naukri.com/job-listings-data-science-intern-quloi-kolkata-0-to-1-years-211226012803"}
    assert F.min_years(optisol) == 3 and not F.entry_ok(optisol, 0)       # Day 4's miss
    assert F.min_years(intern) == 0 and F.entry_ok(intern, 0)
    assert not F.entry_ok({"title": "Senior Data Scientist"}, 0)
    assert not F.entry_ok({"title": "ML Engineer", "description": "4+ years of experience"}, 0)
    assert F.entry_ok({"title": "ML Engineer", "description": "4+ years of experience"}, 5)


def test_near_dup_key_catches_the_day4_misses():
    a = {"company": "Askgalore digital Indi", "title": "Artificial Intelligence (AI) Internships"}
    b = {"company": "Askgalore Digital", "title": "Artificial Intelligence (AI) Internships"}
    assert F.near_dup_key(a) == F.near_dup_key(b)
    assert F.near_dup_key({"company": "Satyukt Analytics", "title": "Python Developer Intern"}) == \
        F.near_dup_key({"company": "Satyukt", "title": "Python Developer Intern"})
    assert F.near_dup_key(a) != F.near_dup_key({"company": "Askgalore", "title": "Web Intern"})


# ------------------------------------------------------------------ model
def test_weights_prior_and_scam_penalty():
    w = weights({"fit": 5, "salary": 2, "location": 2, "company": 1, "deadline": 2})
    assert sum(w.values()) == pytest.approx(1) and w["fit"] == pytest.approx(5 / 12)
    assert w["freshness"] == pytest.approx(2 / 12)                 # "deadline" slider weighs freshness
    feats = {"fit": 1.0, "salary": 0.5, "location": 1.0, "company": 1.0, "freshness": 1.0}
    s, parts = prior_score(feats, w)
    assert s == pytest.approx(sum(parts.values())) and parts["salary"] == pytest.approx(w["salary"] * 0.5)
    assert prior_score(feats, w, scam=1.0, flagged=True)[0] == pytest.approx(s * 0.2)
    assert prior_score(feats, w, scam=0.2)[0] == pytest.approx(s * 0.96)    # unflagged: light penalty
    assert scam_multiplier(0.0) == scam_multiplier(0.0, True) == 1.0
    assert weights({})["fit"] == 0                                  # all sliders 0: no crash


def _marks_that_like_location(n_days=4, per_day=8, seed=0):
    """A user who saves jobs in their city and skips the rest, whatever the fit."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_days):
        for _ in range(per_day):
            fit, loc = rng.random(), float(rng.random() < 0.5)
            x = [fit, 0.5, loc, 0.5, 0.5, 0.0]
            out.append({"day": f"2026-12-{10 + d}", "action": "save" if loc else "skip",
                        "prior": 0.6 * fit + 0.1 * loc, "x": x})
    return out


def test_learner_waits_for_enough_marks_then_learns_the_preference():
    few = _marks_that_like_location()[:6]
    lr = LearnedRanker().fit(np.array([m["x"] for m in few]),
                             np.array([int(m["action"] == "save") for m in few]))
    assert lr.share == 0 and lr.weights() == {}                    # fewer than 5 of each kind
    marks = _marks_that_like_location()
    lr = LearnedRanker().fit(np.array([m["x"] for m in marks]),
                             np.array([int(m["action"] == "save") for m in marks]))
    assert lr.share == pytest.approx(32 / 62)
    assert lr.weights()["location"] > abs(lr.weights()["fit"])     # it learned what you care about


def test_ndcg_by_hand():
    assert ndcg_at_k([2, 1, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1]) == pytest.approx(1 / np.log2(3))
    assert np.isnan(ndcg_at_k([0, 0]))


def test_leave_one_day_out_evaluation_shows_the_learner_helping():
    res = evaluate(_marks_that_like_location())
    assert res["days"] == 4
    assert res["ndcg_blend"] > res["ndcg_prior"]                  # priorities weight fit; this user doesn't
    assert evaluate([])["days"] == 0


# -------------------------------------------------------- database setup
def _job(i, title, company, loc, source="jobspy:naukri", url=None, **kw):
    return Job(source, str(i), title, company, url or f"https://x/{i}", location=loc,
               description=kw.pop("description", "python sql machine learning"), **kw)


@pytest.fixture
def db():
    d = Database(":memory:")
    d.upsert_jobs([
        _job(1, "Machine Learning Intern", "Acme", "Bengaluru, India", "greenhouse:acme"),
        _job(2, "Data Science Intern", "Quloi", "Kolkata, India"),
        _job(3, "Artificial Intelligence (AI) Internships", "Askgalore digital Indi", "MP, India"),
        _job(4, "Artificial Intelligence (AI) Internships", "Askgalore Digital", "Bhopal, India"),
        _job(5, "Senior Data Scientist", "Big", "Bengaluru, India"),
        _job(6, "ML Intern", "Abroad", "San Francisco"),
        _job(7, "Agentic AI & Data Engineer", "Optisol", "Chennai, India",
             url="https://www.naukri.com/job-listings-agentic-ai-chennai-3-to-8-years-231226502042"),
        _job(8, "Data Entry Intern", "QuickCash", "Delhi, India"),
        _job(9, "AI Intern", "Blocked Co", "Delhi, India"),
    ])
    d.conn.executescript(FIT_SCORES_SQL + SCAM_SCORES_SQL)
    fits = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.75, 5: 0.95, 6: 0.99, 7: 0.9, 8: 0.6, 9: 0.9}
    ids = {j["source_id"]: j["id"] for j in d.list_jobs()}
    rows = [(ids[str(k)], "rung3_bi_encoder", v, json.dumps(["python"]), json.dumps(["docker"]), "[]", "t")
            for k, v in fits.items()]
    rows.append((ids["1"], "rung2_gbdt", 0.1, "[]", "[]", "[]", "t"))     # worse model: must be ignored
    d.conn.executemany("INSERT INTO fit_scores VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    d.conn.execute("INSERT INTO scam_scores VALUES (?, 'm', 0.9, 1, ?, '[]', 't')",
                   (ids["8"], json.dumps(["asks you to pay a fee or deposit"])))
    d.conn.commit()
    d.ids = ids
    yield d
    d.close()


def test_percentiles():
    assert F.percentiles([0.6, 0.9, 0.7]) == [0.0, 1.0, 0.5]
    assert F.percentiles([0.5, 0.5, 1.0]) == [0.25, 0.25, 1.0]          # ties share
    assert F.percentiles([0.3]) == [0.5]


def test_load_scores_prefers_the_best_fit_model(db):
    fit, scam, counts = F.load_scores(db)
    # job 1 is 0.9 among nine bi-encoder scores: 0.6 0.7 0.75 0.8 0.9 0.9 0.9 0.95 0.99
    assert fit[db.ids["1"]][1] == "rung3_bi_encoder" and fit[db.ids["1"]][4] == 0.9
    assert fit[db.ids["1"]][0] == pytest.approx(5 / 8)
    assert fit[db.ids["8"]][0] == 0.0 and fit[db.ids["6"]][0] == 1.0
    assert counts == {"rung3_bi_encoder": 9, "rung2_gbdt": 1}
    assert scam[db.ids["8"]][0] == 0.9 and scam[db.ids["8"]][1] is True


def test_feed_filters_dedups_and_orders(db):
    rows, learner, info = R.feed(db, profile(blocked_companies=["Blocked Co"]))
    titles = [(r["job"]["company"], r["job"]["title"]) for r in rows]
    companies = [c for c, _ in titles]
    assert "Big" not in companies and "Abroad" not in companies and "Optisol" not in companies
    assert "Blocked Co" not in companies
    assert sum(c.startswith("Askgalore") for c in companies) == 1          # near-duplicate merged
    ask = next(r for r in rows if r["job"]["company"].startswith("Askgalore"))
    assert ask["also_in"]
    assert companies[0] == "Acme"                         # best fit, own careers board, in your city
    assert companies[-1] == "QuickCash"                   # scam penalty sinks it
    assert info["no_fit"] == 0 and learner.share == 0


def test_marks_hide_skipped_and_applied_and_store_round_trips(db):
    rows, _, _ = R.feed(db, profile())
    store.save_ranking(db, rows)
    first, second = store.ranking_at(db, [1, 2])
    store.mark(db, [first], "skip")
    store.mark(db, [second], "save")
    store.mark(db, [second], "applied")                    # latest mark wins
    assert {m["job_id"]: m["action"] for m in store.marks(db)} == {first["job_id"]: "skip",
                                                                   second["job_id"]: "applied"}
    # the Day 1 click log and tracker are filled too
    log = db.conn.execute("SELECT action FROM feedback ORDER BY id").fetchall()
    assert [r[0] for r in log] == ["skip", "save", "applied"]
    assert db.get_application(second["job_id"])["status"] == "applied"
    assert db.get_application(first["job_id"]) is None             # a skip is not tracked
    db.set_application(second["job_id"], "interview")
    store.mark(db, [second], "save")                               # an interview is never downgraded
    assert db.get_application(second["job_id"])["status"] == "interview"
    store.mark(db, [second], "applied")
    shown = {r["job"]["id"] for r in R.feed(db, profile())[0]}
    assert first["job_id"] not in shown and second["job_id"] not in shown
    assert first["job_id"] in {r["job"]["id"] for r in R.feed(db, profile(), show_marked=True)[0]}
    store.unmark(db, [first["job_id"]])
    assert first["job_id"] in {r["job"]["id"] for r in R.feed(db, profile())[0]}
    with pytest.raises(SystemExit, match="no job at position 99"):
        store.ranking_at(db, [99])


def test_skill_gaps_ignore_soft_skills_and_what_you_have():
    jobs = [{"title": "Data Intern", "company": f"C{i}", "location": "", "description":
             "python docker kubernetes communication" if i < 3 else "python docker"} for i in range(4)]
    gaps = skill_gaps("I know python and sql.", jobs)
    by = {g["skill"]: g for g in gaps}
    assert "python" not in by and "communication" not in by
    assert by["docker"]["share"] == 1.0 and by["kubernetes"]["share"] == 0.75
    assert gaps[0]["skill"] == "docker"


# --------------------------------------------------------- command line
@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project: profile.json, resume.txt and a database with jobs."""
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "resume.txt").write_text("Python, SQL, machine learning, pandas. " * 10,
                                                  encoding="utf-8")
    (tmp_path / "config" / "profile.json").write_text(json.dumps({
        "name": "N", "resume_path": "data/resume.txt", "keywords": ["ml intern"],
        "cities": ["Bengaluru"], "remote_ok": True, "job_types": ["internship"],
        "experience_years": 0, "salary_min": 15000, "salary_max": 0, "salary_currency": "INR",
        "salary_period": "month", "priorities": {"fit": 5, "salary": 2, "location": 2,
                                                  "company": 1, "deadline": 2},
        "blocked_companies": []}), encoding="utf-8")
    db_path = tmp_path / "data" / "j.sqlite3"
    d = Database(db_path)
    d.upsert_jobs([_job(i, f"ML Intern {i}", f"Co{i}", "Bengaluru, India",
                        description="python docker kubernetes") for i in range(1, 13)])
    d.close()
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", db_path)
    return tmp_path


def test_rank_and_feedback_commands(project, capsys):
    R.main(["--top", "5"])
    out = capsys.readouterr().out
    assert "Ranked 12 jobs" in out and "12 jobs have no fit score yet" in out
    assert "(fit not scored yet)" in out
    assert "Skill gaps" not in out                     # no fit scores: no "best-fitting" jobs yet
    FB.main(["save", "1", "2"])
    FB.main(["skip", "3"])
    out = capsys.readouterr().out
    assert "save    #1: ML Intern" in out and "Your marks: 2 saved, 1 skipped, 0 applied" in out
    FB.main(["list"])
    assert capsys.readouterr().out.count("ML Intern") == 3
    FB.main(["evaluate"])
    assert "Not enough to evaluate yet" in capsys.readouterr().out
    R.main(["--top", "20"])
    assert "Ranked 11 jobs" in capsys.readouterr().out        # the skipped job is hidden
    with pytest.raises(SystemExit, match="give the job numbers"):
        FB.main(["save"])


def test_unscored_jobs_rank_below_scored_ones(db):
    # first real run: a new, unscored marketing job ranked #1 with fit 0.5
    db.upsert_jobs([_job(50, "Performance Marketing", "Puma", "Bengaluru, India",
                         salary_max=40000, salary_period="month", salary_currency="INR")])
    rows, _, info = R.feed(db, profile())
    order = [r["job"]["company"] for r in rows]
    assert info["no_fit"] == 1 and order.index("Puma") > order.index("Acme")


def test_skill_gaps_use_best_fitting_jobs(project, capsys):
    d = Database(config.DB_PATH)
    d.conn.executescript(FIT_SCORES_SQL)
    ids = [j["id"] for j in d.list_jobs()]
    d.conn.executemany("INSERT INTO fit_scores VALUES (?, 'rung3_bi_encoder', ?, '[]', '[]', '[]', 't')",
                       [(j, 0.5 + i / 50) for i, j in enumerate(ids)])
    d.conn.commit()
    d.close()
    R.main(["--top", "3"])
    out = capsys.readouterr().out
    assert "Skill gaps in your 12 best-fitting jobs" in out and "docker" in out and "kubernetes" in out


def test_rank_without_profile_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    with pytest.raises(SystemExit, match="profile.json not found"):
        R.main([])