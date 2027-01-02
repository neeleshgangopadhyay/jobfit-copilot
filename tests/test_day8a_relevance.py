"""Relevance grades on real jobs: the pool, the blind labelling session and
the metrics (Precision@10, NDCG@10, AUC with bootstrap intervals)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from jobfit import config
from jobfit.core.db import Database
from jobfit.core.schema import Job
from jobfit.ml.fit.score import FIT_SCORES_SQL
from jobfit.ml.ranker import blend as B
from jobfit.ml.ranker import relevance as V
from jobfit.sources.news import post_closed

PROFILE = {
    "name": "N", "resume_path": "data/resume.txt", "keywords": ["ml intern"],
    "cities": ["Bengaluru"], "remote_ok": True, "job_types": ["internship"],
    "experience_years": 0, "salary_min": 0, "salary_max": 0, "salary_currency": "INR",
    "salary_period": "month",
    "priorities": {"fit": 5, "salary": 0, "location": 2, "company": 1, "deadline": 2},
    "blocked_companies": []}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """30 jobs; model A's scores agree with the truth (even job numbers are
    good), model B's are the opposite. Job 29 is a sales role."""
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "config" / "profile.json").write_text(json.dumps(PROFILE), encoding="utf-8")
    (tmp_path / "data" / "resume.txt").write_text("Python, machine learning. " * 20, encoding="utf-8")
    db_path = tmp_path / "data" / "j.sqlite3"
    d = Database(db_path)
    d.upsert_jobs([Job("greenhouse:acme", str(i), "Sales Intern" if i == 29 else f"ML Intern {i}", f"Co{i}",
                       f"https://x/{i}", location="Bengaluru, India", description=f"python job {i}")
                   for i in range(30)])
    d.conn.executescript(FIT_SCORES_SQL)
    ids = {j["source_id"]: j["id"] for j in d.list_jobs()}
    rows = []
    for k, jid in ids.items():
        good = int(k) % 2 == 0
        rows.append((jid, "rung3_bi_encoder", 0.9 - int(k) / 100 if good else 0.3 - int(k) / 100))
        rows.append((jid, "rung2_gbdt", (0.2 if good else 0.8) + int(k) / 1000))
        rows.append((jid, "rung0_tfidf_cosine", (0.7 if good else 0.4) + int(k) / 500))
        rows.append((jid, "rung4_cross_encoder", (0.6 if good else 0.5) - int(k) / 700))
    d.conn.executemany("INSERT INTO fit_scores VALUES (?, ?, ?, '[]', '[]', '[]', 't')", rows)
    d.conn.commit()
    d.close()
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setattr(V, "LABEL_FILE", tmp_path / "data" / "labels" / "relevance.csv")
    monkeypatch.setattr(V, "POOL_FILE", tmp_path / "data" / "labels" / "relevance_pool.json")
    monkeypatch.setattr(V, "REPORT_DIR", tmp_path / "data" / "eval")
    monkeypatch.setattr(B, "BLEND_FILE", tmp_path / "data" / "models" / "ranker" / "blend.json")
    return tmp_path, ids


def _setup():
    from jobfit.core.profile import load_profile
    db = Database(config.DB_PATH)
    profile = load_profile(config.CONFIG_DIR / "profile.json")
    rows = V.candidates(db, profile)
    return db, rows, V.methods(rows, V.model_scores(db), B.percentile_maps(db))


def test_metrics_on_hand_examples():
    assert V.precision_at_k([2, 1, 0, 0], 10) == 0.5                      # fewer than 10: share of them
    assert V.auc([3, 2, 1], [1, 1, 0]) == 1.0 and V.auc([1, 2, 3], [1, 1, 0]) == 0.0
    assert V.auc([1, 1], [1, 0]) == 0.5                                   # a tie counts half
    m = V.metrics([0.9, 0.8, 0.1], [2, 0, 1])
    assert m["p_at_k"] == pytest.approx(2 / 3) and 0 < m["ndcg_at_k"] < 1


def test_pool_takes_every_methods_top_then_random(project):
    db, rows, how = _setup()
    pool = V.build_pool(rows, how, n=20, top_each=5)
    db.close()
    assert len(pool["job_ids"]) == 20 == len(set(pool["job_ids"]))
    assert set(pool["from_method_top"]) >= {"Best for me (priority sliders)", "Fit only: rung3_bi_encoder",
                                             "Fit only: rung2_gbdt", "Newest first"}
    top_b = sorted(how["Fit only: rung2_gbdt"], key=lambda j: -how["Fit only: rung2_gbdt"][j])[:5]
    assert set(top_b) <= set(pool["job_ids"])                           # the worse model's picks are judged too
    assert pool["job_ids"] != sorted(pool["job_ids"], key=lambda j: -how["Best for me (priority sliders)"][j])


def test_blind_session_saves_each_answer_and_goes_back(project):
    tmp, _ = project
    db, rows, _ = _setup()
    db.close()
    jobs = [r["job"] for r in rows[:4]]
    shown, opened = [], []
    answers = iter(["2", "x", "o", "0", "b", "1", "s", "q"])
    labels = V.label_session(jobs, [], ask=lambda _: next(answers), show=shown.append,
                             open_url=opened.append)
    text = "\n".join(shown)
    assert "%" not in text.split("grades to")[0] and "rung" not in text   # no score or model shown
    assert opened == [jobs[1]["url"]]
    assert [(r["job_id"], r["grade"]) for r in labels] == [(jobs[0]["id"], "2"), (jobs[1]["id"], "1")]
    assert [r["grade"] for r in V.load_labels()] == ["2", "1"]            # on disk after each answer


def test_evaluation_finds_the_good_model_and_the_bad_one(project):
    tmp, ids = project
    db, rows, how = _setup()
    db.close()
    labels = [{"job_id": jid, "grade": "2" if int(k) % 2 == 0 and k != "29" else "0", "title": "", "company": "",
               "source": "", "labelled_at": ""} for k, jid in ids.items()]
    res = V.evaluate(how, labels)
    t = res["table"]
    assert res["n"] == 30 and res["apply"] == 15
    assert t["Fit only: rung3_bi_encoder"]["p_at_k"] == 1.0 and t["Fit only: rung3_bi_encoder"]["auc"] == 1.0
    assert t["Fit only: rung2_gbdt"]["p_at_k"] == 0.0 and t["Fit only: rung2_gbdt"]["auc"] == 0.0
    lo, hi = t["Fit only: rung3_bi_encoder"]["ci"]["auc"]
    assert lo <= 1.0 <= hi + 1e-9
    assert 0.4 < res["random"]["p_at_k"] < 0.6
    md = V.report(res)
    assert "| Fit only: rung3_bi_encoder | 1.00" in md and "Random order" in md


def test_a_model_that_scored_few_jobs_is_reported_not_compared(project):
    _, ids = project
    how = {"A": {j: 1.0 for j in ids.values()}, "B": {next(iter(ids.values())): 1.0}}
    labels = [{"job_id": j, "grade": "1"} for j in ids.values()]
    res = V.evaluate(how, labels)
    assert set(res["table"]) == {"A"} and res["skipped"] == {"B": 1} and res["n"] == 30


def test_command_line_builds_pool_once_then_evaluates(project, capsys):
    tmp, ids = project
    V.main(["--n", "12", "--export", str(tmp / "out.csv")])
    pool1 = json.loads(V.POOL_FILE.read_text(encoding="utf-8"))
    V.main(["--export", str(tmp / "out.csv")])                           # second run: same pool
    assert json.loads(V.POOL_FILE.read_text(encoding="utf-8"))["job_ids"] == pool1["job_ids"]
    with pytest.raises(SystemExit):
        V.main(["--eval"])                                               # no grades yet
    V.save_labels([{"job_id": j, "grade": str(int(k) % 2 * 2)} for k, j in ids.items()])
    V.main(["--eval"])
    assert (V.REPORT_DIR / "relevance.md").exists()
    assert "Precision@10" in capsys.readouterr().out


# ------------------------------------------------------------- fix batch 2
REAL_CLOSED = [
    "Honeywell Internship 2027 is closed. All five requisitions now show “This job is no longer available”.",
    "All five roles on this page (R69256, R71000) were closed by 30 December 2026.",
    "The IT Apprentice Trainee role took applications until 10 December 2026, and Baxter has since removed the listing.",
    "Zebra has taken the listing down.",
    "Gurgaon, Bangalore — Closed, India"]
REAL_OPEN = [
    "Amazon Internship 2027 has two intern roles open in India. The SDE I Intern listings for 2027 graduates "
    "have closed. No stipend or closing date is published, so apply ASAP.",
    "Labcorp Internship 2027 now has five open, paid internships of six months each.",
    "Wealth & Retail Banking (WRB) is for 2026 graduates and its last day is 31 December 2026.",
    "Work on closed-loop control and a closed beta. Applications open till 10 Jan."]


@pytest.mark.parametrize("text", REAL_CLOSED)
def test_closed_wording_from_real_posts(text):
    assert post_closed(text)


@pytest.mark.parametrize("text", REAL_OPEN)
def test_open_posts_are_not_called_closed(text):
    assert not post_closed(text)


def test_blend_learns_weights_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.random((120, len(B.INPUTS)))
    g = np.where(X[:, 0] > 0.6, 2, np.where(X[:, 0] > 0.4, 1, 0))          # only fit_tfidf matters
    m = B.Blend().fit(X, (g >= 1).astype(float), np.where(g == 2, 2.0, 1.0))
    assert np.argmax(np.abs(m.w)) == 0 and m.w[0] > 0
    B.save(m, {"n": 120}, tmp_path / "b.json")
    m2 = B.load(tmp_path / "b.json")
    assert np.allclose(m.proba(X), m2.proba(X))
    oof = B.cross_val_scores(X, g, repeats=2)
    assert V.auc(list(oof), list(g)) > 0.9                               # learnable signal found out of fold
    noise = B.cross_val_scores(rng.random((120, len(B.INPUTS))), g, repeats=2)
    assert V.auc(list(noise), list(g)) < 0.7                             # and no signal invented from noise


def test_broken_blend_file_falls_back_to_the_sliders(tmp_path):
    p = tmp_path / "b.json"
    p.write_text('{"inputs": ["old"], "w": []}', encoding="utf-8")
    assert B.load(p) is None


def test_learn_deploys_a_better_blend_and_the_feed_uses_it(project):
    tmp, ids = project
    from jobfit.core.profile import load_profile
    from jobfit.ml.ranker import rank as R
    V.save_pool({"job_ids": list(ids.values()), "from_method_top": {}, "random": 0, "candidates": 30})
    # grades that the sliders get exactly wrong (their fit model ranks even jobs first,
    # these grades favour odd ones): a blend learned from the grades must fix that
    V.save_labels([{"job_id": jid, "grade": "2" if int(k) % 2 == 1 else "0"} for k, jid in ids.items()])
    V.main(["--learn"])
    assert B.BLEND_FILE.exists()
    text = (V.REPORT_DIR / "blend.md").read_text(encoding="utf-8")
    assert "DEPLOYED" in text and V.LEARNED in text and "| fit_bi |" in text
    assert "Learned blend, free weights (CV)" in text and "| salary (>= 0) |" in text
    db = Database(config.DB_PATH)
    profile = load_profile(config.CONFIG_DIR / "profile.json")
    rows, _, info = R.feed(db, profile, show_marked=True)
    sliders, _, info2 = R.feed(db, profile, show_marked=True, use_blend=False)
    db.close()
    assert info["blend"] == "learned from your grades" and info2["blend"] == "priority sliders"
    assert "fit_bi" in rows[0]["parts"] and "fit" in rows[0]["feats"]      # "why" shows the blend's inputs
    top = [int(next(k for k, v in ids.items() if v == r["job"]["id"])) % 2 for r in rows[:10]]
    assert top.count(1) >= 9                                               # the graded-good (odd) jobs first


def test_open_only_view_drops_closed_drives(project):
    tmp, ids = project
    first = next(iter(ids.values()))
    db = Database(config.DB_PATH)
    job = next(j for j in db.list_jobs() if j["id"] == first)
    db.close()
    assert V.is_open(job)
    assert not V.is_open(dict(job, description="Acme Internship 2027 is closed."))
    assert not V.is_open(dict(job, description="Last date to apply: 1 January 2020"))


# ------------------------------------------------------ Day 8: constraint
def test_preference_weights_never_go_negative():
    rng = np.random.default_rng(1)
    X = rng.random((200, len(B.INPUTS)))
    # relevance follows fit_tfidf and goes AGAINST salary and location (confounded sample)
    z = 3 * X[:, 0] - 1.5 * X[:, 3] - 1.5 * X[:, 4]
    g = np.where(z > 0.6, 2, np.where(z > 0.1, 1, 0))
    y, sw = (g >= 1).astype(float), np.where(g == 2, 2.0, 1.0)
    free = B.Blend().fit(X, y, sw)
    held = B.Blend(nonneg=B.NONNEG_IDX).fit(X, y, sw)
    assert free.w[3] < 0 and free.w[4] < 0                              # unconstrained: pushed down
    assert all(held.w[j] >= 0 for j in B.NONNEG_IDX)                    # constrained: never against a job
    assert held.w[0] > 0


def test_constraint_changes_nothing_when_preferences_help():
    rng = np.random.default_rng(2)
    X = rng.random((200, len(B.INPUTS)))
    z = 2 * X[:, 0] + 1.0 * X[:, 4]                                      # location really helps
    g = np.where(z > 1.6, 2, np.where(z > 1.0, 1, 0))
    y, sw = (g >= 1).astype(float), np.where(g == 2, 2.0, 1.0)
    free = B.Blend().fit(X, y, sw)
    held = B.Blend(nonneg=B.NONNEG_IDX).fit(X, y, sw)
    if all(free.w[j] >= 0 for j in B.NONNEG_IDX):
        assert np.allclose(free.w, held.w, atol=1e-6)
    assert held.w[4] > 0


def test_old_blend_file_without_constraint_still_loads(tmp_path):
    m = B.Blend().fit(np.random.default_rng(3).random((40, len(B.INPUTS))), np.r_[np.ones(20), np.zeros(20)])
    d = m.to_dict()
    d.pop("nonneg")
    (tmp_path / "b.json").write_text(json.dumps(d), encoding="utf-8")
    assert B.load(tmp_path / "b.json") is not None


def test_deployed_info(tmp_path):
    assert B.deployed_info(tmp_path / "none.json") is None
    m = B.Blend(nonneg=B.NONNEG_IDX).fit(np.random.default_rng(4).random((40, len(B.INPUTS))),
                                          np.r_[np.ones(20), np.zeros(20)])
    B.save(m, {"n": 75, "trained": "2027-01-02 10:00"}, tmp_path / "b.json")
    assert B.deployed_info(tmp_path / "b.json")["n"] == 75


# ------------------------------------------- Day 8: deploy by the evidence
def test_only_tfidf_ranks_exactly_like_tfidf():
    X = np.random.default_rng(6).random((50, len(B.INPUTS)))
    m = B.Blend.only(X, "fit_tfidf")
    assert list(np.argsort(-m.proba(X))) == list(np.argsort(-X[:, 0]))
    assert set(m.parts(list(X[0]))) == set(B.INPUTS) and m.parts(list(X[0]))["fit_bi"] == 0


def test_learn_deploys_tfidf_alone_when_it_ranks_best(project):
    tmp, ids = project
    V.save_pool({"job_ids": list(ids.values()), "from_method_top": {}, "random": 0, "candidates": 30})
    # fixture: TF-IDF puts the even jobs first, and the grades say even jobs are good:
    # TF-IDF is perfect, so a learned blend can at best tie it, and on a tie the simpler one wins
    V.save_labels([{"job_id": jid, "grade": "2" if int(k) % 2 == 0 else "0"} for k, jid in ids.items()])
    V.main(["--learn"])
    text = (V.REPORT_DIR / "blend.md").read_text(encoding="utf-8")
    res = json.loads((V.REPORT_DIR / "blend.json").read_text(encoding="utf-8"))
    assert res["chosen"] == V.TFIDF and f"Chosen by the evidence: {V.TFIDF}" in text
    # the sliders (bi-encoder) are perfect here too, so nothing is deployed: it must BEAT them
    assert "NOT deployed" in text and not B.BLEND_FILE.exists()


def test_describe_names_what_is_deployed():
    assert "learned from your 75 graded jobs" in B.describe({"n": 75, "cv_auc": 0.76, "kind": "Learned blend"})
    assert "TF-IDF resume match" in B.describe({"n": 75, "cv_auc": 0.81, "kind": "TF-IDF fit alone (no training)"})