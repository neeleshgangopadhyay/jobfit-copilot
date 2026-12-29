"""Day 3 tests: fit scorer (skills, labels, group split, features, training, scoring).

No network and no real dataset: training runs on the small synthetic set from
data.synthetic_pairs(), which is enough to check the plumbing end to end.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jobfit.core.db import Database
from jobfit.core.profile import read_text_any, validate
from jobfit.core.schema import Job
from jobfit.ml.fit import data as fitdata
from jobfit.ml.fit import npml
from jobfit.ml.fit import score as fitscore
from jobfit.ml.fit import train as fittrain
from jobfit.ml.fit.features import FEATURE_NAMES, FeatureBuilder
from jobfit.ml.fit.shapley import sampled_shapley, shapley_matrix
from jobfit.ml.fit.skills import (degree_have, degree_required, extract_skills,
                                  years_have, years_required)


# ----------------------------------------------------------------- skills
def test_extract_skills_aliases_and_punctuation():
    s = extract_skills("Python, scikit-learn and PyTorch; CI/CD on GitHub. C++, Node.js. I love python.")
    assert {"python", "scikit-learn", "pytorch", "ci/cd", "git", "c++", "node.js"} <= s


def test_extract_skills_avoids_everyday_words():
    s = extract_skills("For the rest of the year, in other words, the security guard will go home.")
    assert s == set()


def test_years_and_degrees():
    assert years_required("Minimum 3+ years required, 5 years preferred") == 3
    assert years_required("No experience needed") == 0
    assert years_have("Analyst 2016 - 2020. Age 24 years old") == 4
    assert years_have("Engineer, Jan 2021 to Present", this_year=2026) == 5
    assert degree_have("M.Tech Data Science; B.E. Electrical") == 2
    assert degree_required("Bachelor's degree required, Master's preferred") == 1
    assert degree_have("You will be. Call me.") == 0


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_resume_text_any_notepad_encoding(tmp_path, encoding):
    # Notepad "ANSI" stores the en dash as byte 0x96, which broke the first real run
    text = "M.Tech Data Science \u2013 IIIT Bhopal \u2013 Python, PyTorch"
    path = tmp_path / "resume.txt"
    path.write_bytes(text.encode(encoding))
    assert read_text_any(path) == text


# ------------------------------------------------------------------ labels
@pytest.mark.parametrize("label,mode,y", [
    ("No Fit", "fit", 0), ("Good Fit", "fit", 1), ("Potential Fit", "fit", 1),
    ("Potential Fit", "nofit", 0), ("Potential Fit", "drop", None), (" good  fit ", "fit", 1),
])
def test_label_to_y(label, mode, y):
    assert fitdata.label_to_y(label, mode) == y


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        fitdata.label_to_y("Maybe")


def test_read_pairs_long_fields(tmp_path):
    path = tmp_path / "train.csv"
    long_resume = "python " * 40_000          # > 128 KB, csv's default field limit
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["resume_text", "job_description_text", "label"])
        w.writerow([long_resume, "We need python", "Good Fit"])
        w.writerow(["sales", "We need python", "Potential Fit"])
    rows = fitdata.read_pairs(path, "train", potential_as="drop")
    assert len(rows) == 1 and rows[0]["y"] == 1 and rows[0]["split"] == "train"


def test_download_skips_existing_files(tmp_path):
    for name in fitdata.FILES:
        (tmp_path / name).write_text("resume_text,job_description_text,label\n", encoding="utf-8")
    msgs = []
    fitdata.download(tmp_path, progress=msgs.append)     # would need the network otherwise
    assert all("already downloaded" in m for m in msgs)


# ------------------------------------------------------------------- split
def test_group_split_keeps_resumes_on_one_side():
    rows = fitdata.synthetic_pairs(n_resumes=50, jds_per_resume=4)
    train, test = fitdata.group_split(rows, 0.2, seed=42)
    assert len(train) + len(test) == len(rows)
    assert not ({r["group"] for r in train} & {r["group"] for r in test})
    assert 0.15 <= len(test) / len(rows) <= 0.3
    again, _ = fitdata.group_split(rows, 0.2, seed=42)
    assert [r["group"] for r in again] == [r["group"] for r in train]   # same split every run


def test_resume_key_ignores_spacing_and_case():
    assert fitdata.resume_key("Data  Scientist\nPython") == fitdata.resume_key("data scientist python")


def test_leak_report_counts_reused_resumes():
    rows = [
        {"group": "a", "jd": "x", "split": "train"}, {"group": "b", "jd": "y", "split": "train"},
        {"group": "a", "jd": "z", "split": "test"}, {"group": "c", "jd": "y", "split": "test"},
    ]
    rep = fitdata.leak_report(rows)
    assert rep["test_rows_resume_in_train"] == 0.5
    assert rep["test_rows_jd_in_train"] == 0.5


# ---------------------------------------------------------------- features
def test_features_shape_and_meaning():
    resumes = ["Data scientist. Python, SQL, pandas, machine learning. 2020 - 2024. B.Tech",
               "Sales associate. Customer service, retail, negotiation. 2019 - 2024"]
    jds = ["Hiring data scientist: python, sql, machine learning. 2+ years. Bachelor's degree",
           "Hiring data scientist: python, sql, machine learning. 2+ years. Bachelor's degree"]
    fb = FeatureBuilder().fit(resumes + ["python sql data"], jds + ["sales retail"])
    H, W = fb.both(resumes, jds)
    assert H.shape == (2, len(FEATURE_NAMES)) and W.shape[0] == 2
    f = dict(zip(FEATURE_NAMES, H[0])), dict(zip(FEATURE_NAMES, H[1]))
    assert f[0]["skill_coverage"] == 1.0 and f[1]["skill_coverage"] == 0.0
    assert f[0]["cos_word"] > f[1]["cos_word"]
    assert f[0]["exp_gap"] < 0            # 4 years on the resume, 2 asked
    assert fb.skill_report(resumes[1], jds[1])[1] == ["machine learning", "python", "sql"]


# ------------------------------------------------------- numpy ML toolkit
def test_roc_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)                 # many ties on purpose
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) \
        / (len(pos) * len(neg))
    assert np.isclose(npml.roc_auc(y, s), brute)
    assert np.isnan(npml.roc_auc([1, 1], [0.2, 0.3]))


def test_f1_brier_accuracy():
    y, pred = np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0])
    # class 1: tp 1, fn 1 -> F1 2/3; class 0: tp 2, fp 1 -> F1 0.8
    assert np.isclose(npml.f1_macro(y, pred), (2 / 3 + 0.8) / 2)
    assert np.isclose(npml.brier([1, 0], [0.8, 0.2]), 0.04)
    assert npml.accuracy(y, pred) == 0.75


def test_tfidf_cosine_and_vocab_order():
    docs = ["python machine learning", "python sales", "sales retail", "machine learning python"]
    tf = npml.Tfidf(min_df=1).fit(docs)
    a, b, c = (tf.transform(d) for d in docs[:3])
    assert np.isclose(npml.cosine(a, a), 1.0)
    assert npml.cosine(a, b) > npml.cosine(a, c) == 0.0
    assert tf.vocab["python"] == 0                   # most common term gets index 0
    assert "the" not in tf.vocab and npml.terms("The big data")[:2] == ["big", "data"]


def test_logreg_learns_a_linear_rule():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    y = (X[:, 0] - 2 * X[:, 1] > 0).astype(int)
    m = npml.LogReg(l2=1e-4, epochs=500).fit(X, y)
    assert npml.accuracy(y, m.predict_proba(X) >= 0.5) > 0.97
    assert m.w[0] > 0 > m.w[1] and abs(m.w[2]) < abs(m.w[0])


def test_gbdt_learns_an_interaction_and_stops_early():
    rng = np.random.default_rng(2)
    X = rng.random((3000, 4))
    y = ((X[:, 0] > 0.5) ^ (X[:, 1] > 0.5)).astype(int)     # XOR: no linear model can do this
    m = npml.GBDT(n_trees=300, patience=20).fit(X[:2000], y[:2000], X[2000:2500], y[2000:2500])
    assert npml.accuracy(y[2500:], m.predict_proba(X[2500:]) >= 0.5) > 0.95
    assert 1 <= len(m.trees) <= 300
    lin = npml.LogReg().fit(X[:2000], y[:2000])
    assert npml.accuracy(y[2500:], lin.predict_proba(X[2500:]) >= 0.5) < 0.7


# ---------------------------------------------------------------- shapley
def test_shapley_exact_for_linear_model():
    # for f(x) = w.x and one background row z, feature j always contributes
    # w_j * (x_j - z_j), whatever the order: the sampler must return exactly that
    w = np.array([2.0, -1.0, 0.5, 0.0])
    f = lambda X: X @ w
    x, z = np.array([1.0, 2.0, 3.0, 4.0]), np.array([[0.5, 0.0, 1.0, 9.0]])
    phi, base = sampled_shapley(f, x, z, n_orders=16)
    assert np.allclose(phi, w * (x - z[0]))
    assert np.isclose(base, f(z)[0])


def test_shapley_adds_up_for_nonlinear_model():
    f = lambda X: np.tanh(X[:, 0] * X[:, 1]) + X[:, 2] ** 2
    rng = np.random.default_rng(3)
    X, bg = rng.normal(size=(5, 3)), rng.normal(size=(50, 3))
    out = shapley_matrix(f, X, bg, n_orders=32)
    assert out.shape == (5, 4)
    assert np.allclose(out.sum(axis=1), f(X))      # contributions + base = output, always


# ---------------------------------------------------------- training + scoring
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("fit")
    fittrain.main(["--synthetic", "--out", str(out)])
    return out


def test_training_writes_results_and_beats_chance(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {"rung0_tfidf_cosine", "rung1_logreg", "rung2_gbdt"}
    for r in res["results"].values():
        assert r["roc_auc"] > 0.8 and 0 <= r["brier"] <= 1
        assert 0 <= r["jd_swap_drop"] <= 1
    assert res["best"] in res["results"]
    assert res["importance"] and res["official_split_best"]
    assert (trained / "runs.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert "| model |" in (trained / "results.md").read_text(encoding="utf-8")


def test_gbdt_shapley_adds_up_to_prediction(trained):
    bundle = fitscore.load_bundle(trained / "fit_bundle.pkl")
    m = bundle["models"]["rung2_gbdt"]
    H, W = bundle["builder"].both(["Python, pandas, machine learning, SQL"],
                                  ["Data scientist: python, sql, statistics"])
    contrib = m.shap(H)
    logit = contrib.sum(axis=1)                       # Shapley values + base = log-odds
    assert np.allclose(1 / (1 + np.exp(-logit)), m.proba(H, W), atol=1e-4)


def test_score_jobs_ranks_saves_and_dedups(trained):
    bundle = fitscore.load_bundle(trained / "fit_bundle.pkl")
    db = Database(":memory:")
    jobs = [
        Job("greenhouse:x", "1", "Data Scientist Intern", "Acme", "https://a/1",
            "We need python, machine learning, pandas, sql and statistics.", "Bengaluru, India"),
        Job("lever:y", "2", "Data Scientist Intern", "Acme", "https://b/2",
            "We need python, machine learning, pandas, sql and statistics.", "Bangalore"),
        Job("greenhouse:x", "3", "Account Executive", "Acme", "https://a/3",
            "Sales, negotiation, crm and lead generation. 5+ years.", "Tokyo, Japan"),
    ]
    db.upsert_jobs(jobs)
    stored = db.list_jobs()
    db.save_groups({stored_job["id"]: "g1" for stored_job in stored if stored_job["title"].startswith("Data")})
    resume = "Data Scientist. Python, pandas, machine learning, SQL, statistics. 2022 - 2024. B.Tech"
    scored = fitscore.score_jobs(bundle, resume, stored)
    by_title = {s["job"]["title"]: s for s in scored}
    assert by_title["Data Scientist Intern"]["score"] > by_title["Account Executive"]["score"]
    assert "python" in by_title["Data Scientist Intern"]["matched"]
    assert "crm" in by_title["Account Executive"]["missing"]
    assert all(s["reasons"] == [] for s in scored)    # explained later, only when shown
    bundle["best"] = "rung2_gbdt"
    gbdt = fitscore.score_jobs(bundle, resume, stored, "rung2_gbdt")
    fitscore.explain(bundle, resume, gbdt[:2])
    assert len(gbdt[0]["reasons"]) == 3 and gbdt[0]["reasons"][0][0] in FEATURE_NAMES
    assert "(" in fitscore.why(gbdt[0]["reasons"])
    fitscore.save_scores(db, scored)
    fitscore.save_scores(db, scored)                  # re-scoring updates, no duplicate rows
    assert db.conn.execute("SELECT COUNT(*) FROM fit_scores").fetchone()[0] == 3
    shown = fitscore.one_copy_per_group(db, scored)
    assert [s["job"]["title"] for s in shown].count("Data Scientist Intern") == 1
    assert [fitscore.in_india(s["job"], []) for s in shown] == [True, False]


def test_command_line_training_saves_a_loadable_bundle(tmp_path):
    # Run exactly what the user types. Training through `python -m` once saved
    # classes as "__main__.X", which score.py could not load.
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-m", "jobfit.ml.fit.train", "--synthetic", "--no-leak-check",
         "--out", str(tmp_path)], cwd=root, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    bundle = fitscore.load_bundle(tmp_path / "fit_bundle.pkl")
    assert type(bundle["models"]["rung0_tfidf_cosine"]).__module__ == "jobfit.ml.fit.train"


def test_profile_experience_replaces_the_resume_guess(trained):
    bundle = fitscore.load_bundle(trained / "fit_bundle.pkl")
    names = bundle["feature_names"]
    # a student resume: school and college years make the parser guess 15 years
    resume = "M.Tech Data Science 2024 - 2026. B.E. 2014 - 2018. Class X 2011. Python, SQL."
    jds = ["Senior engineer, 8+ years, python", "Intern, python, no experience needed"]
    guessed, _ = fitscore.features(bundle, resume, jds)
    assert guessed[0, names.index("exp_have")] == 15                    # the bug we found
    fixed, _ = fitscore.features(bundle, resume, jds, exp_years=0)
    assert list(fixed[:, names.index("exp_have")]) == [0, 0]
    assert list(fixed[:, names.index("exp_gap")]) == [8, 0]              # 0 when the job states none


@pytest.mark.parametrize("title,entry", [
    ("Python Developer Intern", True), ("FDE Intern", True), ("Software Engineer", True),
    ("Data Scientist", True), ("Junior Research Fellow (JRF)", True),
    ("Senior Product Manager", False), ("Director, Analytics", False),
    ("Staff Software Engineer", False), ("Sr. Automation Engineer", False),
    ("Account Executive, Commercial & SMB (India)", False), ("Team Lead - Platform", False),
    ("Product Management Intern", True),
])
def test_entry_level_titles(title, entry):
    assert fitscore.is_entry_level(title) is entry


def test_profile_experience_years_validated(tmp_path):
    base = {"name": "N", "resume_path": "r.txt", "keywords": ["k"], "cities": ["c"]}
    (tmp_path / "r.txt").write_text("x", encoding="utf-8")
    assert validate(base | {"experience_years": 0}, tmp_path) == []
    assert any("experience_years" in e for e in validate(base | {"experience_years": -1}, tmp_path))


def test_unknown_model_name_is_rejected(trained):
    bundle = fitscore.load_bundle(trained / "fit_bundle.pkl")
    with pytest.raises(ValueError):
        fitscore.score_jobs(bundle, "python", [], model_name="rung9")