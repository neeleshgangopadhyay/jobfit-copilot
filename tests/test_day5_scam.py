"""Day 5 tests: scam / fake-job detector (classical part, plain numpy).

They run on Windows too. No download: synthetic ads stand in for EMSCAD.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jobfit import config
from jobfit.core.db import Database
from jobfit.core.normalise import html_to_text
from jobfit.core.schema import Job
from jobfit.ml.fit.npml import Tfidf
from jobfit.ml.scam import data as scamdata
from jobfit.ml.scam import redflags
from jobfit.ml.scam import score as scamscore
from jobfit.ml.scam import train as scamtrain
from jobfit.ml.scam.sparse import (CSR, SparseLogReg, at_threshold, average_precision,
                                   best_f1_threshold, threshold_for_precision)

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------- red flags
@pytest.mark.parametrize("text, flag", [
    ("Pay a small registration fee of Rs 500 to confirm your seat", "asks_fee"),
    ("Refundable security deposit required", "asks_fee"),
    ("Message HR on WhatsApp 98xxxxxx", "personal_contact"),
    ("send CV to hiring.team@gmail.com", "personal_contact"),
    ("Earn ₹2000 per day", "easy_money"),
    ("weekly pay, be your own boss", "easy_money"),
    ("Simple data entry from home", "home_typing"),
    ("No experience required, training given", "no_experience"),
    ("Direct joining, no interview", "no_interview"),
    ("URGENT hiring, immediate joining", "urgency"),
    ("Share your Aadhaar and bank account number", "asks_id_or_bank"),
    ("You will receive a cheque deposit and wire transfer the rest", "money_transfer"),
])
def test_red_flags_fire(text, flag):
    assert redflags.flags(text)[flag]


def test_red_flags_stay_quiet_on_a_normal_ad():
    ad = ("Data Science Intern at Acme Analytics, Bengaluru. You will build machine learning "
          "models in Python and SQL with our team. 2 rounds of interviews. Stipend 25,000/month.")
    assert not any(redflags.flags(ad).values())
    assert redflags.reasons(ad) == []


@pytest.mark.parametrize("text", [
    # found on the first live run: payments companies describe their products
    # with these words, and the first rules flagged every Razorpay job
    "Razorpay powers payments via cards, UPI, bank accounts, WhatsApp Pay and cheque deposits.",
    "Reconcile money transfers and own data entry into the ledgers.",
    "Customers share bank account details with partner banks through our APIs.",
    "Build fraud models for credit card and debit card transactions; gift card programs.",
    "Write to careers@razorpay.com or our Outlook calendar.",
])
def test_red_flags_need_a_scam_action_not_a_topic_word(text):
    assert not any(redflags.flags(text).values()), redflags.reasons(text)


def test_reasons_are_readable_and_ordered():
    r = redflags.reasons("Urgent hiring! Pay the fee and message us on WhatsApp")
    assert r == [redflags.FLAGS[n][1] for n in ("asks_fee", "personal_contact", "urgency")]


# ------------------------------------------------------------------- data
def test_html_escaped_twice_is_fully_cleaned():
    # Razorpay's Greenhouse board escapes its HTML twice; "span"/"style" leaked
    # into the text and became top "scam words"
    raw = "&amp;lt;p&amp;gt;Hello &amp;lt;span style=&amp;quot;x&amp;quot;&amp;gt;world&amp;lt;/span&amp;gt;"
    assert html_to_text(raw) == "Hello world"
    assert html_to_text("&lt;p&gt;Tom &amp;amp; Jerry&lt;/p&gt;") == "Tom & Jerry"   # escaped HTML holding an entity
    assert html_to_text("Tom &amp; Jerry") == "Tom & Jerry"     # plain text with an entity


def test_clean_maps_emscad_tokens_and_real_contacts_to_the_same_words():
    emscad = scamdata.clean("Mail #EMAIL_0b13a2cfd4718ce252c09b2353d692a73bd32552e922c5db6cad5fb7e9a2c6c3# "
                            "or visit #URL_86fd830a95a64e2b30ceed829e63fd38# call #PHONE_70128aad0c118273b0c2f# now")
    live = scamdata.clean("Mail jobs@acme.in or visit https://acme.in/jobs call +91 98765 43210 now")
    assert emscad == live == "Mail emailtoken or visit urltoken call phonetoken now"


def test_clean_splits_glued_words():
    assert scamdata.clean("strong SQL skillsWe offer") == "strong SQL skills We offer"


def test_from_emscad_merges_text_fields_and_reads_flags():
    row = scamdata.from_emscad({"title": "Clerk", "location": "US, TX", "description": "Do tasks.",
                                "requirements": "Be nice.", "benefits": "Pay.", "salary_range": "10-20",
                                "telecommuting": "1", "has_company_logo": "0", "has_questions": "1",
                                "company_profile": "", "fraudulent": "1"})
    assert row["description"] == "Do tasks. Be nice. Pay."
    assert row["has_salary"] and row["is_remote"] and not row["has_logo"] and row["has_questions"]
    assert row["y"] == 1 and len(row["group"]) == 16


def test_from_job_uses_only_portable_fields():
    row = scamdata.from_job({"title": "Intern", "location": "Pune", "description": "Python work",
                             "salary_min": None, "salary_max": 20000.0, "is_remote": 0})
    assert row["has_salary"] and not row["is_remote"]
    assert len(scamdata.meta_features(row)) == len(scamdata.feature_names(False))


def test_meta_features_match_their_names():
    row = scamdata.synthetic_postings(5)[0]
    assert len(scamdata.meta_features(row, True)) == len(scamdata.feature_names(True))
    assert len(scamdata.feature_names(True)) > len(scamdata.feature_names(False))


def test_group_key_ignores_case_spacing_and_digits():
    a = {"title": "A", "description": "Earn 500 dollars a day from home, no experience needed at all!!"}
    b = {"title": "B", "description": "earn 900 dollars  a DAY from home, no experience needed at all"}
    assert scamdata.group_key(a) == scamdata.group_key(b)


def test_group_split_keeps_duplicates_together_and_stratifies():
    rows = scamdata.synthetic_postings(800)
    train, test = scamdata.group_split(rows, 0.2, seed=42)
    assert len(train) + len(test) == len(rows)
    assert not {r["group"] for r in train} & {r["group"] for r in test}
    rate = sum(r["y"] for r in rows) / len(rows)
    assert abs(sum(r["y"] for r in test) / len(test) - rate) < 0.06
    again, _ = scamdata.group_split(rows, 0.2, seed=42)
    assert [r["group"] for r in again] == [r["group"] for r in train]          # same every run


def test_leak_report_sees_duplicates_in_a_random_split():
    rep = scamdata.leak_report(scamdata.synthetic_postings(600))
    assert rep["groups"] < rep["rows"]
    assert rep["random_split_test_in_train"] > 0.5            # synthetic ads repeat a lot


# ----------------------------------------------------------------- sparse
def _dense(tf, texts):
    D = np.zeros((len(texts), len(tf.vocab)))
    for i, t in enumerate(texts):
        for j, v in tf.transform(t).items():
            D[i, j] = v
    return D


@pytest.mark.parametrize("texts", [
    ["", "scam money now", "real python job", "money money"],        # empty first row
    ["scam money now", "", "real python job", "money money"],        # empty middle row
    ["scam money now", "real python job", "money money", ""],        # empty last row
])
def test_csr_products_match_dense(texts):
    tf = Tfidf(min_df=1).fit(texts)
    X, D = CSR.from_texts(tf, texts), _dense(tf, texts)
    rng = np.random.default_rng(0)
    w, e = rng.normal(size=X.shape[1]), rng.normal(size=X.shape[0])
    assert np.allclose(X.dot(w), D @ w) and np.allclose(X.tdot(e), D.T @ e)


def test_sparse_logreg_separates_words():
    texts = ["earn money from home"] * 20 + ["python sql engineer"] * 80
    y = np.array([1] * 20 + [0] * 80)
    tf = Tfidf(min_df=1).fit(texts)
    m = SparseLogReg(epochs=200).fit(CSR.from_texts(tf, texts), y)
    p = m.predict_proba(CSR.from_texts(tf, ["earn money", "sql engineer"]))
    assert p[0] > 0.8 and p[1] < 0.2


def test_average_precision_by_hand():
    # ranks: pos, neg, pos, neg -> precision at the two positives: 1/1 and 2/3
    assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([1, 1, 0], [0.9, 0.8, 0.1]) == pytest.approx(1.0)
    assert np.isnan(average_precision([0, 0], [0.5, 0.2]))


def test_average_precision_handles_ties_like_sklearn():
    # all tied: one threshold, precision = share of positives
    assert average_precision([1, 0, 0, 0], [0.5] * 4) == pytest.approx(0.25)


def test_thresholds_and_counts():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    s = np.array([.95, .9, .85, .8, .4, .3, .2, .1])
    t90 = threshold_for_precision(y, s, 0.9)
    assert t90 == pytest.approx(0.9)                  # top two are scams; the third is not
    assert at_threshold(y, s, t90) == {"precision": 1.0, "recall": 2 / 3, "f1": 0.8, "flagged": 2}
    assert best_f1_threshold(y, s) == pytest.approx(0.8)   # 3 TP + 1 FP: F1 6/7


# ------------------------------------------------------------- training
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("scam")
    scamtrain.main(["--synthetic", "--out", str(out)])
    return out


def test_training_writes_bundle_and_results(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == set(scamtrain.PORTABLE) | {"ref_gbdt_with_emscad_meta"}
    assert res["best"] in scamtrain.PORTABLE                 # never the non-deployable reference
    for r in res["results"].values():
        assert 0 <= r["pr_auc"] <= 1 and 0 <= r["recall_at_p90"] <= 1
    assert "rung1_pr_auc_random_split" in res["leak"]
    assert set(res["flags"]) == set(redflags.NAMES)
    assert "(deployed)" in (trained / "results.md").read_text(encoding="utf-8")


def test_models_learn_on_synthetic_ads(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    rate = 0.17                                               # share of scams in synthetic data
    assert res["results"]["rung1_tfidf_logreg"]["pr_auc"] > 2 * rate


def test_bundle_pickle_loads_when_trained_as_a_script(tmp_path):
    # `python -m` runs train.py as __main__; the bundle must still name the real module
    done = subprocess.run([sys.executable, "-m", "jobfit.ml.scam.train", "--synthetic",
                           "--no-leak-check", "--out", str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    bundle = scamscore.load_bundle(tmp_path / "scam_bundle.pkl")
    assert type(bundle["models"]["rung1_tfidf_logreg"]).__module__ == "jobfit.ml.scam.train"


# --------------------------------------------------------------- scoring
SCAM_AD = ("Earn $500 per day from the comfort of your home! Data entry work, no experience "
           "required. Contact us on WhatsApp. Small registration fee of $50.")
REAL_AD = ("We are a software company looking for a data analyst to join our engineering team. "
           "Requirements: python and sql. Benefits: health insurance, paid leave.")


def _jobs():
    return [Job("lever:x", "1", "Data Entry Operator", "QuickCash", "https://a/1",
                description=SCAM_AD, location="Pune, India"),
            Job("greenhouse:y", "2", "Data Analyst", "Acme", "https://b/2",
                description=REAL_AD, location="Bengaluru, India")]


@pytest.mark.parametrize("model", list(scamtrain.PORTABLE))
def test_score_jobs_ranks_the_scam_higher(trained, model):
    bundle = scamscore.load_bundle(trained / "scam_bundle.pkl")
    db = Database(":memory:")
    db.upsert_jobs(_jobs())
    scored = scamscore.score_jobs(bundle, db.list_jobs(), model)
    by_title = {s["job"]["title"]: s for s in scored}
    scam, real = by_title["Data Entry Operator"], by_title["Data Analyst"]
    assert scam["score"] > real["score"]
    assert "asks you to pay a fee or deposit" in scam["flags"] and real["flags"] == []
    assert scam["terms"] and all(w > 0 for _, w in scam["terms"])
    db.close()


def test_save_scores_upserts(trained):
    bundle = scamscore.load_bundle(trained / "scam_bundle.pkl")
    db = Database(":memory:")
    db.upsert_jobs(_jobs())
    for _ in range(2):                                         # second run updates, no duplicates
        scamscore.save_scores(db, scamscore.score_jobs(bundle, db.list_jobs(), bundle["best"]))
    rows = db.conn.execute("SELECT job_id, flagged, flags FROM scam_scores").fetchall()
    assert len(rows) == 2 and all(isinstance(json.loads(r[2]), list) for r in rows)
    db.close()


def test_score_main_end_to_end(trained, tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "jobs.sqlite3"
    db = Database(db_path)
    db.upsert_jobs(_jobs())
    db.close()
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setattr(scamscore, "load_bundle",
                        lambda: pickle.loads((trained / "scam_bundle.pkl").read_bytes()))
    scamscore.main(["--top", "5"])
    out = capsys.readouterr().out
    assert "Saved 2 scores" in out and "rule : asks you to pay a fee" in out
    assert out.index("Data Entry Operator") < out.index("Data Analyst")       # rules first