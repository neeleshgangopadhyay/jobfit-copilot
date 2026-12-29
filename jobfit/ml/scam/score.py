"""Flag possibly fake postings among the jobs in your database.

    python -m jobfit.ml.scam.score                 # deployed classical model (Windows is fine)
    python -m jobfit.ml.scam.score --top 30
    python -m jobfit.ml.scam.score --model rung3_distilbert   # Ubuntu/WSL only

Scores go to the `scam_scores` table (one row per job and model) for the
ranker (Day 6) and the dashboard (Day 7).

How to read them: the models learned from US job ads of 2012-2014, and our
feed is mostly Indian ads from 2026 on job boards and company career pages.
So a score is "worth a second look", never a verdict, and nothing is hidden
automatically. The red-flag reasons (fee asked, WhatsApp contact...) are
rules, not learned, and apply in any country.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from ... import config
from ...core.db import Database
from ...core.schema import utc_now_iso
from ..fit.score import in_india, one_copy_per_group
from . import data as scamdata
from . import redflags
from .train import BUNDLE

SCAM_SCORES_SQL = """
CREATE TABLE IF NOT EXISTS scam_scores (
    job_id    TEXT NOT NULL REFERENCES jobs (id),
    model     TEXT NOT NULL,
    score     REAL NOT NULL,        -- probability the ad is fake, 0..1
    flagged   INTEGER NOT NULL,     -- 1 if score >= the model's precision-90% threshold
    flags     TEXT NOT NULL,        -- JSON list of red-flag reasons (rules)
    terms     TEXT NOT NULL,        -- JSON list of [word, weight] pushing towards "fake"
    scored_at TEXT NOT NULL,
    PRIMARY KEY (job_id, model)
);
"""
DEEP_MODELS = ("rung3_distilbert",)


def load_bundle(path: Path = BUNDLE) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python -m jobfit.ml.scam.train")
    with open(path, "rb") as f:          # a pickle can run code: only load your own
        return pickle.load(f)


def predict_bundle(bundle: dict, rows: list[dict], name: str) -> np.ndarray:
    """Probability of 'fake' from one of train.py's portable models."""
    text = bundle["models"]["rung1_tfidf_logreg"]
    if name == "rung1_tfidf_logreg":
        return 1 / (1 + np.exp(-text.logit([scamdata.posting_text(r) for r in rows])))
    meta = np.array([scamdata.meta_features(r) for r in rows]).reshape(len(rows), -1)
    if name == "rung0_redflags_logreg":
        return bundle["models"][name].predict_proba(bundle["scaler"](meta))
    if name == "rung2_gbdt_stack":
        logit = text.logit([scamdata.posting_text(r) for r in rows])
        return bundle["models"][name].predict_proba(np.column_stack([meta, logit]))
    raise SystemExit(f"unknown model {name!r}; choose from {list(bundle['results'])[:3]} "
                     f"or {DEEP_MODELS[0]}")


def score_jobs(bundle: dict | None, jobs: list[dict], name: str, scorer=None) -> list[dict]:
    rows = [scamdata.from_job(j) for j in jobs]
    if scorer is not None:
        probs, thr = scorer.score(rows), scorer.threshold
    else:
        probs, thr = predict_bundle(bundle, rows, name), bundle["results"][name]["threshold_p90"]
    text = bundle["models"]["rung1_tfidf_logreg"] if bundle else None
    out = []
    for job, row, p in zip(jobs, rows, probs):
        raw = f"{row['title']} {row['description']}"
        out.append({"job": job, "model": name, "score": float(p), "flagged": bool(p >= thr),
                    "flags": redflags.reasons(raw),
                    "terms": text.top_terms(scamdata.posting_text(row)) if text else []})
    return out


def save_scores(db: Database, scored: list[dict]) -> None:
    db.conn.executescript(SCAM_SCORES_SQL)
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO scam_scores (job_id, model, score, flagged, flags, terms, scored_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (job_id, model) DO UPDATE SET "
            "score = excluded.score, flagged = excluded.flagged, flags = excluded.flags, "
            "terms = excluded.terms, scored_at = excluded.scored_at",
            [(s["job"]["id"], s["model"], s["score"], int(s["flagged"]), json.dumps(s["flags"]),
              json.dumps(s["terms"]), now) for s in scored])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Flag possibly fake job postings.")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="every location, not only India")
    ap.add_argument("--model", default=None, help="model name (default: the deployed one)")
    args = ap.parse_args(argv)

    db = Database(config.DB_PATH)
    jobs = db.list_jobs(limit=1_000_000)
    scorer = None
    if args.model in DEEP_MODELS:
        from .deep import DeepScamScorer        # needs PyTorch: Ubuntu/WSL
        scorer = DeepScamScorer()
        bundle = load_bundle() if BUNDLE.exists() else None    # only for the word reasons
        name = args.model
    else:
        bundle = load_bundle()
        name = args.model or bundle["best"]
        if bundle.get("synthetic"):
            print("WARNING: trained on SYNTHETIC data. Run python -m jobfit.ml.scam.train first.\n")
    print(f"Checking {len(jobs)} jobs with {name} ...")
    scored = score_jobs(bundle, jobs, name, scorer)
    save_scores(db, scored)

    shown = one_copy_per_group(db, scored)
    where = "jobs"
    if not args.all:
        shown = [s for s in shown if in_india(s["job"], [])]
        where = "jobs in India"
    n_flag = sum(s["flagged"] for s in shown)
    n_rule = sum(bool(s["flags"]) for s in shown)
    print(f"Saved {len(scored)} scores. Of {len(shown)} {where}: {n_flag} above the "
          f"precision-90% threshold, {n_rule} with at least one red-flag rule.\n")
    # model-flagged first, then jobs that break red-flag rules, then by score
    shown.sort(key=lambda s: (-s["flagged"], -len(s["flags"]), -s["score"]))
    for rank, s in enumerate(shown[:args.top], 1):
        j = s["job"]
        mark = "FLAGGED" if s["flagged"] else "       "
        print(f"{rank:>3}. {s['score']:5.1%} {mark}  {j['title'][:55]}  |  {j['company'][:22]}  |  "
              f"{j['location'][:25]}")
        for reason in s["flags"]:
            print(f"       rule : {reason}")
        if s["terms"]:
            print(f"       words: {', '.join(t for t, _ in s['terms'])}")
        print(f"       {j['url']}")
    scores = np.array([s["score"] for s in scored])
    if len(scores):
        print(f"\nScore spread: median {np.median(scores):.1%}, 99th percentile "
              f"{np.percentile(scores, 99):.1%}, max {scores.max():.1%}")
    print("A high score means 'check the company before applying', not 'this is a scam'.")
    db.close()


if __name__ == "__main__":
    main()