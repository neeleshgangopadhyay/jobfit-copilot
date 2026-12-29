"""Score every stored job against your resume and show the best matches.

    python -m jobfit.ml.fit.score                  # top 20 in India (+ your cities)
    python -m jobfit.ml.fit.score --top 50 --all   # every location
    python -m jobfit.ml.fit.score --model rung1_logreg
    python -m jobfit.ml.fit.score --model rung4_cross_encoder   # Day 4 models: Ubuntu/WSL only

Scores are saved in the `fit_scores` table (one row per job and model), which
the ranker (Day 6) and the dashboard (Day 7) read. The table lives with the ML
code that fills it, so the collector's storage (core/db.py) is unchanged.

Read the scores as "how this job compares with the others for you", not as an
absolute promise: the model learned from a public dataset of many professions,
and your ML resume is a different domain. That is also why the hand-made
features (skills, experience, degree) carry most of the weight: they transfer.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

from ... import config
from ...core.db import Database
from ...core.profile import Profile, load_profile, read_resume_text, read_text_any
from ...core.schema import utc_now_iso
from .skills import extract_skills
from .train import BUNDLE

# Day 4 transformer models: name -> kind in deep.py. They need PyTorch, which
# is imported only when one of these is chosen, so Windows keeps working.
DEEP_MODELS = {"rung3_bi_encoder": "bi", "rung4_cross_encoder": "cross"}

FIT_SCORES_SQL = """
CREATE TABLE IF NOT EXISTS fit_scores (
    job_id    TEXT NOT NULL REFERENCES jobs (id),
    model     TEXT NOT NULL,
    score     REAL NOT NULL,        -- probability of Fit, 0..1
    matched   TEXT NOT NULL,        -- JSON list of skills in both
    missing   TEXT NOT NULL,        -- JSON list of skills the job wants that you don't list
    reasons   TEXT NOT NULL,        -- JSON list of [feature, Shapley value, feature value]; filled for shown jobs
    scored_at TEXT NOT NULL,
    PRIMARY KEY (job_id, model)
);
"""

INDIA_WORDS = (
    "india", "bengaluru", "bangalore", "delhi", "gurugram", "gurgaon", "noida",
    "hyderabad", "pune", "mumbai", "chennai", "kolkata", "bhopal", "ahmedabad",
    "jaipur", "indore", "kochi", "chandigarh", "thiruvananthapuram", "coimbatore",
)

READABLE = {
    "cos_word": "text similarity", "cos_head": "your summary vs the job",
    "skills_matched": "skills matched", "skills_missing": "skills missing",
    "skill_coverage": "share of required skills you have", "skill_jaccard": "skill overlap",
    "skills_jd": "skills the job asks for", "skills_resume": "skills on your resume",
    "jd_names_skills": "job names skills", "exp_required": "experience asked",
    "exp_have": "your experience", "exp_gap": "experience gap",
    "edu_required": "degree asked", "edu_have": "your degree", "edu_gap": "degree gap",
    "log_len_resume": "resume length (log)", "log_len_jd": "job text length (log)",
}


# Title words that mark a role above entry level, and words that mark one at it.
SENIOR = re.compile(r"\b(senior|sr|staff|principal|lead|leader|director|head|manager|mgr|"
                    r"vp|vice president|chief|architect|executive|expert|specialist)\b", re.I)
ENTRY = re.compile(r"\b(intern|internship|trainee|apprentice|graduate|new grad|fresher|"
                   r"junior|jr|entry|campus|student|jrf|research fellow)\b", re.I)


def is_entry_level(title: str) -> bool:
    """True for intern/trainee/junior titles, and for plain titles with no
    seniority word ("Software Engineer", "Data Scientist"). False for Senior,
    Staff, Director, Manager... An entry word wins: "Senior Manager Intern"
    is still an internship."""
    return bool(ENTRY.search(title)) or not SENIOR.search(title)


def job_text(job: dict) -> str:
    """What the model reads for a job: title first, like the training JDs."""
    return f"{job['title']}. {job['company']}. {job['location']}.\n{job['description']}"


def in_india(job: dict, extra_cities: list[str]) -> bool:
    loc = (job.get("location") or "").lower()
    words = INDIA_WORDS + tuple(c.lower() for c in extra_cities)
    return any(w in loc for w in words)


def load_bundle(path: Path = BUNDLE) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python -m jobfit.ml.fit.train")
    # a pickle can run code when loaded: only ever load one you created yourself
    with open(path, "rb") as f:
        return pickle.load(f)


def features(bundle: dict, resume: str, texts: list[str], exp_years: float | None = None):
    """Model inputs for one resume against many jobs. When the profile states
    the years of experience, it replaces the parser's guess, and the gap is
    recomputed the same way features.py computes it (0 when the job states none)."""
    H, W = bundle["builder"].both([resume] * len(texts), texts)
    if exp_years is not None:
        names = bundle["feature_names"]
        req, have, gap = (names.index(n) for n in ("exp_required", "exp_have", "exp_gap"))
        H[:, have] = exp_years
        H[:, gap] = np.where(H[:, req] > 0, H[:, req] - exp_years, 0.0)
    return H, W


def score_jobs(bundle: dict, resume: str, jobs: list[dict], model_name: str | None = None,
               batch: int = 500, exp_years: float | None = None) -> list[dict]:
    """Score jobs; returns one dict per job with score and skills. Reasons are
    added later by `explain`, only for the jobs that get shown: sampled
    Shapley values cost a few thousand model calls per job."""
    name = model_name or bundle["best"]
    if name not in bundle["models"]:
        raise ValueError(f"unknown model {name!r}; have {sorted(bundle['models'])}")
    model, fb = bundle["models"][name], bundle["builder"]
    out = []
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        texts = [job_text(j) for j in chunk]
        H, W = features(bundle, resume, texts, exp_years)
        p = model.proba(H, W)
        for i, job in enumerate(chunk):
            matched, missing = fb.skill_report(resume, texts[i])
            out.append({"job": job, "score": float(p[i]), "matched": matched,
                        "missing": missing, "reasons": [], "model": name})
    return out


def score_jobs_deep(scorer, resume: str, jobs: list[dict]) -> list[dict]:
    """Same output as score_jobs, from a Day 4 transformer. Matched/missing
    skills come from the same skill vocabulary; there are no Shapley reasons
    (the model reads raw text, not the 17 hand-made features)."""
    texts = [job_text(j) for j in jobs]
    p = scorer.score(resume, texts)
    have = extract_skills(resume)
    out = []
    for job, text, score in zip(jobs, texts, p):
        want = extract_skills(text)
        out.append({"job": job, "score": float(score), "matched": sorted(have & want),
                    "missing": sorted(want - have), "reasons": [], "model": scorer.name})
    return out


def explain(bundle: dict, resume: str, items: list[dict], exp_years: float | None = None) -> None:
    """Fill `reasons` with the 3 features that moved each job's score most,
    either way. Needs a model with a `shap` method (rung 2); others are left
    without reasons."""
    if not items or bundle is None or items[0]["model"] not in bundle["models"]:
        return
    model = bundle["models"][items[0]["model"]]
    if not hasattr(model, "shap"):
        return
    names = bundle["feature_names"]
    H, _ = features(bundle, resume, [job_text(s["job"]) for s in items], exp_years)
    contrib = model.shap(H)
    for i, s in enumerate(items):
        top = np.argsort(-np.abs(contrib[i][:-1]))[:3]
        s["reasons"] = [[names[k], round(float(contrib[i][k]), 3), round(float(H[i][k]), 2)]
                        for k in top]


def save_scores(db: Database, scored: list[dict]) -> None:
    db.conn.executescript(FIT_SCORES_SQL)
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO fit_scores (job_id, model, score, matched, missing, reasons, scored_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (job_id, model) DO UPDATE SET "
            "score = excluded.score, matched = excluded.matched, missing = excluded.missing, "
            "reasons = excluded.reasons, scored_at = excluded.scored_at",
            [(s["job"]["id"], s["model"], s["score"], json.dumps(s["matched"]),
              json.dumps(s["missing"]), json.dumps(s["reasons"]), now) for s in scored],
        )


def one_copy_per_group(db: Database, scored: list[dict]) -> list[dict]:
    """The same job on three portals should appear once: keep the best-scored copy."""
    group = {r[0]: r[1] for r in db.conn.execute("SELECT job_id, group_id FROM job_groups")}
    seen, out = set(), []
    for s in sorted(scored, key=lambda s: -s["score"]):
        g = group.get(s["job"]["id"], s["job"]["id"])
        if g not in seen:
            seen.add(g)
            out.append(s)
    return out


def why(reasons: list) -> str:
    """'skills matched 5 (+), experience gap 3 (-)': the feature, its value for
    this job, and whether it pushed the score up (+) or down (-)."""
    return ", ".join(f"{READABLE.get(n, n)} {value:g} ({'+' if v > 0 else '-'})"
                     for n, v, value in reasons)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Score stored jobs against your resume.")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="show every location, not only India")
    ap.add_argument("--model", default=None, help="model name (default: best on validation)")
    ap.add_argument("--resume", default=None, help="resume file (.txt or .pdf); default from profile")
    ap.add_argument("--any-level", action="store_true",
                    help="also show Senior/Staff/Director/Manager roles (hidden for internship profiles)")
    args = ap.parse_args(argv)

    profile_path = config.CONFIG_DIR / "profile.json"
    profile = load_profile(profile_path) if profile_path.exists() else None
    if args.resume:
        resume_profile = Profile(name="", resume_path=args.resume, keywords=[], cities=[])
        resume = read_resume_text(resume_profile, config.PROJECT_ROOT)
    elif profile:
        resume = read_resume_text(profile, config.PROJECT_ROOT)
    else:
        resume = read_text_any(config.DATA_DIR / "resume.txt")
    if len(resume.strip()) < 200:
        raise SystemExit("Your resume text looks empty or very short. Check data\\resume.txt.")

    db = Database(config.DB_PATH)
    jobs = db.list_jobs(limit=1_000_000)
    exp_years = profile.experience_years if profile else None
    if args.model in DEEP_MODELS:
        from .deep import DeepScorer          # needs PyTorch: Ubuntu/WSL
        bundle = None
        scorer = DeepScorer(DEEP_MODELS[args.model])
        print(f"Scoring {len(jobs)} jobs with {args.model} on {scorer.dev.type} ...")
        scored = score_jobs_deep(scorer, resume, jobs)
    else:
        bundle = load_bundle()
        if bundle.get("synthetic"):
            print("WARNING: these models were trained on SYNTHETIC data. Run "
                  "python -m jobfit.ml.fit.train for real ones.\n")
        print(f"Scoring {len(jobs)} jobs with {args.model or bundle['best']} "
              f"(experience: {'from resume (guess)' if exp_years is None else f'{exp_years:g} years, from profile'}) ...")
        scored = score_jobs(bundle, resume, jobs, args.model, exp_years=exp_years)

    cities = profile.cities if profile else []
    shown = one_copy_per_group(db, scored)
    where = "jobs"
    if not args.all:
        shown = [s for s in shown if in_india(s["job"], cities)]
        where = "jobs in India / your cities"
    entry_only = bool(profile and "internship" in profile.job_types) and not args.any_level
    if entry_only:
        shown = [s for s in shown if is_entry_level(s["job"]["title"])]
        where += ", entry level"
    explain(bundle, resume, shown[:args.top], exp_years)
    save_scores(db, scored)            # after explain, so shown jobs keep their reasons
    print(f"Saved {len(scored)} scores. Showing top {min(args.top, len(shown))} of "
          f"{len(shown)} {where}:\n")
    for rank, s in enumerate(shown[:args.top], 1):
        j = s["job"]
        print(f"{rank:>3}. {s['score']:.0%}  {j['title'][:60]}  |  {j['company'][:22]}  |  "
              f"{j['location'][:30]}")
        if s["matched"]:
            print(f"       you have: {', '.join(s['matched'][:8])}")
        if s["missing"]:
            print(f"       missing : {', '.join(s['missing'][:6])}")
        if s["reasons"]:
            print(f"       why     : {why(s['reasons'])}")
        print(f"       {j['url']}")
    scores = np.array([s["score"] for s in scored])
    if len(scores):
        print(f"\nScore spread over all jobs: median {np.median(scores):.0%}, "
              f"90th percentile {np.percentile(scores, 90):.0%}, max {scores.max():.0%}")
    db.close()


if __name__ == "__main__":
    main()