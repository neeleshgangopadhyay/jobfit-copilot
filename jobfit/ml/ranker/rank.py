"""The ranked feed: every job in one list, ordered for you.

    python -m jobfit.ml.ranker.rank                # top 20, India, entry level
    python -m jobfit.ml.ranker.rank --top 40 --all --any-level
    python -m jobfit.ml.ranker.rank --show-marked  # also jobs you skipped or applied to
    python -m jobfit.ml.ranker.rank --tech-only    # only AI/ML, data and software roles

Needs the fit scores (python -m jobfit.ml.fit.score, best: --model
rung3_bi_encoder in Ubuntu) and, if available, the scam scores
(python -m jobfit.ml.scam.score). Then mark jobs by their number:

    python -m jobfit.ml.ranker.feedback save 2 5
    python -m jobfit.ml.ranker.feedback skip 1 3
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np

from ... import config
from ...core.db import Database
from ...core.profile import load_profile, read_resume_text
from ..fit.score import in_india, one_copy_per_group
from . import blend as B
from . import store
from .features import (FEATURES, FIT_MODELS, entry_ok, is_technical, job_features, load_scores,
                       near_dup_key)
from .model import LearnedRanker, blend, prior_score, scam_multiplier, vector, weights
from .skillgap import SOFT, skill_gaps


def rank_jobs(jobs: list[dict], profile, fit: dict, scam: dict, marks: list[dict],
              today: date | None = None, blend_model: "B.Blend | None" = None,
              pct: dict | None = None) -> tuple[list[dict], LearnedRanker]:
    """Score every job; returns them best first, plus the learner used.
    With blend_model (learned from your relevance grades, see blend.py) the
    prior is its probability instead of the priority-slider sum."""
    today = today or date.today()
    w = weights(profile.priorities)
    learner = LearnedRanker()
    if marks:
        learner.fit(np.array([m["x"] for m in marks]),
                    np.array([int(m["action"] in ("save", "applied")) for m in marks]))
    rows = []
    for job in jobs:
        feats = job_features(job, fit, profile, today)
        s = scam.get(job["id"], (0.0, False, "[]"))
        rules = json.loads(s[2] or "[]")
        flagged = s[1] or bool(rules)
        if blend_model is not None:
            x = B.inputs(job, feats, pct or {})
            row = [x[k] for k in B.INPUTS]
            prior = float(blend_model.proba([row])[0]) * scam_multiplier(s[0], flagged)
            parts = blend_model.parts(row)
            feats = feats | x                          # "fit" stays the best model's percentile (cards, sort)
        else:
            prior, parts = prior_score(feats, w, s[0], flagged=flagged)
        rows.append({"job": job, "feats": feats, "parts": parts, "prior": prior,
                     "x": vector(feats, s[0]), "scam": s[0], "scam_flagged": s[1],
                     "scam_flags": rules, "fit": fit.get(job["id"])})
    if rows:
        final = blend(np.array([r["prior"] for r in rows]), learner, np.array([r["x"] for r in rows]))
        for r, v in zip(rows, final):
            r["score"] = float(v)
    rows.sort(key=lambda r: -r["score"])
    return rows, learner


def drop_near_duplicates(rows: list[dict]) -> list[dict]:
    """Keep the best-ranked copy of each (company, title); note where else it is."""
    seen: dict[tuple, dict] = {}
    out = []
    for r in rows:
        key = near_dup_key(r["job"])
        if key in seen:
            raw = r["job"].get("raw") or {}
            if raw.get("news_site"):                    # the same drive on another news site
                seen[key].setdefault("also_via", []).append((raw["news_site"], raw.get("via") or ""))
            else:
                seen[key].setdefault("also_in", []).append(r["job"].get("location") or "")
            continue
        seen[key] = r
        out.append(r)
    return out


def feed(db: Database, profile, india_only: bool = True, any_level: bool = False,
         show_marked: bool = False, tech_only: bool = False,
         use_blend: bool = True) -> tuple[list[dict], LearnedRanker, dict]:
    """use_blend: rank with the blend learned from your grades when it exists
    (python -m jobfit.ml.ranker.relevance --learn); False = priority sliders."""
    fit, scam, counts = load_scores(db)
    blend_model = B.load() if use_blend else None
    pct = B.percentile_maps(db) if blend_model is not None else None
    marks = store.marks(db)
    mark_of = {m["job_id"]: m["action"] for m in marks}
    exp = profile.experience_years or 0.0
    jobs = [j for j in db.list_jobs(limit=1_000_000)
            if not profile.is_blocked(j.get("company") or "")
            and (not india_only or in_india(j, profile.cities))
            and (any_level or entry_ok(j, exp))
            and (show_marked or mark_of.get(j["id"]) not in ("skip", "applied"))
            and (not tech_only or is_technical(j.get("title", "")))]
    rows, learner = rank_jobs(jobs, profile, fit, scam, marks, blend_model=blend_model, pct=pct)
    for r in rows:
        r["mark"] = mark_of.get(r["job"]["id"])
    rows = drop_near_duplicates(one_copy_per_group(db, rows))
    info = {"counts": counts, "jobs": len(jobs), "marks": len(marks),
            "no_fit": sum(1 for j in jobs if j["id"] not in fit),
            "blend": "learned from your grades" if blend_model is not None else "priority sliders"}
    return rows, learner, info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Your ranked job feed.")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="every location, not only India")
    ap.add_argument("--any-level", action="store_true", help="also senior roles")
    ap.add_argument("--show-marked", action="store_true", help="also jobs you skipped or applied to")
    ap.add_argument("--tech-only", action="store_true",
                    help="only technical roles (AI/ML, data, software); hides sales, HR, design...")
    args = ap.parse_args(argv)

    profile_path = config.CONFIG_DIR / "profile.json"
    if not profile_path.exists():
        raise SystemExit(f"{profile_path} not found: the ranker needs your priorities and cities.")
    profile = load_profile(profile_path)
    db = Database(config.DB_PATH)
    rows, learner, info = feed(db, profile, not args.all, args.any_level, args.show_marked,
                              args.tech_only)
    store.save_ranking(db, rows)

    w = weights(profile.priorities)
    best = next((m for m in FIT_MODELS if m in info["counts"]), None)
    print(f"Ranked {len(rows)} jobs (of {info['jobs']} after filters). Fit from {best or 'nothing yet'}; "
          + (f"score {info['blend']}" if info["blend"] != "priority sliders"
             else "weights " + ", ".join(f"{f} {w[f]:.2f}" for f in FEATURES)))
    if info["no_fit"]:
        print(f"  note: {info['no_fit']} jobs have no fit score yet (counted as a low fit, 0.25). "
              "Rerun python -m jobfit.ml.fit.score after each collect.")
    if learner.share:
        print(f"  learning from your {learner.n} marks: the model has {learner.share:.0%} of the say; "
              f"it learned {learner.weights()}")
    else:
        print(f"  {info['marks']} marks so far: ranking by your priorities only "
              "(the model starts after 5 saves/applied and 5 skips)")
    print()
    for i, r in enumerate(rows[:args.top], 1):
        j = r["job"]
        star = {"save": " *saved*", "applied": " (applied)", "skip": " (skipped)"}.get(r.get("mark"), "")
        print(f"{i:>3}. {r['score']:.2f}  {j['title'][:60]}  |  {j['company'][:24]}  |  {j['location'][:28]}{star}")
        why = "  ".join(f"{f} {r['feats'][f]:.2f}" for f in FEATURES)
        if not r["fit"]:
            why += "  (fit not scored yet)"
        scam = f"  scam {r['scam']:.0%}" if r["scam"] >= 0.3 or r["scam_flags"] else ""
        print(f"       {why}{scam}")
        if r["fit"]:
            matched = json.loads(r["fit"][2] or "[]")
            missing = [m for m in json.loads(r["fit"][3] or "[]") if m not in SOFT]
            if matched:
                print(f"       you have: {', '.join(matched[:6])}")
            if missing:
                print(f"       missing : {', '.join(missing[:6])}")
        for flag in r["scam_flags"]:
            print(f"       warning : {flag}")
        if r.get("also_in"):
            print(f"       also in : {' / '.join(sorted(set(r['also_in'])))[:80]}")
        print(f"       {j['url']}")

    try:
        resume = read_resume_text(profile, config.PROJECT_ROOT)
    except (FileNotFoundError, RuntimeError):
        resume = ""
    if resume:
        # your best FIT matches, not the best final scores: salary or a short
        # commute should not decide which skills you are told to learn
        top = [r["job"] for r in sorted((r for r in rows if r["fit"]), key=lambda r: -r["feats"]["fit"])[:50]]
        gaps = skill_gaps(resume, top)
        if gaps:
            print(f"\nSkill gaps in your {len(top)} best-fitting jobs (asked for, not on your resume):")
            for g in gaps:
                print(f"  {g['skill']:<22} {g['share']:>5.0%} of jobs  e.g. {', '.join(g['companies'])}")
    print("\nMark jobs by number:  python -m jobfit.ml.ranker.feedback save 2 5   (or skip / applied / clear)")
    db.close()


if __name__ == "__main__":
    main()