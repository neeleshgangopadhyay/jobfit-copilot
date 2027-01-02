"""Does the ranking work on MY real jobs? Label ~100 of them, then measure.

    python -m jobfit.ml.ranker.relevance                # label (blind, keyboard)
    python -m jobfit.ml.ranker.relevance --eval         # Precision@10, NDCG@10, AUC per method
    python -m jobfit.ml.ranker.relevance --learn        # learn "Best for me" from the grades (blend.py)
    python -m jobfit.ml.ranker.relevance --export data\\labels\\relevance_export.csv

Why this exists: every number so far (fit macro-F1 0.679, AUC 0.767) comes
from a public dataset of someone else's resumes and jobs. It says nothing
about whether the feed puts the right jobs first for this resume. Only your
own judgement of real collected jobs can answer that.

How the jobs to label are chosen (pooling, as in search-engine evaluation):
the top jobs of EVERY method being compared (the dashboard's "Best for me",
each fit model, newest first) plus a random sample of the rest, shuffled.
If we labelled only the dashboard's top jobs, every other method would be
judged on the dashboard's picks and could never look better; the random part
estimates how many good jobs all methods miss. The pool is saved once
(data/labels/relevance_pool.json), so later sessions label the same jobs.

Labelling is BLIND: no score, no rank, no model name is shown, only what a
job seeker sees in a posting, so the labels cannot copy the model.

Grades:  2 = I would apply   1 = maybe / worth a look   0 = not for me

Metrics (data/eval/relevance.md): every method ranks the SAME labelled jobs
(a "condensed list": unlabelled jobs are left out, not counted as bad), then
  Precision@10  share of the first 10 that you graded 1 or 2
  NDCG@10       2 counts more than 1, and higher places count more
  AUC           chance a random "apply/maybe" job is ranked above a random
                "not for me" one (uses every label, so it is less noisy)
with 95% bootstrap intervals (jobs resampled 1,000 times). With ~100 labels
the intervals are wide; the report says so instead of hiding it.

Two views: all graded jobs, and only the jobs still OPEN (closing date not
passed, the post not saying it closed). The dashboard hides closed drives,
so the open view is the one that describes what you see; closed drives you
graded 0 for being closed would otherwise count against every fit model.

--learn fits the "Best for me" score on the open graded jobs (blend.py) and
reports it with cross-validation: each job is scored by a model trained
without its grade, so the numbers are not flattered by memorising. Two
versions are reported, free weights and preferences >= 0 (see blend.py for
why only the second may be deployed), so the table shows what the
constraint costs.

What gets deployed is decided by the evidence, between two candidates:
the constrained blend and the TF-IDF fit alone (the best single input on
the 2 Jan 2027 grades: Precision@10 1.00, AUC 0.81 against 0.80 / 0.76 for
the constrained blend). The one with the higher NDCG@10 wins, then the
higher AUC; on a tie the simpler TF-IDF wins. It is deployed only if it also
beats the priority sliders.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
import webbrowser
from datetime import date
from pathlib import Path

import numpy as np

from ... import config
from ...core.db import Database
from ...core.details import facts
from ...core.profile import load_profile
from ...sources.news import clean_post_text, post_closed
from . import blend as B
from . import rank as R
from .features import FIT_MODELS, is_technical
from .model import ndcg_at_k

LABEL_FILE = config.DATA_DIR / "labels" / "relevance.csv"
POOL_FILE = config.DATA_DIR / "labels" / "relevance_pool.json"
REPORT_DIR = config.DATA_DIR / "eval"
FIELDS = ["job_id", "grade", "title", "company", "source", "labelled_at"]
GRADES = {"2": "I would apply", "1": "maybe / worth a look", "0": "not for me"}
K = 10
LEARNED = "Learned blend, preferences >= 0 (5-fold CV, 10 repeats)"
TFIDF = "TF-IDF fit alone (no training)"


# ------------------------------------------------------------ candidates
def candidates(db: Database, profile) -> list[dict]:
    """The jobs the feed can show: India / your cities, entry level, one copy
    per duplicate group, marked jobs included. The technical-role filter is
    NOT applied here: it is one of the things being measured. Ranked with
    the priority sliders (use_blend=False): the learned blend is trained on
    these very grades, so judging it here would flatter it (--learn reports
    it with cross-validation instead)."""
    rows, _, _ = R.feed(db, profile, india_only=True, any_level=False, show_marked=True, tech_only=False,
                        use_blend=False)
    return rows


def is_open(job: dict, today: date | None = None) -> bool:
    """What the dashboard shows: closing date not passed, and the post does
    not say the drive is closed (same checks as app/data.py)."""
    f = facts(job, today)
    if f["days_left"] is not None and f["days_left"] < 0:
        return False
    raw = job.get("raw") or {}
    return not (raw.get("closed") or post_closed(f"{job.get('description') or ''}\n{job.get('location') or ''}"))


def model_scores(db: Database) -> dict[str, dict[str, float]]:
    """Raw fit score of every model that scored jobs: {model: {job_id: score}}."""
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    out: dict[str, dict[str, float]] = {}
    if "fit_scores" in tables:
        for job_id, model, score in db.conn.execute("SELECT job_id, model, score FROM fit_scores"):
            out.setdefault(model, {})[job_id] = float(score)
    return out


def methods(rows: list[dict], scores: dict[str, dict[str, float]],
            pct: dict[str, dict[str, float]] | None = None) -> dict[str, dict[str, float]]:
    """Every ranking being compared, as {method: {job_id: score}} (higher = first)."""
    out = {
        "Best for me (priority sliders)": {r["job"]["id"]: r["score"] for r in rows},
        # the dashboard's default view: non-technical titles go to the bottom
        "Best for me + technical filter": {r["job"]["id"]: r["score"] - (0 if is_technical(r["job"]["title"]) else 10)
                                           for r in rows},
        "Newest first": {r["job"]["id"]: r["feats"]["freshness"] for r in rows},
    }
    for m in sorted(scores, key=lambda m: FIT_MODELS.index(m) if m in FIT_MODELS else 99):
        out[f"Fit only: {m}"] = scores[m]
    if pct and all(pct.get(k) for k in B.FIT_INPUTS):
        out["Fit ensemble (TF-IDF + bi + cross)"] = {
            r["job"]["id"]: B.fit_ensemble(B.inputs(r["job"], r["feats"], pct)) for r in rows}
    return out


# ------------------------------------------------------------------ pool
def build_pool(rows: list[dict], how: dict[str, dict[str, float]], n: int = 100, top_each: int = 15,
               seed: int = 7) -> dict:
    """Top `top_each` jobs of every method, then random jobs up to n, shuffled."""
    ids = [r["job"]["id"] for r in rows]
    chosen: list[str] = []
    from_method: dict[str, int] = {}
    for name, s in how.items():
        if name.startswith("Best for me +"):
            continue                                   # same top as "Best for me" for technical jobs
        top = sorted((i for i in ids if i in s), key=lambda i: -s[i])[:top_each]
        new = [i for i in top if i not in chosen]
        chosen += new
        from_method[name] = len(new)
    rng = random.Random(seed)
    rest = [i for i in ids if i not in chosen]
    extra = rng.sample(rest, min(len(rest), max(0, n - len(chosen))))
    chosen += extra
    rng.shuffle(chosen)                                # blind: the order says nothing
    return {"created": time.strftime("%Y-%m-%d %H:%M"), "job_ids": chosen,
            "from_method_top": from_method, "random": len(extra), "candidates": len(ids)}


def load_pool(path: Path | None = None) -> dict | None:
    path = path or POOL_FILE              # looked up at call time (tests point it elsewhere)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_pool(pool: dict, path: Path | None = None) -> None:
    path = path or POOL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pool, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- labels
def load_labels(path: Path | None = None) -> list[dict]:
    path = path or LABEL_FILE
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("grade", "") in GRADES]


def save_labels(rows: list[dict], path: Path | None = None) -> None:
    """Written to a temporary file first, so a crash never leaves half a file."""
    path = path or LABEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(path)


MENU = "  2 I would apply   1 maybe   0 not for me   o open the posting   s skip   b back   q quit"


def card(job: dict) -> list[str]:
    """What a job seeker sees: no score, no rank, no model name."""
    f = facts(job)
    lines = [f"  {job['title'][:110]}",
             f"  {job['company'][:60]}  |  {job.get('location') or ''}  |  {f['portal']}"]
    info = [f"{k}: {f[v]}" for k, v in (("pay", "pay"), ("experience", "experience"),
                                        ("qualification", "qualification"), ("posted", "posted_label"))
            if f[v] and f[v] != "Not stated"]
    if f["apply_by"]:
        info.append(f"apply by: {f['apply_by']}")
    if info:
        lines.append("  " + "  ·  ".join(info))
    text = job.get("description") or ""
    if (job.get("source") or "").startswith("news:"):      # the news site's bylines and promos out
        text = clean_post_text(text, (job.get("raw") or {}).get("post_title") or "")
    text = " ".join(text.split())
    lines.append(f"  {text[:420] + ('…' if len(text) > 420 else '')}" if text
                 else "  (no description: press o to read the posting)")
    return lines


def label_session(jobs: list[dict], labels: list[dict], ask=input, show=print,
                  path: Path | None = None, open_url=webbrowser.open) -> list[dict]:
    """Ask a grade for every pooled job not graded yet; save after each answer."""
    done = {r["job_id"] for r in labels}
    todo = [j for j in jobs if j["id"] not in done]
    show(f"{len(labels)} graded already, {len(todo)} to go.")
    show("Grade each job for YOU, as if it were in your feed today. "
         "Look at the role and the requirements, not at the company name.")
    i, history = 0, []
    while i < len(todo):
        j = todo[i]
        show(f"\n[{len(labels) + 1}/{len(labels) + len(todo) - i}]")
        for line in card(j):
            show(line)
        show(MENU)
        a = ask("> ").strip().lower()
        if a == "q":
            break
        if a == "s":
            i += 1
            continue
        if a == "o":
            open_url(j["url"])
            continue
        if a == "b":
            if history:
                i = history.pop()
                labels = [r for r in labels if r["job_id"] != todo[i]["id"]]
                save_labels(labels, path)
            continue
        if a not in GRADES:
            show("  type 2, 1, 0, o, s, b or q")
            continue
        labels.append({"job_id": j["id"], "grade": a, "title": j["title"], "company": j["company"],
                       "source": j["source"], "labelled_at": time.strftime("%Y-%m-%d %H:%M")})
        save_labels(labels, path)
        history.append(i)
        i += 1
    counts = {g: sum(r["grade"] == g for r in labels) for g in GRADES}
    show(f"\nSaved {len(labels)} grades to {path or LABEL_FILE}: "
         + ", ".join(f"{GRADES[g]} {c}" for g, c in counts.items()))
    return labels


# ------------------------------------------------------------ evaluation
def precision_at_k(grades: list[int], k: int = K) -> float:
    top = grades[:k]
    return sum(g >= 1 for g in top) / len(top) if top else float("nan")


def auc(scores: list[float], grades: list[int]) -> float:
    """Probability a relevant (grade >= 1) job outranks a not-relevant one; ties count half."""
    pos = [s for s, g in zip(scores, grades) if g >= 1]
    neg = [s for s, g in zip(scores, grades) if g == 0]
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (len(pos) * len(neg)))


def metrics(scores: list[float], grades: list[int], k: int = K) -> dict:
    # stable sort on -score: equal scores keep the pool's (random) order
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranked = [grades[i] for i in order]
    return {"p_at_k": precision_at_k(ranked, k), "ndcg_at_k": ndcg_at_k(ranked, k), "auc": auc(scores, grades)}


def bootstrap(scores: list[float], grades: list[int], n: int = 1000, seed: int = 0) -> dict:
    """95% interval of each metric when the labelled jobs are resampled."""
    rng = np.random.default_rng(seed)
    s, g = np.array(scores), np.array(grades)
    vals = {"p_at_k": [], "ndcg_at_k": [], "auc": []}
    for _ in range(n):
        idx = rng.integers(0, len(s), len(s))
        m = metrics(list(s[idx]), [int(x) for x in g[idx]])
        for key, v in m.items():
            if v == v:                                   # skip NaN (e.g. no relevant job drawn)
                vals[key].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2
            for k, v in vals.items()}


def random_baseline(grades: list[int], n: int = 1000, seed: int = 0) -> dict:
    """What a random order scores on average (the floor every method must beat)."""
    rng = random.Random(seed)
    res = {"p_at_k": [], "ndcg_at_k": []}
    for _ in range(n):
        g = grades[:]
        rng.shuffle(g)
        res["p_at_k"].append(precision_at_k(g))
        res["ndcg_at_k"].append(ndcg_at_k(g))
    return {k: float(np.nanmean(v)) for k, v in res.items()} | {"auc": 0.5}


def evaluate(how: dict[str, dict[str, float]], labels: list[dict], min_cover: float = 0.9) -> dict:
    """Score every method on the labelled jobs that ALL methods can rank.
    A method that covers fewer than min_cover of the labels (a fit model that
    scored only older jobs) is reported separately instead of shrinking the
    common set for everybody."""
    grade = {r["job_id"]: int(r["grade"]) for r in labels}
    usable = {m: s for m, s in how.items() if sum(j in s for j in grade) >= min_cover * len(grade)}
    skipped = {m: sum(j in s for j in grade) for m, s in how.items() if m not in usable}
    common = [j for j in grade if all(j in s for s in usable.values())]
    g = [grade[j] for j in common]
    table = {}
    for m, s in usable.items():
        sc = [s[j] for j in common]
        table[m] = metrics(sc, g) | {"ci": bootstrap(sc, g)}
    return {"n": len(common), "relevant": sum(x >= 1 for x in g), "apply": sum(x == 2 for x in g),
            "table": table, "random": random_baseline(g) if g else {}, "skipped": skipped, "k": K}


def _fmt(v: float) -> str:
    return "n/a" if v != v else f"{v:.2f}"


def report(res: dict, title: str = "") -> str:
    lines = [f"# {title or 'Ranking on my real jobs'} ({time.strftime('%Y-%m-%d')})", "",
             f"{res['n']} jobs graded by me, blind: {res['apply']} \"would apply\", "
             f"{res['relevant'] - res['apply']} \"maybe\", {res['n'] - res['relevant']} \"not for me\". "
             f"Every method ranks the same {res['n']} jobs; Precision@{res['k']} counts \"apply\" and \"maybe\".",
             "", f"| Method | Precision@{res['k']} | NDCG@{res['k']} | AUC |", "|---|---|---|---|"]
    rows = sorted(res["table"].items(), key=lambda kv: -(kv[1]["ndcg_at_k"] if kv[1]["ndcg_at_k"] == kv[1]["ndcg_at_k"] else -1))
    for m, v in rows:
        ci = v["ci"]
        lines.append(f"| {m} | {_fmt(v['p_at_k'])} ({_fmt(ci['p_at_k'][0])}–{_fmt(ci['p_at_k'][1])}) "
                     f"| {_fmt(v['ndcg_at_k'])} ({_fmt(ci['ndcg_at_k'][0])}–{_fmt(ci['ndcg_at_k'][1])}) "
                     f"| {_fmt(v['auc'])} ({_fmt(ci['auc'][0])}–{_fmt(ci['auc'][1])}) |")
    if res["random"]:
        r = res["random"]
        lines.append(f"| Random order (average) | {_fmt(r['p_at_k'])} | {_fmt(r['ndcg_at_k'])} | 0.50 |")
    lines += ["", "In brackets: 95% bootstrap interval (labelled jobs resampled 1,000 times). "
              "Overlapping intervals mean the difference is not established with this many labels."]
    if res["skipped"]:
        lines += ["", "Not compared (scored too few of the labelled jobs; rescore all jobs with them first): "
                  + ", ".join(f"{m} ({c})" for m, c in res["skipped"].items())]
    return "\n".join(lines) + "\n"


# -------------------------------------------------------- learned blend
def learn(rows: list[dict], pct: dict, labels: list[dict], open_ids: set[str], how: dict) -> tuple[dict, B.Blend]:
    """Cross-validated comparison of the learned blend with the sliders, the
    fit ensemble and each fit model, on the open graded jobs; then the blend
    trained on all of them (what the dashboard would use)."""
    by_id = {r["job"]["id"]: r for r in rows}
    graded = [r for r in labels if r["job_id"] in by_id and r["job_id"] in open_ids]
    ids = [r["job_id"] for r in graded]
    g = np.array([int(r["grade"]) for r in graded])
    X = np.array([[B.inputs(by_id[j]["job"], by_id[j]["feats"], pct)[k] for k in B.INPUTS] for j in ids])
    oof = B.cross_val_scores(X, g, nonneg=B.NONNEG_IDX)
    free = B.cross_val_scores(X, g)
    table = {LEARNED: metrics(list(oof), list(g)) | {"ci": bootstrap(list(oof), list(g))},
             "Learned blend, free weights (CV)": metrics(list(free), list(g)) | {"ci": bootstrap(list(free), list(g))}}
    for m, s in how.items():
        if all(j in s for j in ids):
            sc = [s[j] for j in ids]
            table[m] = metrics(sc, list(g)) | {"ci": bootstrap(sc, list(g))}
    single = {k: auc(list(X[:, i]), list(g)) for i, k in enumerate(B.INPUTS)}
    y, sw = (g >= 1).astype(float), np.where(g == 2, 2.0, 1.0)
    model = B.Blend(nonneg=B.NONNEG_IDX).fit(X, y, sw)
    unconstrained = B.Blend().fit(X, y, sw)
    # candidate 2: TF-IDF fit alone (no training, so its numbers are honest as they are)
    tfidf = metrics(list(X[:, B.INPUTS.index("fit_tfidf")]), list(g))
    table[TFIDF] = tfidf | {"ci": bootstrap(list(X[:, B.INPUTS.index("fit_tfidf")]), list(g))}
    ours, chosen = table[LEARNED], LEARNED
    if (tfidf["ndcg_at_k"], tfidf["auc"]) >= (ours["ndcg_at_k"], ours["auc"]):
        model, chosen = B.Blend.only(X, "fit_tfidf"), TFIDF
    res = {"n": len(ids), "relevant": int((g >= 1).sum()), "apply": int((g == 2).sum()), "table": table,
           "random": random_baseline(list(g)), "skipped": {}, "k": K, "single_auc": single,
           "weights": dict(zip(B.INPUTS, (round(float(v), 3) for v in model.w))),
           "free_weights": dict(zip(B.INPUTS, (round(float(v), 3) for v in unconstrained.w))),
           "chosen": chosen}
    return res, model


def learn_report(res: dict) -> str:
    text = report(res, "Learning \"Best for me\" from my grades (open jobs only)")
    lines = ["", "Each input on its own (AUC; 0.50 = no signal, below 0.50 = points the wrong way):", "",
             "| Input | AUC alone | Weight, deployed (preferences >= 0) | Weight, free |", "|---|---|---|---|"]
    for k in B.INPUTS:
        lines.append(f"| {k}{' (>= 0)' if k in B.NONNEG else ''} | {_fmt(res['single_auc'][k])} | "
                     f"{res['weights'][k]:+.3f} | {res['free_weights'][k]:+.3f} |")
    lines += ["", "A positive weight raises a job, a negative one lowers it (standardised inputs). "
              "The weights come from the models trained on all these jobs; the table above scores "
              "each job with a model that never saw its grade. Salary, location, company and "
              "freshness are kept >= 0: with this few grades a negative weight there reflects "
              "which jobs happened to be graded, not a real dislike of your own cities or of pay."]
    return text + "\n".join(lines) + "\n"


def export(jobs: list[dict], labels: list[dict], path: Path) -> int:
    grade = {r["job_id"]: r["grade"] for r in labels}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["url"])
        w.writeheader()
        for j in jobs:
            w.writerow({"job_id": j["id"], "grade": grade.get(j["id"], ""), "title": j["title"],
                        "company": j["company"], "source": j["source"], "url": j["url"]})
    return len(jobs)


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Grade real jobs and measure the ranking on them.")
    ap.add_argument("--eval", action="store_true", help="compute the metrics from your grades")
    ap.add_argument("--learn", action="store_true",
                    help="learn the Best-for-me score from your grades and use it in the feed if it is better")
    ap.add_argument("--export", metavar="CSV", help="write the pooled jobs and your grades to a CSV")
    ap.add_argument("--n", type=int, default=100, help="jobs in the pool (first run only)")
    ap.add_argument("--new-pool", action="store_true", help="build a new pool (your grades are kept)")
    args = ap.parse_args(argv)

    profile_path = config.CONFIG_DIR / "profile.json"
    if not profile_path.exists():
        raise SystemExit(f"{profile_path} not found: set up your profile first (dashboard → Setup).")
    profile = load_profile(profile_path)
    db = Database(config.DB_PATH)
    try:
        rows = candidates(db, profile)
        pct = B.percentile_maps(db)
        how = methods(rows, model_scores(db), pct)
        pool = None if args.new_pool else load_pool()
        if pool is None:
            pool = build_pool(rows, how, n=args.n)
            save_pool(pool)
            print(f"New pool of {len(pool['job_ids'])} jobs from {pool['candidates']} candidates: "
                  + ", ".join(f"top of {m} {c}" for m, c in pool["from_method_top"].items())
                  + f", random {pool['random']}. Saved to {POOL_FILE}")
        by_id = {j["id"]: j for j in db.list_jobs(limit=1_000_000)}
        jobs = [by_id[i] for i in pool["job_ids"] if i in by_id]
        labels = load_labels()
        if args.export:
            print(f"Wrote {export(jobs, labels, Path(args.export))} jobs to {args.export}")
            return
        if (args.eval or args.learn) and len(labels) < 20:
            raise SystemExit(f"Only {len(labels)} grades: grade at least 20 (100 is the plan) first.")
        open_ids = {j["id"] for j in jobs if is_open(j)}
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        if args.eval:
            res = {"all": evaluate(how, labels),
                   "open": evaluate(how, [r for r in labels if r["job_id"] in open_ids])}
            text = (report(res["open"], "Ranking on my real jobs, open jobs only (what the dashboard shows)")
                    + "\n" + report(res["all"], "Ranking on my real jobs, all graded jobs (closed ones included)"))
            (REPORT_DIR / "relevance.md").write_text(text, encoding="utf-8")
            (REPORT_DIR / "relevance.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(text)
            print(f"Saved to {REPORT_DIR / 'relevance.md'} and relevance.json")
            return
        if args.learn:
            res, model = learn(rows, pct, labels, open_ids, how)
            text = learn_report(res)
            t = res["table"]
            ours, sliders = t[res["chosen"]], t["Best for me (priority sliders)"]
            better = ours["auc"] > sliders["auc"] and ours["ndcg_at_k"] >= sliders["ndcg_at_k"]
            text += (f"\nChosen by the evidence: {res['chosen']} (NDCG@10 {ours['ndcg_at_k']:.2f}, "
                     f"AUC {ours['auc']:.2f}; against the constrained blend "
                     f"{t[LEARNED]['ndcg_at_k']:.2f} / {t[LEARNED]['auc']:.2f}).\n")
            if better:
                B.save(model, {"trained": time.strftime("%Y-%m-%d %H:%M"), "n": res["n"], "kind": res["chosen"],
                               "cv_auc": ours["auc"], "cv_ndcg_at_10": ours["ndcg_at_k"]})
                text += (f"DEPLOYED: the feed now ranks with it ({B.BLEND_FILE}). "
                         "Delete that file to go back to the priority sliders.\n")
            else:
                text += "NOT deployed: it did not beat the priority sliders.\n"
            (REPORT_DIR / "blend.md").write_text(text, encoding="utf-8")
            (REPORT_DIR / "blend.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(text)
            print(f"Saved to {REPORT_DIR / 'blend.md'}")
            return
    finally:
        db.close()
    try:
        label_session(jobs, labels)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Everything graded so far is saved.")


if __name__ == "__main__":
    main()