"""Compare notice classifiers on your labels (Day 5b).

    python -m jobfit.ml.notices.train            # rules vs TF-IDF (Windows is fine)
    python -m jobfit.ml.notices.train --minilm   # + frozen MiniLM (Ubuntu/WSL)
    python -m jobfit.ml.notices.train --synthetic

  rung0  hand-written rules (labels.py), written before labelling
  rung1  TF-IDF words + word pairs -> softmax regression
  rung2  frozen MiniLM sentence embeddings -> softmax regression

Evaluation: repeated stratified group 5-fold cross-validation (model.py).
Saves the TF-IDF model (trained on ALL labels) for classify.py, plus
results.json / results.md / runs.jsonl in data/models/notices/.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np

from ... import config
from . import labels as L
from .model import (EmbeddingClassifier, RuleClassifier, TfidfClassifier, cross_validate,
                    group_key, notice_text)

MODEL_DIR = config.DATA_DIR / "models" / "notices"
BUNDLE = MODEL_DIR / "notice_bundle.pkl"
MIN_LABELS = 30


def synthetic_labels(n: int = 240, seed: int = 0) -> list[dict]:
    """Made-up notices for tests and smoke runs; never reported as a result."""
    rnd = random.Random(seed)
    lab = ["CAIR", "GTRE", "IIT Delhi", "IISc", "NCL", "ISRO SAC"]
    tpl = {
        "internship": ["Paid internship scheme for B.Tech students at {l}",
                       "Summer training for engineering students {l} {y}",
                       "Apprenticeship training {l} batch {y}"],
        "research_post": ["Walk-in interview for JRF at {l} {y}", "Engagement of Junior Research Fellow {l}",
                          "Advertisement for Project Associate-I in {l} project {y}"],
        "entry_job": ["Recruitment of Scientist B at {l} {y}", "Young Professional posts {l}",
                      "Graduate Engineer Trainee recruitment {y}"],
        "senior_or_retired": ["Engagement of retired officers as consultants at {l}",
                              "Faculty positions {l} {y}", "Deputation posts at {l}"],
        "result_update": ["Result of written test {l} {y}", "List of shortlisted candidates {l}",
                          "Corrigendum to advertisement {y}"],
        "other": ["Tender for supply of computers {l}", "Annual report {y}", "Holiday list {y}"],
    }
    rows = []
    for i in range(n):
        c = L.NAMES[i % len(L.NAMES)]
        title = rnd.choice(tpl[c]).format(l=rnd.choice(lab), y=rnd.randint(2020, 2027))
        rows.append({"notice_id": f"syn{i}", "page_name": "synthetic", "title": title,
                     "context": "", "label": c})
    return rows


def results_markdown(results: dict) -> str:
    lines = ["| model | macro-F1 (CV mean +- std) | accuracy | folds |", "|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['macro_f1']:.3f} +- {r['std']:.3f} | {r['accuracy']:.3f} | {r['folds']} |")
    return "\n".join(lines)


def print_details(name: str, r: dict) -> None:
    print(f"\n   {name}: per class (out-of-fold, first repeat)")
    print(f"     {'class':<18} {'n':>4} {'prec':>6} {'rec':>6} {'F1':>6}")
    for c, s in r["per_class"].items():
        print(f"     {c:<18} {s['n']:>4} {s['precision']:>6.2f} {s['recall']:>6.2f} {s['f1']:>6.2f}")
    print("   confusion (rows = your label, columns = predicted):")
    short = [n[:6] for n in L.NAMES]
    print("     " + " " * 18 + " ".join(f"{s:>6}" for s in short))
    for name_, row in zip(L.NAMES, r["confusion"]):
        print(f"     {name_:<18}" + " ".join(f"{v:>6}" for v in row))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train and compare notice classifiers.")
    ap.add_argument("--minilm", action="store_true", help="add frozen MiniLM embeddings (needs PyTorch)")
    ap.add_argument("--minilm-base", default=None, help="local folder of the encoder (tests)")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke run on made-up notices")
    ap.add_argument("--labels", default=str(L.LABEL_FILE))
    ap.add_argument("--out", default=str(MODEL_DIR))
    args = ap.parse_args(argv)
    out = Path(args.out)

    rows = synthetic_labels() if args.synthetic else L.load_labels(Path(args.labels))
    if args.synthetic:
        print("SYNTHETIC notices: a code check only, not a result")
    if len(rows) < MIN_LABELS:
        raise SystemExit(f"Only {len(rows)} labels. Label at least {MIN_LABELS} first: "
                         "python -m jobfit.ml.notices.labels")
    texts = [notice_text(r["title"], r.get("context", ""), r.get("pdf_start", "")) for r in rows]
    y = [L.NAMES.index(r["label"]) for r in rows]
    groups = [group_key(r["title"]) for r in rows]
    counts = {c: y.count(i) for i, c in enumerate(L.NAMES)}
    print(f"== {len(rows)} labelled notices, {len(set(groups))} distinct title groups")
    print("   " + ", ".join(f"{c} {k}" for c, k in counts.items()))
    rare = [c for c, k in counts.items() if 0 < k < 5]
    if rare:
        print(f"   note: fewer than 5 examples of {', '.join(rare)}: their F1 is very noisy")

    makers = {RuleClassifier.name: RuleClassifier, TfidfClassifier.name: TfidfClassifier}
    if args.minilm:
        from .embed import MiniLM                  # PyTorch: Ubuntu/WSL only
        encoder = MiniLM(args.minilm_base) if args.minilm_base else MiniLM()
        makers[EmbeddingClassifier.name] = lambda: EmbeddingClassifier(encoder)
    print("== Repeated stratified group 5-fold cross-validation (3 x 5 folds)")
    results = {}
    for name, make in makers.items():
        t0 = time.time()
        results[name] = cross_validate(make, texts, y, groups)
        r = results[name]
        print(f"   {name:<22} macro-F1 {r['macro_f1']:.3f} +- {r['std']:.3f}   "
              f"accuracy {r['accuracy']:.3f}   ({time.time() - t0:.0f} s)")
    best = max(results, key=lambda n: results[n]["macro_f1"])
    # what classify.py uses on Windows: the better of rules and TF-IDF
    deployed = max((RuleClassifier.name, TfidfClassifier.name), key=lambda n: results[n]["macro_f1"])
    print_details(best, results[best])
    table = results_markdown(results)
    print("\n" + table)

    # rules' mistakes are the most useful thing to read after labelling
    oof0 = results[RuleClassifier.name]["oof"]
    wrong = [(rows[i]["title"], L.NAMES[y[i]], L.NAMES[oof0[i]]) for i in range(len(rows)) if oof0[i] != y[i]]
    if wrong:
        print(f"\n   rules got {len(wrong)} wrong, e.g.:")
        for title, truth, guess in wrong[:8]:
            print(f"     you: {truth:<17} rules: {guess:<17} {title[:70]}")

    final = TfidfClassifier().fit(texts, np.asarray(y))       # all labels; runs on Windows
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    with open(out / BUNDLE.name, "wb") as f:
        pickle.dump({"model": final, "classes": L.NAMES, "n_labels": len(rows), "best_cv": best,
                     "deployed": deployed, "synthetic": args.synthetic, "trained_at": stamp}, f)
    slim = {n: {k: v for k, v in r.items() if k != "oof"} for n, r in results.items()}
    record = {"trained_at": stamp, "synthetic": args.synthetic, "n_labels": len(rows),
              "counts": counts, "best": best, "deployed": deployed, "results": slim}
    (out / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "results.md").write_text(f"# Notice classifiers, {stamp}\n\n{table}\n", encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\n== Best in cross-validation: {best}. classify.py will use {deployed} "
          f"(TF-IDF trained on all labels, saved to {out})")


if __name__ == "__main__":
    # pickle stores classes by module name; run from the real module, not __main__
    from jobfit.ml.notices.train import main as _main
    _main()