"""Train and compare the classical fit models (Day 3).

    python -m jobfit.ml.fit.train              # downloads the dataset once, then trains
    python -m jobfit.ml.fit.train --synthetic  # offline smoke run on made-up data

Protocol (what makes the numbers trustworthy):
  * group split by resume: 80% train / 20% test; 15% of train held out as
    validation. Thresholds and the "best" model are chosen on validation only;
    the test set is touched once, for the final table.
  * metrics: macro-F1 (both classes count equally), ROC-AUC (ranking quality,
    threshold-free), Brier score (are the probabilities honest? lower = better).
  * JD-swap test: keep a resume from a Fit pair, swap in a random other job.
    A model that really matches resume to job must score the swapped pair
    lower. One that only learned "this resume looks strong" will not.
  * leak check: the best model is also trained and tested on the official
    split, to show how much the resume overlap inflates the score.

Everything runs on numpy alone (see npml.py for why).

Output: data/models/fit/fit_bundle.pkl (models + vectoriser), results.md,
results.json, and one line per run appended to runs.jsonl (a light run log;
MLflow can come later without changing anything here).
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np

from ...config import DATA_DIR
from . import data as fitdata
from .features import FEATURE_NAMES, FeatureBuilder
from .npml import GBDT, LogReg, accuracy, brier, f1_macro, roc_auc
from .shapley import shapley_matrix

MODEL_DIR = DATA_DIR / "models" / "fit"
BUNDLE = MODEL_DIR / "fit_bundle.pkl"


# ------------------------------------------------------------------ models
# Every rung has the same two methods, so evaluation code treats them alike:
#   fit(H, W, y, Hval, Wval, yval)   H = hand-made features, W = shared words
#   proba(H, W) -> probability of Fit
class CosineBaseline:
    """Rung 0: TF-IDF cosine only. A one-input logistic regression turns the
    cosine into a probability (monotone, so ranking and AUC are unchanged);
    it is there only so the Brier score is comparable."""
    name = "rung0_tfidf_cosine"

    def fit(self, H, W, y, Hval=None, Wval=None, yval=None):
        self.lr = LogReg(l2=0.0, epochs=300, lr=0.1, balanced=False).fit(H[:, :1], y)
        return self

    def proba(self, H, W):
        return self.lr.predict_proba(H[:, :1])


class SharedWordsLogReg:
    """Rung 1: logistic regression on standardised hand-made features +
    shared-word weights. The L2 strength is picked on validation AUC."""
    name = "rung1_logreg"

    def _x(self, H, W):
        return np.hstack([(H - self.mean) / self.std, W]).astype(np.float32)

    def fit(self, H, W, y, Hval, Wval, yval):
        self.mean, self.std = H.mean(axis=0), H.std(axis=0) + 1e-6
        best = None
        for l2 in (1e-4, 1e-3, 1e-2, 1e-1):
            lr = LogReg(l2=l2).fit(self._x(H, W), y)
            auc = roc_auc(yval, lr.predict_proba(self._x(Hval, Wval)))
            if best is None or auc > best[0]:
                best = (auc, l2, lr)
        self.l2, self.lr = best[1], best[2]
        return self

    def proba(self, H, W):
        return self.lr.predict_proba(self._x(H, W))


class HandmadeGBDT:
    """Rung 2: gradient-boosted trees on the hand-made features. Trees find
    interactions a linear model cannot ("high coverage matters only when the
    JD names skills"). Early stopping on our validation set (grouped by
    resume) picks the number of trees. Our own numpy GBDT (npml.py), checked
    against scikit-learn's HistGradientBoosting in the sandbox."""
    name = "rung2_gbdt"

    def fit(self, H, W, y, Hval, Wval, yval):
        self.model = GBDT(n_trees=600, learning_rate=0.05, max_depth=4, min_leaf=20,
                          l2=1.0, subsample=0.8, patience=40).fit(H, y, Hval, yval)
        # typical rows for the explainer to start from (see shapley.py)
        rng = np.random.default_rng(0)
        self.background = H[rng.choice(len(H), size=min(200, len(H)), replace=False)]
        return self

    def proba(self, H, W):
        return self.model.predict_proba(H)

    def shap(self, H, n_orders: int = 128) -> np.ndarray:
        """Shapley values per row, shape (n, features + 1), last column = base.
        Units are log-odds: positive pushes towards Fit, and each row adds up
        exactly to the model's log-odds for that job."""
        return shapley_matrix(self.model.decision_function, np.asarray(H, dtype=float),
                              np.asarray(self.background, dtype=float), n_orders)


RUNGS = (CosineBaseline, SharedWordsLogReg, HandmadeGBDT)


# --------------------------------------------------------------- metrics
def best_threshold(y, p) -> float:
    """Threshold with the highest macro-F1 on validation data."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_macro(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr) -> dict:
    y = np.asarray(y)
    return {
        "macro_f1": round(f1_macro(y, p >= thr), 4),
        "roc_auc": round(roc_auc(y, p), 4),
        "brier": round(brier(y, p), 4),
        "accuracy": round(accuracy(y, p >= thr), 4),
        "threshold": round(thr, 2),
    }


def swap_pairs(rows: list[dict], seed: int = 0) -> list[tuple[int, str]]:
    """For each Fit row: (row index, a random JD from a different resume's pair)."""
    rnd = random.Random(seed)
    out = []
    for i, r in enumerate(rows):
        if r["y"] != 1:
            continue
        for _ in range(20):
            other = rows[rnd.randrange(len(rows))]
            if other["group"] != r["group"] and other["jd"] != r["jd"]:
                out.append((i, other["jd"]))
                break
    return out


# -------------------------------------------------------------- training
def featurize(fb: FeatureBuilder, rows: list[dict]):
    return fb.both([r["resume"] for r in rows], [r["jd"] for r in rows])


def run_ladder(train, val, test, rungs=RUNGS, progress=print) -> dict:
    t0 = time.time()
    fb = FeatureBuilder().fit([r["resume"] for r in train], [r["jd"] for r in train])
    Htr, Wtr = featurize(fb, train)
    Hva, Wva = featurize(fb, val)
    Hte, Wte = featurize(fb, test)
    ytr = np.array([r["y"] for r in train])
    yva = np.array([r["y"] for r in val])
    yte = np.array([r["y"] for r in test])
    progress(f"   features ready ({time.time() - t0:.0f} s): {Htr.shape[1]} hand-made, "
             f"{Wtr.shape[1]} shared-word columns")

    swaps = swap_pairs(test)
    if swaps:
        sw_idx = [i for i, _ in swaps]
        Hsw, Wsw = fb.both([test[i]["resume"] for i in sw_idx], [jd for _, jd in swaps])

    models, thresholds, results = {}, {}, {}
    for cls in rungs:
        t1 = time.time()
        m = cls().fit(Htr, Wtr, ytr, Hva, Wva, yva)
        thr = best_threshold(yva, m.proba(Hva, Wva))
        p_te = m.proba(Hte, Wte)
        res = metrics(yte, p_te, thr)
        if swaps:
            p_true, p_swap = p_te[sw_idx], m.proba(Hsw, Wsw)
            res["jd_swap_drop"] = round(float(np.mean(p_swap < p_true)), 4)
            res["swap_still_fit"] = round(float(np.mean(p_swap >= thr)), 4)
        res["seconds"] = round(time.time() - t1, 1)
        models[m.name], thresholds[m.name], results[m.name] = m, thr, res
        progress(f"   {m.name:<20} macro-F1 {res['macro_f1']:.3f}  AUC {res['roc_auc']:.3f}  "
                 f"Brier {res['brier']:.3f}")

    # choose on validation, never on test
    val_f1 = {name: f1_macro(yva, models[name].proba(Hva, Wva) >= thresholds[name])
              for name in models}
    best = max(val_f1, key=val_f1.get)

    importance = {}
    if "rung2_gbdt" in models:
        # mean |Shapley value| over up to 300 test rows: global "what matters"
        sub = Hte[np.random.default_rng(1).permutation(len(Hte))[:300]]
        sv = np.abs(models["rung2_gbdt"].shap(sub, n_orders=64)[:, :-1]).mean(axis=0)
        importance = {n: round(float(v), 4) for n, v in
                      sorted(zip(FEATURE_NAMES, sv), key=lambda kv: -kv[1])}
    return {"builder": fb, "models": models, "thresholds": thresholds,
            "results": results, "best": best, "importance": importance,
            "sizes": {"train": len(train), "val": len(val), "test": len(test)}}


def results_markdown(summary: dict) -> str:
    lines = ["| model | macro-F1 | ROC-AUC | Brier | accuracy | JD-swap drop | swapped still Fit |",
             "|---|---|---|---|---|---|---|"]
    for name, r in summary["results"].items():
        star = " (best on val)" if name == summary["best"] else ""
        lines.append(f"| {name}{star} | {r['macro_f1']:.3f} | {r['roc_auc']:.3f} | {r['brier']:.3f} | "
                     f"{r['accuracy']:.3f} | {r.get('jd_swap_drop', float('nan')):.3f} | "
                     f"{r.get('swap_still_fit', float('nan')):.3f} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the classical fit models.")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke run on made-up data")
    ap.add_argument("--potential-as", choices=("fit", "nofit", "drop"), default="fit",
                    help="how to treat 'Potential Fit' (default: counts as Fit)")
    ap.add_argument("--no-leak-check", action="store_true", help="skip the official-split comparison")
    ap.add_argument("--out", default=str(MODEL_DIR), help="where to save the models")
    args = ap.parse_args(argv)
    out = Path(args.out)

    print("== 1. Data")
    if args.synthetic:
        rows = fitdata.synthetic_pairs()
        print("   SYNTHETIC data: a code check only, not a result")
    else:
        fitdata.download()
        rows = fitdata.load_dataset(potential_as=args.potential_as)
    print(f"   {len(rows)} pairs, labels {fitdata.label_counts(rows)}")
    leak = fitdata.leak_report(rows)
    print(f"   official split: {leak['test_rows_resume_in_train']:.0%} of test rows reuse a train "
          f"resume, {leak['test_rows_jd_in_train']:.0%} reuse a train JD "
          f"({leak['unique_resumes']} distinct resumes)")

    train_all, test = fitdata.group_split(rows, 0.2, seed=42)
    train, val = fitdata.group_split(train_all, 0.15, seed=7)

    print("== 2. Models (group split by resume)")
    summary = run_ladder(train, val, test)
    print()
    print(results_markdown(summary))
    print(f"\n   best on validation: {summary['best']}")
    if summary["importance"]:
        top = list(summary["importance"].items())[:8]
        print("   Boosted trees, mean |Shapley value| (what drives the score): " +
              ", ".join(f"{n} {v:.2f}" for n, v in top))

    leak_result = None
    if not args.no_leak_check:
        print("== 3. Leak check: same model on the official split")
        off_train = [r for r in rows if r["split"] == "train"]
        off_test = [r for r in rows if r["split"] == "test"]
        off_tr, off_val = fitdata.group_split(off_train, 0.15, seed=7)
        best_cls = next(c for c in RUNGS if c.name == summary["best"])
        leak_sum = run_ladder(off_tr, off_val, off_test, rungs=(best_cls,), progress=lambda s: None)
        leak_result = leak_sum["results"][best_cls.name]
        honest = summary["results"][best_cls.name]
        print(f"   {best_cls.name}: official split macro-F1 {leak_result['macro_f1']:.3f} "
              f"vs group split {honest['macro_f1']:.3f}  "
              f"(AUC {leak_result['roc_auc']:.3f} vs {honest['roc_auc']:.3f})")

    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    bundle = {k: summary[k] for k in ("builder", "models", "thresholds", "best")}
    bundle |= {"feature_names": FEATURE_NAMES, "potential_as": args.potential_as,
               "trained_at": stamp, "synthetic": args.synthetic}
    with open(out / "fit_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)
    record = {"trained_at": stamp, "synthetic": args.synthetic, "potential_as": args.potential_as,
              "sizes": summary["sizes"], "leak": leak, "results": summary["results"],
              "best": summary["best"], "importance": summary["importance"],
              "official_split_best": leak_result}
    (out / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "results.md").write_text(f"# Fit models, {stamp}\n\n{results_markdown(summary)}\n",
                                    encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"== Saved models and results to {out}")


if __name__ == "__main__":
    # Run main() from the module imported under its real name, not from this
    # copy called "__main__". pickle stores each model's class by module name;
    # "__main__.CosineBaseline" could not be found later when score.py loads
    # the file (the first real run failed exactly like that).
    from jobfit.ml.fit.train import main as _main
    _main()