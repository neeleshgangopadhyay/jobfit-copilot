"""Train and compare the classical scam detectors (Day 5).

    python -m jobfit.ml.scam.train              # EMSCAD (downloads once)
    python -m jobfit.ml.scam.train --synthetic  # offline smoke run

The ladder (each rung must earn its place):
  rung0  red flags + simple counts -> logistic regression   (readable rules)
  rung1  TF-IDF of the ad text -> logistic regression       (what words scams use)
  rung2  gradient-boosted trees on rung0's columns + rung1's text score
         ("stacking"; the text score for training rows comes from 5-fold
         out-of-fold predictions, or the trees would trust an over-fitted score)
  ref    rung2 plus EMSCAD-only columns (company logo, screening questions,
         company profile). NOT deployable: our jobs do not have these fields.
         It shows how much of EMSCAD's published accuracy comes from them.

Metrics, because only ~5% of ads are scams:
  PR-AUC        area under precision-recall; chance = share of scams (~0.05)
  ROC-AUC       for comparison; looks good even for weak models on rare classes
  P / R @ P90   threshold chosen on validation for precision >= 0.90, then the
                precision and recall it really gets on test
  fraud F1      F1 of the scam class at the validation-best threshold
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
from ..fit.npml import GBDT, LogReg, Tfidf, roc_auc
from . import data as scamdata
from . import redflags
from .sparse import (CSR, SparseLogReg, at_threshold, average_precision, best_f1_threshold,
                     threshold_for_precision)

MODEL_DIR = DATA_DIR / "models" / "scam"
BUNDLE = MODEL_DIR / "scam_bundle.pkl"
PORTABLE = ("rung0_redflags_logreg", "rung1_tfidf_logreg", "rung2_gbdt_stack")
TARGET_PRECISION = 0.9


# ------------------------------------------------------------------ models
class Scaler:
    """Standardise columns (mean 0, std 1) so the LogReg's L2 treats them alike."""

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class TextModel:
    """TF-IDF + sparse logistic regression: the text half of the detector."""

    def __init__(self, max_features: int = 50_000, min_df: int = 3) -> None:
        self.tfidf = Tfidf(max_features=max_features, min_df=min_df)

    def fit(self, texts: list[str], y) -> "TextModel":
        self.tfidf.fit(texts)
        self.lr = SparseLogReg().fit(CSR.from_texts(self.tfidf, texts), y)
        return self

    def logit(self, texts: list[str]) -> np.ndarray:
        return self.lr.decision_function(CSR.from_texts(self.tfidf, texts))

    def top_terms(self, text: str, k: int = 4) -> list[tuple[str, float]]:
        """Words pushing this ad towards 'scam': weight x tf-idf value."""
        inv = getattr(self, "_inv", None) or {i: t for t, i in self.tfidf.vocab.items()}
        self._inv = inv
        contrib = [(inv[i], v * self.lr.w[i]) for i, v in self.tfidf.transform(text).items()]
        return [(t, round(c, 3)) for t, c in sorted(contrib, key=lambda tc: -tc[1])[:k] if c > 0]


def oof_text_logits(rows: list[dict], texts: list[str], folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold text scores: each training ad is scored by a text model
    that never saw its duplicate group."""
    keys = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(keys)
    fold_of = {k: i % folds for i, k in enumerate(keys)}
    out = np.zeros(len(rows))
    y = np.array([r["y"] for r in rows])
    for f in range(folds):
        tr = [i for i, r in enumerate(rows) if fold_of[r["group"]] != f]
        te = [i for i, r in enumerate(rows) if fold_of[r["group"]] == f]
        if not te or y[tr].sum() == 0:
            continue
        m = TextModel().fit([texts[i] for i in tr], y[tr])
        out[te] = m.logit([texts[i] for i in te])
    return out


# ----------------------------------------------------------------- metrics
def evaluate(yv, pv, yt, pt) -> dict:
    """Thresholds from validation, numbers from test (used once)."""
    t90 = threshold_for_precision(yv, pv, TARGET_PRECISION)
    tf1 = best_f1_threshold(yv, pv)
    at90, atf1 = at_threshold(yt, pt, t90), at_threshold(yt, pt, tf1)
    return {"pr_auc": round(average_precision(yt, pt), 4), "roc_auc": round(roc_auc(yt, pt), 4),
            "precision_at_p90": round(at90["precision"], 4), "recall_at_p90": round(at90["recall"], 4),
            "fraud_f1": round(atf1["f1"], 4), "threshold_p90": round(t90, 4),
            "threshold_f1": round(tf1, 4)}


def results_markdown(results: dict, best: str = "") -> str:
    lines = ["| model | PR-AUC | ROC-AUC | precision @P90 | recall @P90 | fraud F1 |",
             "|---|---|---|---|---|---|"]
    for name, r in results.items():
        star = " (deployed)" if name == best else ""
        lines.append(f"| {name}{star} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | "
                     f"{r['precision_at_p90']:.3f} | {r['recall_at_p90']:.3f} | {r['fraud_f1']:.3f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- training
def run_ladder(train: list[dict], val: list[dict], test: list[dict], progress=print) -> dict:
    texts = {k: [scamdata.posting_text(r) for r in part]
             for k, part in (("train", train), ("val", val), ("test", test))}
    y = {k: np.array([r["y"] for r in part])
         for k, part in (("train", train), ("val", val), ("test", test))}
    meta = {k: np.array([scamdata.meta_features(r, emscad_extras=True) for r in part])
            for k, part in (("train", train), ("val", val), ("test", test))}
    n_port = len(scamdata.feature_names(False))
    results, probs, models = {}, {}, {}

    def record(name, pv, pt, t0):
        res = evaluate(y["val"], pv, y["test"], pt)
        res["val_pr_auc"] = round(average_precision(y["val"], pv), 4)
        res["seconds"] = round(time.time() - t0, 1)
        results[name], probs[name] = res, (pv, pt)
        progress(f"   {name:<26} PR-AUC {res['pr_auc']:.3f}  ROC-AUC {res['roc_auc']:.3f}  "
                 f"P/R@P90 {res['precision_at_p90']:.2f}/{res['recall_at_p90']:.2f}  "
                 f"fraud F1 {res['fraud_f1']:.3f}  ({res['seconds']:.0f} s)")

    # rung 0: rules and counts
    t0 = time.time()
    scaler = Scaler().fit(meta["train"][:, :n_port])
    r0 = LogReg(l2=1e-3, epochs=600).fit(scaler(meta["train"][:, :n_port]), y["train"])
    record("rung0_redflags_logreg", r0.predict_proba(scaler(meta["val"][:, :n_port])),
           r0.predict_proba(scaler(meta["test"][:, :n_port])), t0)
    models["rung0_redflags_logreg"] = r0

    # rung 1: words
    t0 = time.time()
    text = TextModel().fit(texts["train"], y["train"])
    lv, lt = text.logit(texts["val"]), text.logit(texts["test"])
    record("rung1_tfidf_logreg", 1 / (1 + np.exp(-lv)), 1 / (1 + np.exp(-lt)), t0)
    models["rung1_tfidf_logreg"] = text
    progress(f"   TF-IDF vocabulary: {len(text.tfidf.vocab):,} terms")

    # rung 2: trees on rules + out-of-fold text score
    t0 = time.time()
    oof = oof_text_logits(train, texts["train"])
    stack = {k: np.column_stack([meta[k], v])
             for k, v in (("train", oof), ("val", lv), ("test", lt))}
    port_cols = list(range(n_port)) + [stack["train"].shape[1] - 1]
    g = GBDT(n_trees=800, learning_rate=0.05, max_depth=3, min_leaf=40, patience=60, balanced=False)
    g.fit(stack["train"][:, port_cols], y["train"], stack["val"][:, port_cols], y["val"])
    record("rung2_gbdt_stack", g.predict_proba(stack["val"][:, port_cols]),
           g.predict_proba(stack["test"][:, port_cols]), t0)
    models["rung2_gbdt_stack"] = g

    # reference: same, plus EMSCAD-only columns
    t0 = time.time()
    gx = GBDT(n_trees=800, learning_rate=0.05, max_depth=3, min_leaf=40, patience=60, balanced=False)
    gx.fit(stack["train"], y["train"], stack["val"], y["val"])
    record("ref_gbdt_with_emscad_meta", gx.predict_proba(stack["val"]),
           gx.predict_proba(stack["test"]), t0)

    best = max(PORTABLE, key=lambda n: results[n]["val_pr_auc"])        # chosen on validation
    return {"scaler": scaler, "n_portable": n_port, "models": models, "results": results,
            "best": best, "probs": probs,
            "sizes": {k: len(v) for k, v in (("train", train), ("val", val), ("test", test))},
            "test_fraud": int(y["test"].sum())}


def flag_report(rows: list[dict]) -> dict:
    """How often each red flag fires on scams vs real ads, and the lift
    (how many times more common it is in scams). Precise but rare flags are
    good reasons to SHOW, weak features to LEARN from."""
    scams = [r for r in rows if r["y"]]
    real = [r for r in rows if not r["y"]]
    out = {}
    for name in redflags.NAMES:
        fs = sum(redflags.flags(f"{r['title']} {r['description']}")[name] for r in scams) / max(len(scams), 1)
        fr = sum(redflags.flags(f"{r['title']} {r['description']}")[name] for r in real) / max(len(real), 1)
        out[name] = {"scams": round(fs, 4), "real": round(fr, 4),
                     "lift": round(fs / fr, 1) if fr else None}
    return out


def leaky_comparison(rows: list[dict], progress=print) -> dict:
    """rung1 again on a RANDOM split: how much duplicates inflate the score."""
    idx = list(range(len(rows)))
    random.Random(42).shuffle(idx)
    cut = int(0.2 * len(rows))
    test, train = [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]
    m = TextModel().fit([scamdata.posting_text(r) for r in train], [r["y"] for r in train])
    pt = m.logit([scamdata.posting_text(r) for r in test])
    out = {"rung1_pr_auc_random_split": round(average_precision([r["y"] for r in test], pt), 4)}
    progress(f"   rung1 on a RANDOM split: PR-AUC {out['rung1_pr_auc_random_split']:.3f} "
             f"(duplicates on both sides)")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the classical scam detectors.")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke run on made-up data")
    ap.add_argument("--no-leak-check", action="store_true", help="skip the random-split comparison")
    ap.add_argument("--out", default=str(MODEL_DIR))
    args = ap.parse_args(argv)
    out = Path(args.out)

    print("== 1. Data")
    if args.synthetic:
        rows = scamdata.synthetic_postings()
        print("   SYNTHETIC data: a code check only, not a result")
    else:
        scamdata.download()
        rows = scamdata.load_dataset()
    leak = scamdata.leak_report(rows)
    print(f"   {leak['rows']:,} ads, {leak['fraud']} scams ({leak['fraud'] / leak['rows']:.1%}), "
          f"{leak['groups']:,} distinct ad bodies")
    print(f"   a random split would put {leak['random_split_test_in_train']:.0%} of test ads "
          f"({leak['random_split_fraud_in_train']:.0%} of test SCAMS) in train as duplicates")
    train_all, test = scamdata.group_split(rows, 0.2, seed=42)
    train, val = scamdata.group_split(train_all, 0.15, seed=7)
    print(f"   group split: train {len(train)}, val {len(val)}, test {len(test)} "
          f"({sum(r['y'] for r in test)} scams in test)")

    flag_stats = flag_report(rows)
    print("   red flags (share of scams / share of real ads):")
    for name, st in flag_stats.items():
        lift = f"{st['lift']:g}x" if st["lift"] else "-"
        print(f"     {name:<18} {st['scams']:6.1%} / {st['real']:6.1%}   lift {lift}")

    print("== 2. Models (thresholds on validation, numbers on test)")
    res = run_ladder(train, val, test)
    if not args.no_leak_check:
        leak.update(leaky_comparison(rows))
    table = results_markdown(res["results"], res["best"])
    print("\n" + table)
    print(f"\nDeployed model (best PR-AUC on validation): {res['best']}")

    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    bundle = {k: res[k] for k in ("scaler", "n_portable", "models", "best")}
    bundle.update({"results": res["results"], "synthetic": args.synthetic, "trained_at": stamp,
                   "feature_names": scamdata.feature_names(False)})
    with open(out / BUNDLE.name, "wb") as f:
        pickle.dump(bundle, f)
    record = {"trained_at": stamp, "synthetic": args.synthetic, "sizes": res["sizes"],
              "test_fraud": res["test_fraud"], "leak": leak, "flags": flag_stats, "best": res["best"],
              "results": res["results"]}
    (out / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "results.md").write_text(f"# Scam detectors, {stamp}\n\n{table}\n", encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"== Saved to {out}")


if __name__ == "__main__":
    # pickle stores classes by module name; run from the real module, not __main__
    from jobfit.ml.scam.train import main as _main
    _main()