"""Day 5: fine-tuned DistilBERT scam detector. Needs PyTorch + transformers,
so it runs in Ubuntu (WSL) on the GPU, like Day 4.

    python -m jobfit.ml.scam.deep                # train, compare with the classical ladder
    python -m jobfit.ml.scam.deep --epochs 1     # quick run

Same data, same duplicate-aware split, same seeds and same metrics as
train.py, so the numbers go into one table.

Choices worth defending:
  * distilbert-base-uncased: 66M parameters, 40% smaller and ~60% faster than
    BERT-base with most of its accuracy; fits an 8 GB laptop GPU with room.
  * Same text as the classical models (title, location, ad body: portable
    fields only), first 384 word-pieces. Most scam signals sit early in an ad.
  * Imbalance (5% scams): the loss weighs a scam ~19x a real ad (pos_weight =
    real / scam), the same balancing the classical models use.
  * Best epoch by validation PR-AUC, the headline metric (not by loss).
  * An extra row averages DistilBERT's and the TF-IDF model's probabilities:
    one reads meaning, the other exact words, so their mistakes differ.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from ...config import DATA_DIR
from ..fit.deep import autocast, pick_device, seed_everything
from . import data as scamdata
from .sparse import average_precision
from .train import BUNDLE, MODEL_DIR, evaluate, results_markdown

DEEP_DIR = DATA_DIR / "models" / "scam_deep"
BASE = "distilbert-base-uncased"
NAME = "rung3_distilbert"
ENSEMBLE = "rung4_distilbert_plus_tfidf"


class TextClassifier(nn.Module):
    def __init__(self, base: str, max_len: int = 384) -> None:
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.max_len = max_len

    def forward(self, texts: list[str], dev: torch.device) -> torch.Tensor:
        batch = self.tok(texts, truncation=True, max_length=self.max_len, padding=True,
                         return_tensors="pt").to(dev)
        return self.model(**batch).logits.squeeze(-1).float()

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "head.json").write_text(json.dumps({"max_len": self.max_len}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TextClassifier":
        head = json.loads((path / "head.json").read_text(encoding="utf-8"))
        return cls(str(path), head["max_len"])


@torch.no_grad()
def predict(model: TextClassifier, texts: list[str], dev: torch.device, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    # sort by length so each batch pads to similar lengths (much faster), then unsort
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), batch):
        with autocast(dev):
            logits = model([texts[k] for k in order[i:i + batch]], dev)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    p = np.concatenate(out) if out else np.zeros(0)
    res = np.empty_like(p)
    res[order] = p
    return res


def train_model(base: str, train: list[dict], val: list[dict], dev: torch.device,
                epochs: int = 3, batch: int = 16, lr: float = 3e-5, max_len: int = 384,
                seed: int = 42, progress=print) -> tuple[TextClassifier, list[dict]]:
    """AdamW, 10% linear warm-up then linear decay, gradient clipping 1.0,
    bf16 autocast; keep the epoch with the best validation PR-AUC."""
    seed_everything(seed)
    model = TextClassifier(base, max_len).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch - 1) // batch)
    sched = get_linear_schedule_with_warmup(opt, max(1, steps // 10), steps)
    texts = [scamdata.posting_text(r) for r in train]
    y = np.array([r["y"] for r in train], dtype=np.float32)
    pos = max(float(y.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - pos) / pos, device=dev))
    vtexts = [scamdata.posting_text(r) for r in val]
    yv = np.array([r["y"] for r in val])
    rnd = random.Random(seed)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train)))
        rnd.shuffle(order)
        t0, total = time.time(), 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            with autocast(dev):
                logits = model([texts[k] for k in idx], dev)
            loss = loss_fn(logits.float(), torch.tensor(y[idx], device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        ap = average_precision(yv, predict(model, vtexts, dev))
        history.append({"epoch": epoch, "train_loss": round(total / len(train), 4),
                        "val_pr_auc": round(ap, 4), "seconds": round(time.time() - t0, 1)})
        progress(f"   {NAME} epoch {epoch}/{epochs}: loss {total / len(train):.4f}, "
                 f"val PR-AUC {ap:.3f} ({time.time() - t0:.0f} s)")
        if ap > best:
            best = ap
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


class DeepScamScorer:
    """Load the trained DistilBERT to score our own jobs (score.py)."""

    def __init__(self, path: Path = DEEP_DIR / "distilbert") -> None:
        if not (path / "head.json").exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m jobfit.ml.scam.deep")
        self.dev = pick_device()
        self.model = TextClassifier.load(path).to(self.dev).eval()
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self.threshold = meta["threshold_p90"]
        self.name = NAME

    def score(self, rows: list[dict]) -> np.ndarray:
        return predict(self.model, [scamdata.posting_text(r) for r in rows], self.dev)


def tfidf_probs(bundle_path: Path, rows: list[dict]) -> tuple[np.ndarray, dict] | None:
    """The classical TF-IDF model's probabilities, if train.py has been run
    on the same kind of data (real or synthetic)."""
    if not bundle_path.exists():
        return None
    with open(bundle_path, "rb") as f:          # our own pickle (train.py)
        bundle = pickle.load(f)
    text = bundle["models"]["rung1_tfidf_logreg"]
    return 1 / (1 + np.exp(-text.logit([scamdata.posting_text(r) for r in rows]))), bundle


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Fine-tune DistilBERT to detect fake job ads.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--base", default=BASE, help="starting model (name or local folder)")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke run on made-up data")
    ap.add_argument("--classical", default=str(MODEL_DIR), help="folder with train.py's results")
    ap.add_argument("--out", default=str(DEEP_DIR))
    args = ap.parse_args(argv)
    out, classical = Path(args.out), Path(args.classical)

    dev = pick_device()
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "none (CPU: slow)"
    print(f"== Device: {dev.type}, GPU: {gpu}")
    print("== 1. Data (same split as train.py)")
    if args.synthetic:
        rows = scamdata.synthetic_postings()
        print("   SYNTHETIC data: a code check only, not a result")
    else:
        scamdata.download()
        rows = scamdata.load_dataset()
    train_all, test = scamdata.group_split(rows, 0.2, seed=42)
    train, val = scamdata.group_split(train_all, 0.15, seed=7)
    print(f"   train {len(train)}, val {len(val)}, test {len(test)} "
          f"({sum(r['y'] for r in test)} scams in test)")

    print(f"== 2. {NAME} (from {args.base})")
    t0 = time.time()
    model, hist = train_model(args.base, train, val, dev, args.epochs, args.batch, args.lr,
                              args.max_len)
    yv, yt = np.array([r["y"] for r in val]), np.array([r["y"] for r in test])
    pv = predict(model, [scamdata.posting_text(r) for r in val], dev)
    pt = predict(model, [scamdata.posting_text(r) for r in test], dev)
    results = {NAME: evaluate(yv, pv, yt, pt)}
    results[NAME]["val_pr_auc"] = round(average_precision(yv, pv), 4)
    results[NAME]["seconds"] = round(time.time() - t0, 1)
    model.save(out / "distilbert")
    (out / "distilbert" / "meta.json").write_text(json.dumps(
        {"name": NAME, "base": args.base, "threshold_p90": results[NAME]["threshold_p90"],
         "history": hist, "synthetic": args.synthetic,
         "trained_at": time.strftime("%Y-%m-%d %H:%M")}, indent=2), encoding="utf-8")

    found = tfidf_probs(classical / BUNDLE.name, val + test)
    classical_results = {}
    if found is not None and found[1].get("synthetic") == args.synthetic:
        tf, bundle = found
        tv, tt = tf[:len(val)], tf[len(val):]
        results[ENSEMBLE] = evaluate(yv, (pv + tv) / 2, yt, (pt + tt) / 2)
        results[ENSEMBLE]["val_pr_auc"] = round(average_precision(yv, (pv + tv) / 2), 4)
        classical_results = bundle["results"]
    else:
        print("   (no matching classical bundle: run python -m jobfit.ml.scam.train for the "
              "ensemble row and the full table)")
    for name, r in results.items():
        print(f"   {name}: PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  "
              f"P/R@P90 {r['precision_at_p90']:.2f}/{r['recall_at_p90']:.2f}  fraud F1 {r['fraud_f1']:.3f}")

    table = results_markdown({**classical_results, **results})
    print("\n" + table)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    record = {"trained_at": stamp, "device": gpu, "synthetic": args.synthetic,
              "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "max_len": args.max_len,
              "results": results, "history": hist}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "results.md").write_text(f"# Scam detectors (classical + DistilBERT), {stamp}\n\n{table}\n",
                                    encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"== Saved model and results to {out}")


if __name__ == "__main__":
    from jobfit.ml.scam.deep import main as _main
    _main()