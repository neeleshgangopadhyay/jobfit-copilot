"""Day 4: transformer fit models (rungs 3 and 4). Needs PyTorch + transformers,
so it runs in Ubuntu (WSL); everything else in the project still runs on Windows.

    python -m jobfit.ml.fit.deep                 # train both, compare with Day 3
    python -m jobfit.ml.fit.deep --models cross  # just the cross-encoder
    python -m jobfit.ml.fit.deep --epochs 1      # quick run

Two ways to let a transformer judge resume-job fit:

  rung 3  BI-ENCODER (starts from sentence-transformers/all-MiniLM-L6-v2)
          Encodes the resume and the job SEPARATELY into 384-number vectors;
          fit = cosine of the two. Fast at search time: the 3,864 jobs are
          encoded once, then any resume is one matrix product away.
          Trained so that p(fit) = sigmoid(a * cosine + b), with a and b
          learned too: the cosine itself becomes the fit signal.

  rung 4  CROSS-ENCODER (starts from cross-encoder/ms-marco-MiniLM-L6-v2)
          Reads resume and job TOGETHER in one input, so every resume word can
          attend to every job word. Usually more accurate, but every (resume,
          job) pair needs its own forward pass: too slow for millions of jobs,
          fine for re-ranking a few thousand.

Same data, same group split by resume, same seeds and same metrics as Day 3,
so the numbers line up in one table. Thresholds and the best epoch are chosen
on validation; the test set is used once.

Long texts: MiniLM reads at most 512 word-pieces. A resume is usually longer,
so each text is cut: the bi-encoder reads the first 256 pieces of each text,
the cross-encoder 512 pieces in total, shared between resume and job
("longest_first" truncation trims whichever is longer first).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from ...config import DATA_DIR
from . import data as fitdata
from .train import MODEL_DIR as DAY3_DIR
from .train import best_threshold, metrics, results_markdown, swap_pairs

DEEP_DIR = DATA_DIR / "models" / "fit_deep"
BI_BASE = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
KINDS = {"bi": "rung3_bi_encoder", "cross": "rung4_cross_encoder"}
MAX_CHARS = 6000          # cut very long texts before tokenising (speed; the model reads ~2,000 chars anyway)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(dev: torch.device):
    """bfloat16 on the GPU: about 2x faster and half the memory, and unlike
    float16 it needs no loss scaling. Plain float32 on the CPU."""
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def clip(text: str) -> str:
    return " ".join((text or "").split())[:MAX_CHARS]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ models
class BiEncoder(nn.Module):
    """Shared encoder + mean pooling + cosine, then a learned linear map of the
    cosine to a logit. Mean pooling (average of the word vectors, ignoring
    padding) is how all-MiniLM-L6-v2 was trained, so we keep it."""

    def __init__(self, base: str, max_len: int = 256) -> None:
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.max_len = max_len
        # start with a = 10, b = -5: cosine 0.5 -> p 0.5; trained with the rest
        self.a = nn.Parameter(torch.tensor(10.0))
        self.b = nn.Parameter(torch.tensor(-5.0))

    def embed(self, texts: list[str], dev: torch.device) -> torch.Tensor:
        batch = self.tok([clip(t) for t in texts], truncation=True, max_length=self.max_len,
                         padding=True, return_tensors="pt").to(dev)
        hidden = self.enc(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        return nn.functional.normalize(pooled.float(), dim=-1)

    def logits_from_embeddings(self, r: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return self.a * (r * j).sum(-1) + self.b

    def forward(self, resumes: list[str], jds: list[str], dev: torch.device) -> torch.Tensor:
        return self.logits_from_embeddings(self.embed(resumes, dev), self.embed(jds, dev))

    def head_params(self) -> list[nn.Parameter]:
        return [self.a, self.b]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.enc.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "head.json").write_text(json.dumps(
            {"a": self.a.item(), "b": self.b.item(), "max_len": self.max_len}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BiEncoder":
        head = json.loads((path / "head.json").read_text(encoding="utf-8"))
        m = cls(str(path), head["max_len"])
        with torch.no_grad():
            m.a.fill_(head["a"])
            m.b.fill_(head["b"])
        return m


class CrossEncoder(nn.Module):
    """One transformer reads "[CLS] resume [SEP] job [SEP]" and a linear head
    on the [CLS] vector gives one logit. The ms-marco starting point already
    knows "does this passage answer this query"; we teach it "does this
    resume fit this job"."""

    def __init__(self, base: str, max_len: int = 512) -> None:
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.max_len = max_len

    def forward(self, resumes: list[str], jds: list[str], dev: torch.device) -> torch.Tensor:
        batch = self.tok([clip(r) for r in resumes], [clip(j) for j in jds],
                         truncation="longest_first", max_length=self.max_len,
                         padding=True, return_tensors="pt").to(dev)
        return self.model(**batch).logits.squeeze(-1).float()

    def head_params(self) -> list[nn.Parameter]:
        return []

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "head.json").write_text(json.dumps({"max_len": self.max_len}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CrossEncoder":
        head = json.loads((path / "head.json").read_text(encoding="utf-8"))
        return cls(str(path), head["max_len"])


MODEL_CLASSES = {"bi": BiEncoder, "cross": CrossEncoder}


# --------------------------------------------------------------- training
@torch.no_grad()
def predict(model: nn.Module, resumes: list[str], jds: list[str], dev: torch.device,
            batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(resumes), batch):
        with autocast(dev):
            logits = model(resumes[i:i + batch], jds[i:i + batch], dev)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_one(kind: str, base: str, train: list[dict], val: list[dict], dev: torch.device,
              epochs: int = 3, batch: int = 16, lr: float = 2e-5, seed: int = 42,
              progress=print) -> tuple[nn.Module, list[dict]]:
    """Fine-tune one model; keep the epoch with the best validation AUC.

    AdamW with weight decay 0.01, linear warm-up over the first 10% of steps
    then linear decay (the standard BERT fine-tuning recipe), gradient
    clipping at 1.0. Classes are balanced in the loss like Day 3's models.
    """
    seed_everything(seed)
    model = MODEL_CLASSES[kind](base).to(dev)
    head = model.head_params()
    head_ids = {id(p) for p in head}
    groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr}]
    if head:
        groups.append({"params": head, "lr": 1e-2, "weight_decay": 0.0})   # two numbers: move fast
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch - 1) // batch)
    sched = get_linear_schedule_with_warmup(opt, max(1, steps // 10), steps)

    y = np.array([r["y"] for r in train], dtype=np.float32)
    pos = max(float(y.sum()), 1.0)
    pos_weight = torch.tensor((len(y) - pos) / pos, device=dev)     # balanced classes
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    yv = np.array([r["y"] for r in val])
    rnd = random.Random(seed)
    best_auc, best_state, history = -1.0, None, []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train)))
        rnd.shuffle(order)
        t0, total = time.time(), 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            with autocast(dev):
                logits = model([train[k]["resume"] for k in idx], [train[k]["jd"] for k in idx], dev)
            loss = loss_fn(logits.float(), torch.tensor(y[idx], device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        pv = predict(model, [r["resume"] for r in val], [r["jd"] for r in val], dev)
        auc = metrics(yv, pv, 0.5)["roc_auc"]
        history.append({"epoch": epoch, "train_loss": round(total / len(train), 4),
                        "val_auc": auc, "seconds": round(time.time() - t0, 1)})
        progress(f"   {KINDS[kind]} epoch {epoch}/{epochs}: loss {total / len(train):.4f}, "
                 f"val AUC {auc:.3f} ({time.time() - t0:.0f} s)")
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def evaluate(model: nn.Module, val: list[dict], test: list[dict], dev: torch.device) -> dict:
    """Day 3's protocol: threshold from validation, metrics + JD-swap on test."""
    pv = predict(model, [r["resume"] for r in val], [r["jd"] for r in val], dev)
    thr = best_threshold(np.array([r["y"] for r in val]), pv)
    pt = predict(model, [r["resume"] for r in test], [r["jd"] for r in test], dev)
    res = metrics(np.array([r["y"] for r in test]), pt, thr)
    swaps = swap_pairs(test)
    if swaps:
        idx = [i for i, _ in swaps]
        ps = predict(model, [test[i]["resume"] for i in idx], [jd for _, jd in swaps], dev)
        res["jd_swap_drop"] = round(float(np.mean(ps < pt[idx])), 4)
        res["swap_still_fit"] = round(float(np.mean(ps >= thr)), 4)
    return res


# ---------------------------------------------------------------- scoring
class DeepScorer:
    """Load a trained model to score one resume against many jobs (score.py)."""

    def __init__(self, kind: str, path: Path | None = None) -> None:
        self.kind = kind
        path = path or DEEP_DIR / kind
        if not (path / "head.json").exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m jobfit.ml.fit.deep")
        self.dev = pick_device()
        self.model = MODEL_CLASSES[kind].load(path).to(self.dev).eval()
        self.name = KINDS[kind]

    @torch.no_grad()
    def score(self, resume: str, jobs: list[str], batch: int = 64) -> np.ndarray:
        if self.kind == "bi":
            # the resume is encoded once; each job once; then one product per job
            with autocast(self.dev):
                r = self.model.embed([resume], self.dev)
                parts = [self.model.embed(jobs[i:i + batch], self.dev)
                         for i in range(0, len(jobs), batch)]
            j = torch.cat(parts) if parts else torch.zeros(0, r.shape[1], device=self.dev)
            return torch.sigmoid(self.model.logits_from_embeddings(r, j)).float().cpu().numpy()
        return predict(self.model, [resume] * len(jobs), jobs, self.dev, batch)


# ------------------------------------------------------------------- main
def combined_table(deep_results: dict, day3_path: Path) -> tuple[str, dict]:
    """One table with Day 3's classical rungs (if trained) and the new ones."""
    allres = {}
    if day3_path.exists():
        allres.update(json.loads(day3_path.read_text(encoding="utf-8"))["results"])
    allres.update(deep_results)
    return results_markdown({"results": allres, "best": ""}), allres


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Fine-tune transformer fit models (rungs 3-4).")
    ap.add_argument("--models", default="bi,cross", help="bi, cross or bi,cross")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--potential-as", choices=("fit", "nofit", "drop"), default="fit")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke run on made-up data")
    ap.add_argument("--bi-base", default=BI_BASE, help="starting model (name or local folder)")
    ap.add_argument("--cross-base", default=CROSS_BASE, help="starting model (name or local folder)")
    ap.add_argument("--out", default=str(DEEP_DIR))
    args = ap.parse_args(argv)
    out = Path(args.out)
    kinds = [k.strip() for k in args.models.split(",") if k.strip()]
    for k in kinds:
        if k not in KINDS:
            raise SystemExit(f"unknown model {k!r}; use bi, cross or bi,cross")

    dev = pick_device()
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "none (CPU: slow)"
    print(f"== Device: {dev.type}, GPU: {gpu}")
    print("== 1. Data (same split as Day 3)")
    if args.synthetic:
        rows = fitdata.synthetic_pairs()
        print("   SYNTHETIC data: a code check only, not a result")
    else:
        fitdata.download()
        rows = fitdata.load_dataset(potential_as=args.potential_as)
    train_all, test = fitdata.group_split(rows, 0.2, seed=42)
    train, val = fitdata.group_split(train_all, 0.15, seed=7)
    print(f"   train {len(train)}, val {len(val)}, test {len(test)} pairs")

    results, histories = {}, {}
    for k in kinds:
        base = args.bi_base if k == "bi" else args.cross_base
        print(f"== 2. {KINDS[k]} (from {base})")
        t0 = time.time()
        model, hist = train_one(k, base, train, val, dev, args.epochs, args.batch, args.lr)
        res = evaluate(model, val, test, dev)
        res["seconds"] = round(time.time() - t0, 1)
        results[KINDS[k]], histories[KINDS[k]] = res, hist
        model.save(out / k)
        (out / k / "meta.json").write_text(json.dumps(
            {"name": KINDS[k], "base": base, "threshold": res["threshold"], "history": hist,
             "synthetic": args.synthetic, "trained_at": time.strftime("%Y-%m-%d %H:%M")},
            indent=2), encoding="utf-8")
        print(f"   test: macro-F1 {res['macro_f1']:.3f}  AUC {res['roc_auc']:.3f}  "
              f"Brier {res['brier']:.3f}  JD-swap drop {res.get('jd_swap_drop', float('nan')):.3f}")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # keep earlier deep results for models not retrained in this run, so
    # `--models cross` does not drop the bi-encoder row from the table
    prev = out / "results.json"
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old.get("synthetic") == args.synthetic:
            results = {**old.get("results", {}), **results}
            histories = {**old.get("history", {}), **histories}
    table, allres = combined_table(results, DAY3_DIR / "results.json")
    print("\n" + table)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    record = {"trained_at": stamp, "device": gpu, "synthetic": args.synthetic,
              "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
              "results": results, "history": histories}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "results.md").write_text(f"# Fit models (classical + transformer), {stamp}\n\n{table}\n",
                                    encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"== Saved models and results to {out}")


if __name__ == "__main__":
    # same reason as train.py: run from the module imported under its real name
    from jobfit.ml.fit.deep import main as _main
    _main()