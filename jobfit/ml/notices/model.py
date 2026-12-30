"""Text, models and evaluation for the notice classifier (plain numpy).

Small data changes the evaluation:
  * ~200 labels -> one 80/20 split would test on ~40 titles, and macro-F1
    would jump by 0.1 between seeds. So: 5-fold cross-validation, repeated 3
    times with different shuffles; every label is tested exactly once per
    repeat, and we report mean +- std over the 15 folds.
  * Many notices repeat with a new date ("Advertisement for Project
    Associate-I ... 2026/12" and ".../11"). Near-identical titles share a
    group and stay in one fold, or the model is tested on titles it saw.
  * Stratified: each fold gets its share of every class, even rare ones.
"""
from __future__ import annotations

import random
import re

import numpy as np

from ..fit.npml import Tfidf
from .labels import NAMES, rule_label


_FILE_NAME = re.compile(r"^\S+\.(pdf|docx?|jpe?g|png)$", re.I)


def notice_text(title: str, context: str = "", pdf_start: str = "") -> str:
    """Title first (it carries the class), then the start of the context
    (often "Advt No ... End Date ..." or a line about the post). When the
    title is only a file name ("vacancy29.pdf"), the first words of the PDF
    stand in for it."""
    parts = [title]
    if _FILE_NAME.match((title or "").strip()) and pdf_start:
        parts.append(" ".join(pdf_start.split())[:300])
    ctx = " ".join((context or "").split())[:300]
    if ctx:
        parts.append(ctx)
    return " || ".join(parts)


def group_key(title: str) -> str:
    """Titles equal after dropping digits, dates and punctuation share a group."""
    return " ".join(re.sub(r"[^a-z]+", " ", (title or "").lower()).split())[:120]


# ------------------------------------------------------------------ models
class SoftmaxReg:
    """Multinomial logistic regression: one weight vector per class and a
    softmax over the scores. Full-batch Adam, L2 on the weights, balanced
    class weights (internships are rare next to IIT Delhi's project posts)."""

    def __init__(self, l2: float = 1e-3, epochs: int = 400, lr: float = 0.05) -> None:
        self.l2, self.epochs, self.lr = l2, epochs, lr

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "SoftmaxReg":
        n, d = X.shape
        Y = np.eye(n_classes)[y]                                   # one-hot
        counts = np.maximum(Y.sum(0), 1)
        sw = (n / (n_classes * counts))[y]                          # balanced weights
        sw = sw / sw.sum()
        W, b = np.zeros((d, n_classes)), np.zeros(n_classes)
        mW, vW, mb, vb = (np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b))
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            P = self._softmax(X @ W + b)
            G = (P - Y) * sw[:, None]                               # d loss / d scores
            gW, gb = X.T @ G + self.l2 * W, G.sum(0)
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= b1
                m += (1 - b1) * g
                v *= b2
                v += (1 - b2) * g * g
                p -= self.lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        self.W, self.b = W, b
        return self

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        Z = Z - Z.max(1, keepdims=True)                             # numerically safe
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(X @ self.W + self.b)


class TfidfClassifier:
    """Rung 1: TF-IDF of words and word pairs -> softmax regression.
    min_df=1: with 200 titles, a word seen once ("apprentice") still counts."""
    name = "rung1_tfidf_softmax"

    def __init__(self) -> None:
        self.tfidf = Tfidf(max_features=5000, min_df=1)

    def _dense(self, texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.tfidf.vocab)))
        for i, t in enumerate(texts):
            for j, v in self.tfidf.transform(t).items():
                X[i, j] = v
        return X

    def fit(self, texts: list[str], y: np.ndarray) -> "TfidfClassifier":
        self.tfidf.fit(texts)
        self.model = SoftmaxReg().fit(self._dense(texts), np.asarray(y), len(NAMES))
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(self._dense(texts))

    def top_words(self, text: str, label: int, k: int = 3) -> list[str]:
        inv = {i: t for t, i in self.tfidf.vocab.items()}
        contrib = [(inv[i], v * self.model.W[i, label]) for i, v in self.tfidf.transform(text).items()]
        return [t for t, c in sorted(contrib, key=lambda tc: -tc[1])[:k] if c > 0]


class EmbeddingClassifier:
    """Rung 2: frozen sentence embeddings -> the same softmax regression.
    `embed` maps texts to vectors (embed.py; MiniLM needs PyTorch)."""
    name = "rung2_minilm_softmax"

    def __init__(self, embed) -> None:
        self.embed = embed

    def fit(self, texts: list[str], y: np.ndarray) -> "EmbeddingClassifier":
        self.model = SoftmaxReg(l2=1e-2).fit(self.embed(texts), np.asarray(y), len(NAMES))
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(self.embed(texts))


class RuleClassifier:
    """Rung 0 wrapped like a model (probability 1 for the rule's class)."""
    name = "rung0_rules"

    def fit(self, texts, y):
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        P = np.zeros((len(texts), len(NAMES)))
        for i, t in enumerate(texts):
            P[i, NAMES.index(rule_label(t))] = 1.0
        return P


# -------------------------------------------------------------- evaluation
def stratified_group_folds(y: list[int], groups: list[str], k: int = 5, seed: int = 0) -> list[int]:
    """Fold number for every row. Each group goes to one fold; groups are
    dealt out class by class (by the group's most common label), round-robin,
    so every fold gets its share of every class."""
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    rnd = random.Random(seed)
    fold_of_group: dict[str, int] = {}
    start = 0
    for c in range(len(NAMES)):
        gs = sorted(g for g, idx in by_group.items()
                    if max(set(y[i] for i in idx), key=[y[i] for i in idx].count) == c)
        rnd.shuffle(gs)
        for j, g in enumerate(gs):
            fold_of_group[g] = (start + j) % k
        start += len(gs)                       # next class continues where this one stopped
    return [fold_of_group[g] for g in groups]


def macro_f1(y: np.ndarray, pred: np.ndarray, present: list[int] | None = None) -> float:
    """Mean F1 over the classes that occur in y (a class with no examples in a
    fold says nothing about the model)."""
    classes = present if present is not None else sorted(set(y.tolist()))
    f1s = []
    for c in classes:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def per_class(y: np.ndarray, pred: np.ndarray) -> dict[str, dict]:
    out = {}
    for c, name in enumerate(NAMES):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        out[name] = {"n": int((y == c).sum()),
                     "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
                     "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
                     "f1": round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0}
    return out


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    M = np.zeros((len(NAMES), len(NAMES)), dtype=int)
    for a, b in zip(y, pred):
        M[a, b] += 1
    return M


def cross_validate(make_model, texts: list[str], y: list[int], groups: list[str],
                   k: int = 5, repeats: int = 3) -> dict:
    """Repeated stratified group k-fold. Returns fold scores and the
    out-of-fold predictions of the first repeat (for the confusion matrix)."""
    y_arr = np.asarray(y)
    scores, oof = [], None
    for rep in range(repeats):
        folds = np.asarray(stratified_group_folds(y, groups, k, seed=rep))
        pred = np.zeros(len(y), dtype=int)
        for f in range(k):
            te, tr = np.nonzero(folds == f)[0], np.nonzero(folds != f)[0]
            if not len(te) or not len(tr):
                continue
            m = make_model().fit([texts[i] for i in tr], y_arr[tr])
            p = m.predict_proba([texts[i] for i in te]).argmax(1)
            pred[te] = p
            scores.append(macro_f1(y_arr[te], p))
        if oof is None:
            oof = pred
    return {"macro_f1": round(float(np.mean(scores)), 4), "std": round(float(np.std(scores)), 4),
            "folds": len(scores), "accuracy": round(float((oof == y_arr).mean()), 4),
            "oof_macro_f1": round(macro_f1(y_arr, oof), 4),
            "per_class": per_class(y_arr, oof), "confusion": confusion(y_arr, oof).tolist(),
            "oof": oof.tolist()}