"""Sparse TF-IDF matrix, logistic regression on it, and precision-recall metrics.

Why a sparse matrix: 14,000 ads x 50,000 terms as a dense float32 array is
2.8 GB; as CSR (only the non-zero entries) it is a few MB. scipy.sparse is
blocked on Windows here (Application Control), so CSR is three numpy arrays:
  data     the non-zero values, row after row
  indices  their column numbers
  indptr   row i lives in data[indptr[i]:indptr[i+1]]
The two products logistic regression needs:
  X @ w    per row, sum(data * w[indices])     -> np.bincount over row numbers
  X.T @ e  per column, sum(data * e[row])      -> np.bincount over column numbers
"""
from __future__ import annotations

import numpy as np

from ..fit.npml import Tfidf, balanced_weights, sigmoid


class CSR:
    def __init__(self, rows: list[dict[int, float]], n_cols: int) -> None:
        self.shape = (len(rows), n_cols)
        lens = np.array([len(r) for r in rows], dtype=np.int64)
        self.indptr = np.concatenate([[0], np.cumsum(lens)])
        self.indices = np.fromiter((i for r in rows for i in r), dtype=np.int64, count=int(lens.sum()))
        self.data = np.fromiter((v for r in rows for v in r.values()), dtype=np.float64,
                                count=int(lens.sum()))
        self.row_of = np.repeat(np.arange(len(rows)), lens)      # row number of each entry

    @classmethod
    def from_texts(cls, tfidf: Tfidf, texts: list[str]) -> "CSR":
        return cls([tfidf.transform(t) for t in texts], len(tfidf.vocab))

    def dot(self, w: np.ndarray) -> np.ndarray:
        # sum each entry into its row. (np.add.reduceat looks made for this, but
        # it mishandles empty rows: an empty LAST row cut one value off the row
        # before it. A unit test with empty first/middle/last rows caught that.)
        return np.bincount(self.row_of, weights=self.data * w[self.indices], minlength=self.shape[0])

    def tdot(self, e: np.ndarray) -> np.ndarray:
        return np.bincount(self.indices, weights=self.data * e[self.row_of], minlength=self.shape[1])


class SparseLogReg:
    """Weighted logistic regression on a CSR matrix, full-batch Adam, L2 on w.
    Balanced class weights: with 5% scams, unweighted loss is mostly about
    the easy 95%."""

    def __init__(self, l2: float = 1e-4, epochs: int = 300, lr: float = 0.05) -> None:
        self.l2, self.epochs, self.lr = l2, epochs, lr

    def fit(self, X: CSR, y: np.ndarray) -> "SparseLogReg":
        y = np.asarray(y, dtype=float)
        sw = balanced_weights(y)
        sw = sw / sw.sum()
        d = X.shape[1]
        w, b = np.zeros(d), 0.0
        m, v = np.zeros(d + 1), np.zeros(d + 1)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            err = (sigmoid(X.dot(w) + b) - y) * sw
            grad = np.append(X.tdot(err) + self.l2 * w, err.sum())
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            step = self.lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            w -= step[:d]
            b -= step[d]
        self.w, self.b = w, float(b)
        return self

    def decision_function(self, X: CSR) -> np.ndarray:
        return X.dot(self.w) + self.b

    def predict_proba(self, X: CSR) -> np.ndarray:
        return sigmoid(self.decision_function(X))


# ------------------------------------------------------------------ metrics
def _curve(y, s):
    """True and false positives when the threshold is each distinct score,
    highest first (ties enter together, as in scikit-learn)."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]      # last index of each distinct score
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    return tp, fp, s[last]


def average_precision(y, s) -> float:
    """PR-AUC as scikit-learn computes it: sum over thresholds of
    (recall step) x (precision there). Chance level = share of positives."""
    tp, fp, _ = _curve(y, s)
    pos = tp[-1] if len(tp) else 0
    if pos == 0:
        return float("nan")
    precision, recall = tp / (tp + fp), tp / pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def threshold_for_precision(y, s, target: float = 0.9) -> float:
    """Lowest threshold whose precision is >= target (the most recall we can
    have while 9 of 10 flags are real scams). If no threshold gets there, the
    threshold with the best precision."""
    tp, fp, thr = _curve(y, s)
    precision = tp / np.maximum(tp + fp, 1)
    ok = np.nonzero((precision >= target) & (tp > 0))[0]
    return float(thr[ok[-1]] if len(ok) else thr[int(np.argmax(precision))])


def best_f1_threshold(y, s) -> float:
    tp, fp, thr = _curve(y, s)
    pos = tp[-1] if len(tp) else 0
    f1 = 2 * tp / np.maximum(tp + fp + pos, 1)          # 2TP / (2TP + FP + FN), FN = pos - TP
    return float(thr[int(np.argmax(f1))])


def at_threshold(y, s, thr: float) -> dict:
    y, flag = np.asarray(y).astype(int), np.asarray(s) >= thr
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    return {"precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "flagged": int(flag.sum())}