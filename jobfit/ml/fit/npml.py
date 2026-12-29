"""Small machine-learning toolkit in plain numpy: TF-IDF, logistic regression,
histogram gradient-boosted trees and the metrics we report.

Why write these instead of importing scikit-learn: Windows Application Control
on this laptop blocks newly installed compiled files (xgboost.dll, then
scikit-learn's own .pyd files). numpy was already allowed, so everything here
uses only numpy and the standard library. Each piece is checked against
scikit-learn in the sandbox (see the project log), and the unit tests pin the
behaviour down.

What each piece does, in one line:
  Tfidf        words + 2-word phrases, sublinear tf, smooth idf, L2-normalised
  LogReg       weighted logistic loss + L2, full-batch Adam (convex, so it converges)
  GBDT         gradient boosting on log-loss, histogram split search (like
               LightGBM / sklearn's HistGradientBoosting), early stopping
  metrics      ROC-AUC (rank formula), macro-F1, Brier score, accuracy
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# --------------------------------------------------------------------- TF-IDF
# A short English stop list: words that appear in every resume and job ad.
STOP_WORDS = frozenset("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each
etc few for from further had has have having he her here hers him his how i if in
into is it its itself just me more most my no nor not now of off on once only or
other our ours out over own per same she should so some such than that the their
them then there these they this those through to too under until up very via was
we were what when where which while who whom why will with within would you your
""".split())

_WORD = re.compile(r"[a-z0-9][a-z0-9+#]*")


def terms(text: str) -> list[str]:
    """Words (stop words removed) plus 2-word phrases of neighbouring kept words."""
    words = [w for w in _WORD.findall(text.lower()) if w not in STOP_WORDS and len(w) > 1]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class Tfidf:
    """Fit on training texts; transform a text into {term index: weight}.

    Sparse vectors are plain dicts: a resume has a few hundred distinct terms
    out of 50,000, and dict lookups make cosine and shared-term products cheap
    without scipy.sparse.
    """

    def __init__(self, max_features: int = 50_000, min_df: int = 2) -> None:
        self.max_features, self.min_df = max_features, min_df
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)

    def fit(self, texts: list[str]) -> "Tfidf":
        df: Counter = Counter()
        for t in texts:
            df.update(set(terms(t)))
        kept = [(c, term) for term, c in df.items() if c >= self.min_df]
        kept.sort(key=lambda ct: (-ct[0], ct[1]))                # most common first, stable
        kept = kept[: self.max_features]
        # index = popularity rank (0 = most common), which features.py uses to
        # pick the shared-word columns
        self.vocab = {term: i for i, (_, term) in enumerate(kept)}
        n = len(texts)
        # smooth idf, as in scikit-learn: log((1 + n) / (1 + df)) + 1
        self.idf = np.array([math.log((1 + n) / (1 + c)) + 1.0 for c, _ in kept])
        return self

    def transform(self, text: str) -> dict[int, float]:
        counts = Counter(t for t in terms(text) if t in self.vocab)
        vec = {self.vocab[t]: (1.0 + math.log(c)) * self.idf[self.vocab[t]]   # sublinear tf
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: v / norm for i, v in vec.items()}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    """Both vectors are L2-normalised, so cosine = dot product over shared terms."""
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[i] for i, v in a.items() if i in b)


# ----------------------------------------------------------------- helpers
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """Each class gets the same total weight (scikit-learn's class_weight='balanced')."""
    y = np.asarray(y)
    n, pos = len(y), max(int(y.sum()), 1)
    neg = max(n - pos, 1)
    return np.where(y == 1, n / (2 * pos), n / (2 * neg)).astype(float)


# ----------------------------------------------------- logistic regression
class LogReg:
    """Logistic regression: minimise mean weighted log-loss + l2/2 * |w|^2.

    Full-batch Adam on a convex loss: no line search needed, and a few hundred
    steps on ~7,000 rows take seconds. The bias is not regularised."""

    def __init__(self, l2: float = 1e-3, epochs: int = 400, lr: float = 0.05,
                 balanced: bool = True) -> None:
        self.l2, self.epochs, self.lr, self.balanced = l2, epochs, lr, balanced

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogReg":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        sw = balanced_weights(y) if self.balanced else np.ones(len(y))
        sw = (sw / sw.sum()).astype(np.float32)
        d = X.shape[1]
        w, b = np.zeros(d, np.float32), np.float32(0.0)
        m, v = np.zeros(d + 1, np.float32), np.zeros(d + 1, np.float32)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            err = (sigmoid(X @ w + b) - y) * sw          # d(loss)/d(logit), weighted
            grad = np.empty(d + 1, np.float32)
            grad[:d] = X.T @ err + self.l2 * w
            grad[d] = err.sum()
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            step = self.lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            w -= step[:d]
            b -= step[d]
        self.w, self.b = w, float(b)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32) @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))


# ----------------------------------------------- gradient-boosted trees
class GBDT:
    """Gradient boosting for binary log-loss with histogram trees.

    Each feature is cut into at most `max_bins` quantile bins once; a split is
    "bin <= k goes left". For every node we sum gradients and hessians per bin
    (np.bincount), so finding the best split is a cumulative sum, not a sort:
    the trick LightGBM and scikit-learn's HistGradientBoosting use.

    Split gain (XGBoost's formula, l2 = lambda):
        GL^2/(HL+l2) + GR^2/(HR+l2) - G^2/(H+l2)
    Leaf value: -G/(H+l2), shrunk by the learning rate.
    Early stopping: keep the number of trees with the lowest validation
    log-loss; stop after `patience` trees without improvement.
    """

    def __init__(self, n_trees: int = 600, learning_rate: float = 0.05, max_depth: int = 4,
                 min_leaf: int = 20, l2: float = 1.0, max_bins: int = 64,
                 subsample: float = 0.8, patience: int = 40, balanced: bool = True,
                 seed: int = 42) -> None:
        self.n_trees, self.lr, self.max_depth = n_trees, learning_rate, max_depth
        self.min_leaf, self.l2, self.max_bins = min_leaf, l2, max_bins
        self.subsample, self.patience, self.balanced, self.seed = subsample, patience, balanced, seed

    # ---------------------------------------------------------------- bins
    def _fit_bins(self, X: np.ndarray) -> None:
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, f], qs)) for f in range(X.shape[1])]

    def _bin(self, X: np.ndarray) -> np.ndarray:
        # bin = number of edges <= value, so "bin <= k" means "value < edges[k]"
        return np.stack([np.searchsorted(e, X[:, f], side="right")
                         for f, e in enumerate(self.edges)], axis=1).astype(np.int16)

    # ---------------------------------------------------------------- trees
    def _grow(self, B, g, h, idx, depth, nodes) -> int:
        G, H = g[idx].sum(), h[idx].sum()
        me = len(nodes["feature"])
        for k, val in (("feature", -1), ("bin", 0), ("left", -1), ("right", -1),
                       ("value", -self.lr * G / (H + self.l2))):
            nodes[k].append(val)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return me
        parent = G * G / (H + self.l2)
        best = (1e-9, -1, -1)                             # (gain, feature, bin)
        for f in range(B.shape[1]):
            nb = len(self.edges[f]) + 1
            if nb < 2:
                continue
            col = B[idx, f]
            gl = np.cumsum(np.bincount(col, weights=g[idx], minlength=nb))[:-1]
            hl = np.cumsum(np.bincount(col, weights=h[idx], minlength=nb))[:-1]
            cl = np.cumsum(np.bincount(col, minlength=nb))[:-1]
            ok = (cl >= self.min_leaf) & (len(idx) - cl >= self.min_leaf)
            if not ok.any():
                continue
            gain = gl ** 2 / (hl + self.l2) + (G - gl) ** 2 / (H - hl + self.l2) - parent
            gain = np.where(ok, gain, -np.inf)
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (float(gain[k]), f, k)
        if best[1] < 0:
            return me
        _, f, k = best
        go_left = B[idx, f] <= k
        nodes["feature"][me], nodes["bin"][me] = f, k
        nodes["left"][me] = self._grow(B, g, h, idx[go_left], depth + 1, nodes)
        nodes["right"][me] = self._grow(B, g, h, idx[~go_left], depth + 1, nodes)
        return me

    def _tree_predict(self, tree, B) -> np.ndarray:
        feat, bins, left, right, value = tree
        node = np.zeros(len(B), dtype=np.int64)
        rows = np.arange(len(B))
        for _ in range(self.max_depth + 1):
            f = feat[node]
            leaf = f < 0
            if leaf.all():
                break
            go_left = B[rows, np.maximum(f, 0)] <= bins[node]
            node = np.where(leaf, node, np.where(go_left, left[node], right[node]))
        return value[node]

    # ------------------------------------------------------------ fit/predict
    def fit(self, X, y, X_val=None, y_val=None) -> "GBDT":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        self._fit_bins(X)
        B = self._bin(X)
        sw = balanced_weights(y) if self.balanced else np.ones(len(y))
        p0 = float(np.clip((sw * y).sum() / sw.sum(), 1e-6, 1 - 1e-6))
        self.init = math.log(p0 / (1 - p0))
        raw = np.full(len(y), self.init)
        has_val = X_val is not None and y_val is not None
        if has_val:
            Bv, yv = self._bin(np.asarray(X_val, dtype=float)), np.asarray(y_val, dtype=float)
            raw_v = np.full(len(yv), self.init)
        self.trees, best_loss, best_n, since = [], np.inf, 0, 0
        for _ in range(self.n_trees):
            p = sigmoid(raw)
            g, h = sw * (p - y), sw * np.maximum(p * (1 - p), 1e-6)
            idx = np.arange(len(y))
            if self.subsample < 1:
                idx = np.sort(rng.choice(len(y), int(self.subsample * len(y)), replace=False))
            nodes = {k: [] for k in ("feature", "bin", "left", "right", "value")}
            self._grow(B, g, h, idx, 0, nodes)
            tree = (np.array(nodes["feature"]), np.array(nodes["bin"]), np.array(nodes["left"]),
                    np.array(nodes["right"]), np.array(nodes["value"]))
            self.trees.append(tree)
            raw += self._tree_predict(tree, B)
            if has_val:
                raw_v += self._tree_predict(tree, Bv)
                pv = np.clip(sigmoid(raw_v), 1e-12, 1 - 1e-12)
                loss = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
                if loss < best_loss - 1e-7:
                    best_loss, best_n, since = loss, len(self.trees), 0
                else:
                    since += 1
                    if since >= self.patience:
                        break
        if has_val:
            self.trees = self.trees[:max(best_n, 1)]
        return self

    def decision_function(self, X) -> np.ndarray:
        B = self._bin(np.asarray(X, dtype=float))
        raw = np.full(len(B), self.init)
        for tree in self.trees:
            raw += self._tree_predict(tree, B)
        return raw

    def predict_proba(self, X) -> np.ndarray:
        return sigmoid(self.decision_function(X))


# ------------------------------------------------------------------ metrics
def roc_auc(y, score) -> float:
    """Probability a random Fit pair scores above a random No-Fit pair
    (Mann-Whitney U from average ranks, so ties count half)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_s = score[order]
    i = 0
    while i < len(score):                       # average rank for tied scores
        j = i
        while j + 1 < len(score) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def f1_macro(y, pred) -> float:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    f1s = []
    for c in (0, 1):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y).astype(int) == np.asarray(pred).astype(int)))