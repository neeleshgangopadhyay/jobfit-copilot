"""Scoring: your priorities first, then what your marks teach.

  prior   = sum over features of weight x feature value, times a scam penalty.
            The weights are your priority sliders, normalised to sum to 1.
  learned = logistic regression on the same features (+ the scam score),
            trained on your marks: Save / Applied = 1, Skip = 0.
  final   = (1 - a) * prior + a * learned, with a = n / (n + 30) for n marks:
            10 marks -> the model gets 25% of the say, 90 marks -> 75%.

Why not learn from the start: with 5 marks a model fits noise. The priority
score is a sensible ranking on day one and the model takes over only as
evidence grows. The learned model is pointwise (one job at a time) because
marks come one by one; NDCG@10 checks that it actually ranks better.
"""
from __future__ import annotations

import math

import numpy as np

from ..fit.npml import LogReg
from .features import FEATURES, PRIORITY_OF

LEARN_AT = 30          # marks at which the model gets half of the say
MIN_EACH = 5           # need this many positive AND negative marks to train
# Scam penalty. Full when the detector FLAGS the job (its 90%-precision
# threshold) or a red-flag rule fires; light otherwise. The detector learned
# from 2012-14 US ads, and short Indian listings sit at 10-25% by default: a
# full penalty cut 8-20% off real internships on the first real run.
SCAM_FULL, SCAM_LIGHT = 0.8, 0.2
GAIN = {"applied": 2, "save": 1, "skip": 0}


def weights(priorities: dict[str, float]) -> dict[str, float]:
    """Feature weights from the priority sliders, summing to 1."""
    raw = {f: max(0.0, float(priorities.get(PRIORITY_OF[f], 0))) for f in FEATURES}
    total = sum(raw.values()) or 1.0
    return {f: v / total for f, v in raw.items()}


def scam_multiplier(scam: float, flagged: bool = False) -> float:
    return 1.0 - (SCAM_FULL if flagged else SCAM_LIGHT) * scam


def prior_score(feats: dict[str, float], w: dict[str, float], scam: float = 0.0,
                flagged: bool = False) -> tuple[float, dict]:
    """Score and each feature's points (for "why ranked")."""
    parts = {f: w[f] * feats[f] for f in FEATURES}
    return sum(parts.values()) * scam_multiplier(scam, flagged), parts


def vector(feats: dict[str, float], scam: float) -> list[float]:
    return [feats[f] for f in FEATURES] + [scam]


class LearnedRanker:
    """Learns from your marks; None until there are enough of both kinds."""

    def __init__(self) -> None:
        self.model, self.n = None, 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LearnedRanker":
        y = np.asarray(y)
        self.n = len(y)
        if (y == 1).sum() >= MIN_EACH and (y == 0).sum() >= MIN_EACH:
            self.model = LogReg(l2=1e-2, epochs=500).fit(np.asarray(X), y)
        return self

    @property
    def share(self) -> float:
        return self.n / (self.n + LEARN_AT) if self.model is not None else 0.0

    def proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X)) if self.model is not None else np.zeros(len(X))

    def weights(self) -> dict[str, float]:
        """What the model learned: positive = you like more of this."""
        if self.model is None:
            return {}
        return dict(zip(list(FEATURES) + ["scam"], (round(float(v), 2) for v in self.model.w)))


def blend(prior: np.ndarray, learned: LearnedRanker, X: np.ndarray) -> np.ndarray:
    a = learned.share
    return prior if a == 0 else (1 - a) * prior + a * learned.proba(X)


# ------------------------------------------------------------- evaluation
def ndcg_at_k(gains_in_ranked_order: list[float], k: int = 10) -> float:
    """Normalised discounted cumulative gain: 1.0 when the jobs you applied
    to come first, then the ones you saved, then the skips."""
    def dcg(g):
        return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))
    ideal = dcg(sorted(gains_in_ranked_order, reverse=True))
    return dcg(gains_in_ranked_order) / ideal if ideal > 0 else float("nan")


def evaluate(marks: list[dict], k: int = 10) -> dict:
    """Leave one day out: train the learner on the other days, rank that
    day's marked jobs with the prior and with the blend, compare NDCG@k.
    Each mark: {"day", "action", "prior", "x"} (features as they were then)."""
    days = sorted({m["day"] for m in marks})
    res = {"days": 0, "prior": [], "blend": []}
    for d in days:
        test = [m for m in marks if m["day"] == d]
        train = [m for m in marks if m["day"] != d]
        gains = [GAIN[m["action"]] for m in test]
        if len(test) < 2 or max(gains) == 0 or not train:   # all marks on one day: nothing to learn from
            continue
        lr = LearnedRanker().fit(np.array([m["x"] for m in train]),
                                 np.array([int(GAIN[m["action"]] > 0) for m in train]))
        prior = np.array([m["prior"] for m in test])
        mixed = blend(prior, lr, np.array([m["x"] for m in test]))
        for name, s in (("prior", prior), ("blend", mixed)):
            order = np.argsort(-s, kind="stable")
            res[name].append(ndcg_at_k([gains[i] for i in order], k))
        res["days"] += 1
    return {"days": res["days"],
            "ndcg_prior": round(float(np.mean(res["prior"])), 4) if res["prior"] else None,
            "ndcg_blend": round(float(np.mean(res["blend"])), 4) if res["blend"] else None}