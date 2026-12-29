"""Shapley values by permutation sampling: "which features moved this score?"

Why our own (40 lines) instead of the `shap` package or XGBoost's TreeSHAP:
on this laptop, Windows Application Control blocks unsigned native DLLs
(xgboost.dll was refused), so the explainer must be plain numpy. It also works
for any model with a predict function, not just trees.

The idea (Strumbelj & Kononenko, 2014; the "interventional" SHAP definition):
  pick a random feature order and a random background row z (a typical
  training example). Start from z and switch features to the job's values x
  one at a time, in that order. Each feature's contribution is how much the
  model output changed at its switch. Average over many orders and rows.

Guarantee worth knowing for an interview: in every sampled order the
contributions telescope, so they always add up exactly to
f(x) - average f(background). Sampling noise only moves credit between
features, never the total. Antithetic pairs (each order plus its reverse)
cut that noise further.

Units: whatever `f` returns. We pass log-odds, so values add like SHAP's.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def sampled_shapley(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                    background: np.ndarray, n_orders: int = 128, seed: int = 0
                    ) -> tuple[np.ndarray, float]:
    """Return (phi, base) for one row x: phi[j] is feature j's contribution,
    base is the average output on the sampled background rows, and
    base + phi.sum() == f(x) (up to float rounding)."""
    rng = np.random.default_rng(seed)
    d = x.shape[0]
    half = max(n_orders // 2, 1)
    orders = np.argsort(rng.random((half, d)), axis=1)
    orders = np.vstack([orders, orders[:, ::-1]])               # antithetic pairs
    s = len(orders)
    z = background[rng.integers(len(background), size=half)]
    z = np.vstack([z, z])                                       # same row for both halves
    rank = np.argsort(orders, axis=1)                           # step at which feature j switches
    step = np.arange(d + 1)[None, :, None]
    take_x = rank[:, None, :] < step                            # (s, d+1, d)
    X = np.where(take_x, x[None, None, :], z[:, None, :]).reshape(-1, d)
    vals = np.asarray(f(X), dtype=float).reshape(s, d + 1)
    deltas = vals[:, 1:] - vals[:, :-1]                         # change at each switch
    phi = np.zeros(d)
    np.add.at(phi, orders.ravel(), deltas.ravel())
    return phi / s, float(vals[:, 0].mean())


def shapley_matrix(f, X: np.ndarray, background: np.ndarray, n_orders: int = 128,
                   seed: int = 0) -> np.ndarray:
    """Shapley values for many rows. Shape (n, d + 1): last column is the base,
    the same layout XGBoost's pred_contribs uses, so callers need not change."""
    out = np.zeros((len(X), X.shape[1] + 1))
    for i, x in enumerate(X):
        phi, base = sampled_shapley(f, x, background, n_orders, seed + i)
        out[i, :-1], out[i, -1] = phi, base
    return out