"""The "Best for me" score LEARNED from your relevance grades.

Why: graded on 100 real jobs, the hand-set blend (priority sliders x fit,
salary, location, company, freshness) ranked no better than random (AUC
0.53), while the fit models alone reached 0.66-0.71. Freshness even pointed
the wrong way (newest first: AUC 0.33). The sliders were guesses; the grades
are evidence. So the weights are learned from the grades, and the hand-set
blend is kept only as the fallback when there are no grades.

Model: logistic regression (Newton's method, L2 penalty) on 8 inputs, each
standardised:
  fit_tfidf, fit_bi, fit_cross   each fit model's PERCENTILE among all jobs
                                 it scored (Day 3/4 models; a job a model has
                                 not scored gets MISSING_FIT, as in the feed)
  salary, location, company, freshness   the ranker's existing features
  technical                      1 if the title names technical work
Target: grade >= 1 ("maybe" or "apply"); "apply" counts twice (weight 2),
so the ranking prefers the jobs you would really apply to.

Preference inputs never count AGAINST a job (NONNEG): salary, location,
company and freshness may get weight >= 0 only. Unconstrained, the first fit
on 75 open graded jobs (1 Jan 2027) gave salary -0.70, company -0.59,
freshness -0.53, location -0.41: in that sample the big-company Bengaluru
news drives happened to be generic support/QA roles, so "in my city, on a
company board, paying well, new" looked bad. That is confounding, not taste;
a ranker that pushes down your own cities is not what anyone wants. The
constraint is solved exactly (active set: fit, pin negative weights to 0,
refit, release a pinned input when its gradient says it would help).

Why so simple: ~100 grades. A model with 8 weights and a strong penalty can
be checked honestly with cross-validation; anything bigger would memorise.
The score it gives is a probability, and each input's contribution
(weight x standardised value) is the "why ranked" table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ... import config
from .features import MISSING_FIT, is_technical, percentiles

BLEND_FILE = config.DATA_DIR / "models" / "ranker" / "blend.json"
MODEL_OF = {"fit_tfidf": "rung0_tfidf_cosine", "fit_bi": "rung3_bi_encoder", "fit_cross": "rung4_cross_encoder"}
INPUTS = ("fit_tfidf", "fit_bi", "fit_cross", "salary", "location", "company", "freshness", "technical")
FIT_INPUTS = ("fit_tfidf", "fit_bi", "fit_cross")
NONNEG = ("salary", "location", "company", "freshness")
NONNEG_IDX = tuple(INPUTS.index(k) for k in NONNEG)


def percentile_maps(db) -> dict[str, dict[str, float]]:
    """{input name: {job_id: percentile}} for the three fit models used."""
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    out = {name: {} for name in MODEL_OF}
    if "fit_scores" not in tables:
        return out
    for name, model in MODEL_OF.items():
        rows = db.conn.execute("SELECT job_id, score FROM fit_scores WHERE model = ?", (model,)).fetchall()
        if rows:
            out[name] = dict(zip((r[0] for r in rows), percentiles([r[1] for r in rows])))
    return out


def inputs(job: dict, feats: dict[str, float], pct: dict[str, dict[str, float]]) -> dict[str, float]:
    x = {name: pct.get(name, {}).get(job["id"], MISSING_FIT) for name in FIT_INPUTS}
    x.update({k: feats[k] for k in ("salary", "location", "company", "freshness")})
    x["technical"] = 1.0 if is_technical(job.get("title", "")) else 0.0
    return x


def fit_ensemble(x: dict[str, float]) -> float:
    """The untrained alternative: the three fit models' percentiles averaged."""
    return sum(x[k] for k in FIT_INPUTS) / len(FIT_INPUTS)


def _newton(Z: np.ndarray, y: np.ndarray, sw: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Penalised logistic regression by Newton's method (converges in a few steps)."""
    beta = np.zeros(Z.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
        grad = Z.T @ (sw * (p - y)) + pen * beta
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


class Blend:
    """Standardised logistic regression; weights readable per input.
    nonneg: column indices whose weight must stay >= 0."""

    def __init__(self, l2: float = 1.0, nonneg: tuple[int, ...] = ()) -> None:
        self.l2, self.nonneg = l2, tuple(nonneg)
        self.mean = self.std = self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray | None = None) -> "Blend":
        X, y = np.asarray(X, float), np.asarray(y, float)
        sw = np.ones(len(y)) if sw is None else np.asarray(sw, float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-9] = 1.0                 # a constant input: weight stays ~0
        Z = np.hstack([(X - self.mean) / self.std, np.ones((len(X), 1))])
        d = X.shape[1]
        pinned: set[int] = set()                        # constrained inputs held at weight 0
        for _ in range(2 * d + 2):                      # active set: at most a few rounds
            free = [j for j in range(d) if j not in pinned] + [d]
            pen = np.full(len(free), self.l2)
            pen[-1] = 0.0                               # the intercept is not penalised
            beta = np.zeros(d + 1)
            beta[free] = _newton(Z[:, free], y, sw, pen)
            negative = [j for j in self.nonneg if j not in pinned and beta[j] < 0]
            if negative:
                pinned.update(negative)
                continue
            # KKT: release a pinned input if raising its weight would lower the loss
            p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
            grad = Z.T @ (sw * (p - y))
            release = [j for j in pinned if grad[j] < -1e-6]
            if not release:
                break
            pinned.difference_update(release)
        self.w, self.b = beta[:-1], float(beta[-1])
        return self

    @classmethod
    def only(cls, X: np.ndarray, name: str) -> "Blend":
        """A "blend" that is one input alone (weight 1, the rest 0): how the
        feed ranks by TF-IDF fit when that wins on your grades, with the same
        file, loading and "why ranked" table as a learned blend."""
        X = np.asarray(X, float)
        m = cls()
        m.mean, m.std = X.mean(axis=0), X.std(axis=0)
        m.std[m.std < 1e-9] = 1.0
        m.w = np.zeros(X.shape[1])
        m.w[INPUTS.index(name)] = 1.0
        return m

    def proba(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, float) - self.mean) / self.std
        return 1 / (1 + np.exp(-np.clip(Z @ self.w + self.b, -30, 30)))

    def parts(self, x: list[float]) -> dict[str, float]:
        """Each input's push on the log-odds (the "why ranked" table)."""
        z = (np.asarray(x, float) - self.mean) / self.std
        return {name: round(float(v), 3) for name, v in zip(INPUTS, self.w * z)}

    def to_dict(self) -> dict:
        return {"inputs": list(INPUTS), "l2": self.l2, "nonneg": list(self.nonneg), "mean": self.mean.tolist(),
                "std": self.std.tolist(), "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "Blend":
        if d.get("inputs") != list(INPUTS):
            raise ValueError("blend.json was trained on other inputs: run --learn again")
        m = cls(d["l2"], tuple(d.get("nonneg", ())))
        m.mean, m.std, m.w, m.b = (np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]), d["b"])
        return m


def save(model: Blend, info: dict, path: Path | None = None) -> None:
    path = path or BLEND_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict() | {"info": info}, indent=1), encoding="utf-8")


def load(path: Path | None = None) -> Blend | None:
    path = path or BLEND_FILE
    if not path.exists():
        return None
    try:
        return Blend.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError):
        return None                                     # an old or broken file: fall back to the sliders


def deployed_info(path: Path | None = None) -> dict | None:
    """What the dashboard says about the deployed blend (trained when, on how many jobs)."""
    path = path or BLEND_FILE
    if load(path) is None:
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("info", {})


def describe(info: dict) -> str:
    """The Feed's one-line note on what "Best for me" is right now."""
    n, auc = info.get("n", ""), info.get("cv_auc", 0.0)
    if str(info.get("kind", "")).startswith("TF-IDF"):
        return (f"\"Best for me\" ranks by your TF-IDF resume match: on your {n} graded jobs it beat every "
                f"learned blend (AUC {auc:.2f}). The priority sliders are not used; your Save / Skip / "
                "Applied marks refine it further.")
    return (f"\"Best for me\" is learned from your {n} graded jobs (cross-validated AUC {auc:.2f}; "
            "the priority sliders are not used). Your Save / Skip / Applied marks refine it further.")


def cross_val_scores(X: np.ndarray, grades: np.ndarray, folds: int = 5, repeats: int = 10,
                     l2: float = 1.0, seed: int = 0, nonneg: tuple[int, ...] = ()) -> np.ndarray:
    """Out-of-fold scores: each job is scored by a model that never saw its
    grade. Stratified by grade, repeated with different splits and averaged
    (ranks are what matter, so averaging probabilities is fine)."""
    X, g = np.asarray(X, float), np.asarray(grades)
    y, sw = (g >= 1).astype(float), np.where(g == 2, 2.0, 1.0)
    rng = np.random.default_rng(seed)
    total = np.zeros(len(g))
    for _ in range(repeats):
        fold = np.empty(len(g), int)
        for grade in np.unique(g):                      # each grade spread over the folds
            idx = rng.permutation(np.flatnonzero(g == grade))
            fold[idx] = np.arange(len(idx)) % folds
        for k in range(folds):
            tr, te = fold != k, fold == k
            if te.any() and len(np.unique(y[tr])) == 2:
                total[te] += Blend(l2, nonneg).fit(X[tr], y[tr], sw[tr]).proba(X[te])
    return total / repeats