"""Turn (resume, job description) pairs into numbers a model can learn from.

Two kinds of input:

1. Hand-made features (FEATURE_NAMES): text similarity, skill overlap,
   experience and degree gaps, lengths. Few, readable, and domain-agnostic, so
   they transfer from the training data (many professions) to your ML job
   search better than raw words do. The boosted trees use only these, which
   is what makes their Shapley explanations readable.

2. Shared-word weights (for logistic regression): for each of the 3,000 most
   common terms, the product of its TF-IDF weight in the resume and in the JD.
   A term gets weight only when it is in both texts, so the model learns
   *which shared words matter* ("python" in both counts more than "team").
   3,000 columns rather than all 50,000 keeps the matrix dense and small
   (numpy only, no scipy.sparse: its DLLs are blocked on this laptop).

The TF-IDF vocabulary is fitted on training texts only, so nothing about the
test set leaks into the features.
"""
from __future__ import annotations

import math

import numpy as np

from .npml import Tfidf, cosine
from .skills import (degree_have, degree_required, extract_skills, years_have,
                     years_required)

FEATURE_NAMES = [
    "cos_word",          # TF-IDF cosine, whole resume vs whole JD (words + 2-word phrases)
    "cos_head",          # resume's first 300 chars (title/summary) vs JD
    "skills_jd",         # skills the JD asks for
    "skills_resume",     # skills the resume lists
    "skills_matched",    # in both
    "skills_missing",    # asked for, not on the resume
    "skill_coverage",    # matched / asked for (1.0 when the JD names no skills)
    "skill_jaccard",     # matched / union
    "jd_names_skills",   # 1 when the JD names at least one known skill
    "exp_required",      # years the JD asks for (0 = not stated)
    "exp_have",          # rough years on the resume
    "exp_gap",           # required - have (positive = short of experience)
    "edu_required",      # 0 none, 1 bachelor, 2 master, 3 PhD
    "edu_have",
    "edu_gap",
    "log_len_resume",
    "log_len_jd",
]


class FeatureBuilder:
    def __init__(self, max_features: int = 50_000, shared_terms: int = 3_000) -> None:
        self.tfidf = Tfidf(max_features=max_features, min_df=2)
        self.shared_terms = shared_terms
        self._vec_cache: dict[str, dict[int, float]] = {}
        self._skill_cache: dict[str, set[str]] = {}

    def __getstate__(self) -> dict:
        # caches are rebuilt on demand; don't save them inside the model file
        return {**self.__dict__, "_vec_cache": {}, "_skill_cache": {}}

    # ------------------------------------------------------------- fitting
    def fit(self, resumes: list[str], jds: list[str]) -> "FeatureBuilder":
        # unique texts only: resumes repeat across pairs, and counting a resume
        # five times would skew the document frequencies
        self.tfidf.fit(sorted(set(resumes) | set(jds)))
        self.n_shared = min(self.shared_terms, len(self.tfidf.vocab))
        return self

    def _vec(self, text: str) -> dict[int, float]:
        v = self._vec_cache.get(text)
        if v is None:
            v = self.tfidf.transform(text)
            if len(self._vec_cache) < 30_000:
                self._vec_cache[text] = v
        return v

    def _skills(self, text: str) -> set[str]:
        s = self._skill_cache.get(text)
        if s is None:
            s = extract_skills(text)
            if len(self._skill_cache) < 50_000:
                self._skill_cache[text] = s
        return s

    # ------------------------------------------------------------ features
    def handmade(self, resumes: list[str], jds: list[str]) -> np.ndarray:
        rows = []
        for res, jd in zip(resumes, jds):
            rv, jv = self._vec(res), self._vec(jd)
            rs, js = self._skills(res), self._skills(jd)
            matched = len(rs & js)
            union = len(rs | js)
            ereq, ehave = years_required(jd), years_have(res)
            dreq, dhave = degree_required(jd), degree_have(res)
            rows.append([
                cosine(rv, jv), cosine(self._vec(res[:300]), jv),
                len(js), len(rs), matched, len(js - rs),
                matched / len(js) if js else 1.0,
                matched / union if union else 0.0,
                1.0 if js else 0.0,
                ereq, ehave, ereq - ehave if ereq else 0.0,
                dreq, dhave, dreq - dhave if dreq else 0.0,
                math.log1p(len(res)), math.log1p(len(jd)),
            ])
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), len(FEATURE_NAMES))

    def shared_words(self, resumes: list[str], jds: list[str]) -> np.ndarray:
        """Dense (n, n_shared) matrix: resume weight x JD weight for common terms.
        Vocabulary indices are popularity ranks, so 'index < n_shared' picks
        the most common terms."""
        W = np.zeros((len(resumes), self.n_shared), dtype=np.float32)
        for row, (res, jd) in enumerate(zip(resumes, jds)):
            rv, jv = self._vec(res), self._vec(jd)
            if len(rv) > len(jv):
                rv, jv = jv, rv
            for i, v in rv.items():
                if i < self.n_shared and i in jv:
                    W[row, i] = v * jv[i]
        return W

    def both(self, resumes: list[str], jds: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self.handmade(resumes, jds), self.shared_words(resumes, jds)

    def skill_report(self, resume: str, jd: str) -> tuple[list[str], list[str]]:
        """(matched, missing) skills, for the 'why ranked' column."""
        rs, js = self._skills(resume), self._skills(jd)
        return sorted(rs & js), sorted(js - rs)