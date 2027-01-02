"""What the API does, in plain Python: no FastAPI here, so it runs and is
tested on Windows (where Application Control blocks FastAPI's compiled
pydantic-core) as well as in Ubuntu and Docker.

    health()                      how many jobs, and how the feed is ranked
    rank(top, search, ...)        the same ranked feed as the dashboard
    score(title, description)     fit of a pasted job ad against your resume
    tailor(job_id, k, llm)        your best resume lines for one stored job,
                                  optionally rephrased and grounding-checked

Every call opens its own database connection and closes it (FastAPI runs
calls on several threads; one SQLite connection must not be shared across
them). Paths are read from jobfit.config at call time, so tests can point
them at a temporary project and never touch the real data/ folder.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from .. import config
from ..agent import tailor as T
from ..app import data as D
from ..core.db import Database
from ..core.profile import load_profile, read_resume_text
from ..ml.fit import score as fitscore
from ..ml.fit import train as fittrain
from ..ml.ranker import blend as B
from ..ml.ranker.skillgap import SOFT

MAX_TOP = 200


class NotReady(RuntimeError):
    """A file the call needs is missing (profile, resume, trained model).
    The message says which command creates it."""


@contextmanager
def _db():
    if not Path(config.DB_PATH).exists():
        raise NotReady(f"{config.DB_PATH} not found. Collect jobs first: python -m jobfit.collect")
    db = Database(config.DB_PATH)
    try:
        yield db
    finally:
        db.close()


def _profile():
    path = Path(config.CONFIG_DIR) / "profile.json"
    if not path.exists():
        raise NotReady(f"{path} not found. Fill it in on the dashboard's Setup page.")
    return load_profile(path)


def _resume(profile) -> str:
    try:
        return read_resume_text(profile, config.PROJECT_ROOT)
    except FileNotFoundError as exc:
        raise NotReady(f"your resume was not found ({exc}). Upload it on the dashboard's Setup page.") from None


class Service:
    def __init__(self, bundle_path: Optional[Path] = None,
                 llm_factory: Optional[Callable[[], Callable[[list[dict]], str]]] = None) -> None:
        self._bundle_path = bundle_path
        self._bundle = None
        self._llm_factory = llm_factory or groq_from_env

    # ------------------------------------------------------------ health
    def health(self) -> dict:
        out = {"status": "ok", "jobs": 0, "ranking": "priority sliders"}
        info = B.deployed_info()
        if info:
            out["ranking"] = B.describe(info)
        if Path(config.DB_PATH).exists():
            with _db() as db:
                out["jobs"] = db.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        return out

    # -------------------------------------------------------------- rank
    def rank(self, top: int = 20, search: str = "", tech_only: bool = True, india_only: bool = True,
             any_level: bool = False) -> dict:
        """The dashboard's feed (same filters: closed drives and passed
        apply-by dates are left out), best first."""
        top = max(1, min(int(top), MAX_TOP))
        profile = _profile()
        with _db() as db:
            rows, info = D.feed(db, profile, india_only=india_only, any_level=any_level,
                                search=search, tech_only=tech_only)
        jobs = []
        for i, r in enumerate(rows[:top], 1):
            j, f = r["job"], r["facts"]
            jobs.append({"rank": i, "id": j["id"], "title": j["title"], "company": j["company"],
                         "location": j.get("location") or "", "url": j.get("url") or "",
                         "source": j.get("source") or "", "score": round(float(r["score"]), 4),
                         "fit_percentile": round(float(r["feats"].get("fit", 0.0)), 4),
                         "apply_by": f["apply_by"], "days_left": f["days_left"], "posted": f["posted"],
                         "matched_skills": r["matched"], "missing_skills": r["missing"]})
        return {"ranking": info.get("blend", ""), "total": len(rows), "jobs": jobs}

    # ------------------------------------------------------------- score
    def bundle(self) -> dict:
        if self._bundle is None:
            path = Path(self._bundle_path or fittrain.BUNDLE)
            if not path.exists():
                raise NotReady(f"{path} not found. Train the fit models first: python -m jobfit.ml.fit.train")
            self._bundle = fitscore.load_bundle(path)      # a pickle made by your own training run only
        return self._bundle

    def score(self, title: str, description: str, company: str = "", location: str = "",
              model: Optional[str] = None) -> dict:
        """Fit of one pasted job ad against your resume (0..1, from the
        classical fit models; the transformers stay with the batch scorer).
        Nothing is stored."""
        bundle = self.bundle()
        name = model or bundle["best"]
        if name not in bundle["models"]:
            raise ValueError(f"unknown model {name!r}; choose from {sorted(bundle['models'])}")
        profile = _profile()
        job = {"id": "pasted", "title": title, "company": company, "location": location,
               "description": description}
        res = fitscore.score_jobs(bundle, _resume(profile), [job], name,
                                  exp_years=profile.experience_years)[0]
        return {"model": name, "score": round(res["score"], 4), "matched_skills": res["matched"],
                "missing_skills": [m for m in res["missing"] if m not in SOFT],
                "note": "Compare scores between jobs; a single score is not a promise."}

    # ------------------------------------------------------------ tailor
    def tailor(self, job_id: str, k: int = 6, llm: bool = False) -> dict:
        """Your resume lines for one stored job. With llm=True they are also
        rephrased by Groq and every rephrased line is grounding-checked.
        Nothing is saved and nothing is sent to any employer."""
        profile = _profile()
        with _db() as db:
            job = db.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        res = T.tailor(_resume(profile), job, max(1, min(int(k), 12)), self._llm_factory() if llm else None)
        res.pop("raw", None)
        return res


def groq_from_env() -> Callable[[list[dict]], str]:
    config.load_env()
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise NotReady("GROQ_API_KEY is not in .env. Create a key at console.groq.com yourself and add "
                       "GROQ_API_KEY=... to .env with Notepad; never paste it in a chat.")
    model = os.environ.get("GROQ_MODEL", T.DEFAULT_MODEL)
    return lambda messages: T.groq(messages, key, model)