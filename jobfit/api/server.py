"""The HTTP layer over service.py (Ubuntu/WSL and Docker; Windows blocks
FastAPI's compiled pydantic-core, the same way it blocks Streamlit).

    python -m jobfit.api.server            # http://127.0.0.1:8000/docs
    JOBFIT_API_PORT=8001 python -m jobfit.api.server

Endpoints:
    GET  /health                       jobs stored, how the feed is ranked
    GET  /rank?top=20&search=ml        the ranked feed (same as the dashboard)
    POST /score   {title, description} fit of a pasted job ad, nothing stored
    POST /tailor  {job_id, k, llm}     resume lines for one job (llm: Groq + grounding check)

Safety: it listens on 127.0.0.1 only, so no other computer can reach it, and
it has no login: your jobs and resume lines are served to whoever can open
that address, i.e. only you. JOBFIT_API_HOST changes the address; the
Docker image sets 0.0.0.0 INSIDE the container, and the run command maps it
to 127.0.0.1 on your machine (see the README). No browser pages of other
sites may call it (no CORS headers are sent).
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ..sources.http import FetchError
from .service import MAX_TOP, NotReady, Service

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


class ScoreIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=300)
    description: str = Field(..., min_length=1, max_length=50_000)
    company: str = Field("", max_length=300)
    location: str = Field("", max_length=300)
    model: Optional[str] = Field(None, max_length=60, description="default: the best model on validation")


class TailorIn(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=64)
    k: int = Field(6, ge=1, le=12)
    llm: bool = Field(False, description="rephrase with Groq (needs GROQ_API_KEY in .env)")


def create_app(service: Optional[Service] = None) -> FastAPI:
    svc = service or Service()
    app = FastAPI(title="JobFit Copilot API", version="0.8",
                  description="Local only. Ranks stored jobs, scores a pasted job ad against your resume, "
                              "and tailors resume lines with a grounding check. Never applies anywhere.")

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotReady as exc:
            raise HTTPException(503, str(exc)) from None
        except KeyError as exc:
            raise HTTPException(404, f"no stored job with id {exc.args[0]!r}") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except FetchError as exc:                      # Groq unreachable or refused; the key is never in it
            raise HTTPException(502, str(exc)) from None

    @app.get("/health")
    def health() -> dict:
        return call(svc.health)

    @app.get("/rank")
    def rank(top: int = Query(20, ge=1, le=MAX_TOP), search: str = Query("", max_length=200),
             tech_only: bool = True, india_only: bool = True, any_level: bool = False) -> dict:
        return call(svc.rank, top, search, tech_only, india_only, any_level)

    @app.post("/score")
    def score(body: ScoreIn) -> dict:
        return call(svc.score, body.title, body.description, body.company, body.location, body.model)

    @app.post("/tailor")
    def tailor(body: TailorIn) -> dict:
        return call(svc.tailor, body.job_id, body.k, body.llm)

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("JOBFIT_API_HOST", DEFAULT_HOST)
    port = int(os.environ.get("JOBFIT_API_PORT", DEFAULT_PORT))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()