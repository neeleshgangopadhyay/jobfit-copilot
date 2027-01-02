"""Day 8: the local API. service.py is plain Python and is tested everywhere
(Windows too); the FastAPI layer is tested only where FastAPI is installed
(Ubuntu/WSL, Docker, CI). Every test uses a temporary project: no test reads
the real data/ folder, profile or resume."""
from __future__ import annotations

import json

import pytest

from jobfit import config
from jobfit.api import service as S
from jobfit.core.db import Database
from jobfit.core.schema import Job
from jobfit.ml.fit import train as fittrain
from jobfit.ml.fit.score import FIT_SCORES_SQL

PROFILE = {
    "name": "N", "resume_path": "data/resume.txt", "keywords": ["ml intern"],
    "cities": ["Bengaluru"], "remote_ok": True, "job_types": ["internship"],
    "experience_years": 0, "salary_min": 15000, "salary_max": 0, "salary_currency": "INR",
    "salary_period": "month",
    "priorities": {"fit": 5, "salary": 2, "location": 2, "company": 1, "deadline": 2},
    "blocked_companies": []}
RESUME = ("Data Scientist. Python, pandas, machine learning, SQL, statistics.\n"
          "- Built a RAG question-answering bot over lecture notes with LangChain and FAISS in Python.\n"
          "- Trained a DistilBERT scam-posting detector on 17,880 job ads with PyTorch; PR-AUC 0.740.\n")


@pytest.fixture(scope="module")
def bundle_path(tmp_path_factory):
    out = tmp_path_factory.mktemp("fit")
    fittrain.main(["--synthetic", "--out", str(out)])
    return out / "fit_bundle.pkl"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "resume.txt").write_text(RESUME, encoding="utf-8")
    (tmp_path / "config" / "profile.json").write_text(json.dumps(PROFILE), encoding="utf-8")
    db_path = tmp_path / "data" / "j.sqlite3"
    d = Database(db_path)
    d.upsert_jobs([Job("jobspy:naukri", str(i), f"ML Intern {i}", f"Co{i}", f"https://x/{i}",
                       location="Bengaluru, India",
                       description="Python, PyTorch and machine learning; build RAG with LangChain.")
                   for i in range(1, 6)])
    d.conn.executescript(FIT_SCORES_SQL)
    ids = sorted(j["id"] for j in d.list_jobs())
    d.conn.executemany("INSERT INTO fit_scores VALUES (?, 'rung3_bi_encoder', ?, ?, ?, '[]', 't')",
                       [(j, 0.5 + k / 20, json.dumps(["python"]), json.dumps(["docker", "communication"]))
                        for k, j in enumerate(ids)])
    d.conn.commit()
    d.close()
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(config, "load_env", lambda *a, **k: None)      # never read the real .env
    return tmp_path


# ------------------------------------------------------------- service
def test_health_counts_jobs_and_names_the_ranking(project):
    h = S.Service().health()
    assert h == {"status": "ok", "jobs": 5, "ranking": "priority sliders"}


def test_rank_is_the_dashboard_feed(project):
    out = S.Service().rank(top=3)
    assert out["total"] == 5 and len(out["jobs"]) == 3
    assert [j["rank"] for j in out["jobs"]] == [1, 2, 3]
    scores = [j["score"] for j in out["jobs"]]
    assert scores == sorted(scores, reverse=True)
    top = out["jobs"][0]
    assert top["title"].startswith("ML Intern") and top["url"].startswith("https://x/")
    assert top["matched_skills"] == ["python"] and top["missing_skills"] == ["docker"]    # soft skill dropped
    assert S.Service().rank(top=10_000)["jobs"].__len__() == 5                          # capped, no error
    assert S.Service().rank(search="nothing-like-this")["jobs"] == []


def test_score_a_pasted_job(project, bundle_path):
    svc = S.Service(bundle_path=bundle_path)
    good = svc.score("Data Scientist Intern", "We need python, machine learning, pandas, sql and statistics.")
    bad = svc.score("Account Executive", "Sales, negotiation, crm and lead generation. 5+ years.")
    assert 0 <= bad["score"] < good["score"] <= 1
    assert "python" in good["matched_skills"] and "crm" in bad["missing_skills"]
    with pytest.raises(ValueError):
        svc.score("x", "y", model="no-such-model")


def test_missing_files_say_which_command_makes_them(project, tmp_path):
    with pytest.raises(S.NotReady, match="jobfit.ml.fit.train"):
        S.Service(bundle_path=tmp_path / "none.pkl").score("t", "d")
    (project / "config" / "profile.json").unlink()
    with pytest.raises(S.NotReady, match="Setup"):
        S.Service().rank()


def test_tailor_a_stored_job_without_and_with_the_llm(project):
    job_id = S.Service().rank(top=1)["jobs"][0]["id"]
    res = S.Service().tailor(job_id, k=2)
    assert res["llm"] is None and len(res["picked"]) == 2 and "raw" not in res
    assert all(p["line"] in RESUME for p in res["picked"])
    with pytest.raises(KeyError):
        S.Service().tailor("no-such-id")
    with pytest.raises(S.NotReady, match="GROQ_API_KEY"):           # no key: a clear message, no call
        S.Service().tailor(job_id, llm=True)
    fake = S.Service(llm_factory=lambda: (lambda messages: "- Built a RAG question-answering bot over "
                                          "lecture notes with LangChain and FAISS, in Python.\n"
                                          "- Deployed it on Kubernetes for 10,000 users."))
    res = fake.tailor(job_id, k=2, llm=True)
    assert len(res["kept"]) == 1 and len(res["dropped"]) == 1


# -------------------------------------------------------------- FastAPI
def _client(service):
    pytest.importorskip("fastapi", exc_type=ImportError)
    pytest.importorskip("httpx", exc_type=ImportError)
    from fastapi.testclient import TestClient

    from jobfit.api.server import create_app
    return TestClient(create_app(service))


def test_http_endpoints(project, bundle_path):
    c = _client(S.Service(bundle_path=bundle_path))
    assert c.get("/health").json()["jobs"] == 5
    r = c.get("/rank", params={"top": 2})
    assert r.status_code == 200 and len(r.json()["jobs"]) == 2
    s = c.post("/score", json={"title": "Data Scientist Intern",
                               "description": "python, machine learning, pandas, sql"})
    assert s.status_code == 200 and 0 <= s.json()["score"] <= 1
    job_id = r.json()["jobs"][0]["id"]
    t = c.post("/tailor", json={"job_id": job_id, "k": 2})
    assert t.status_code == 200 and len(t.json()["picked"]) == 2


def test_http_errors_are_clear(project, tmp_path):
    c = _client(S.Service(bundle_path=tmp_path / "none.pkl"))
    assert c.get("/rank", params={"top": 0}).status_code == 422                 # out of range
    assert c.post("/score", json={"title": "", "description": "x"}).status_code == 422
    assert c.post("/score", json={"title": "t", "description": "x" * 50_001}).status_code == 422
    nr = c.post("/score", json={"title": "t", "description": "d"})
    assert nr.status_code == 503 and "jobfit.ml.fit.train" in nr.json()["detail"]
    assert c.post("/tailor", json={"job_id": "nope"}).status_code == 404
    assert c.post("/tailor", json={"job_id": "x", "k": 50}).status_code == 422
    no_key = c.post("/tailor", json={"job_id": S.Service().rank(top=1)["jobs"][0]["id"], "llm": True})
    assert no_key.status_code == 503 and "GROQ_API_KEY" in no_key.json()["detail"]


def test_listens_on_this_computer_only_by_default(project):
    pytest.importorskip("fastapi", exc_type=ImportError)
    from jobfit.api import server
    assert server.DEFAULT_HOST == "127.0.0.1"
    r = _client(S.Service()).get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}      # no CORS