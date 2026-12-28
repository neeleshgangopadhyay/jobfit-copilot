"""Tests for the sources added after Day 2: Unstop, Workday, Google Jobs (SerpApi),
the HTTP POST helper, official-site sub-domains and the every-N-days rule.

No network: each source is fed saved sample responses through monkeypatch.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from jobfit import collect
from jobfit.core.db import Database
from jobfit.sources import http, notices, serpapi_google, unstop, workday

FIX = Path(__file__).parent / "fixtures"


def load(name: str):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# ----------------------------------------------------------------- Unstop
def test_unstop_parses_real_shape():
    jobs = unstop.parse_results(load("unstop_sample.json"), "internships")
    assert len(jobs) == 2                                   # record without id skipped
    ml, ds = jobs
    assert ml.source == "unstop" and ml.company == "RootedAI"
    assert ml.url.endswith("rootedai-1877970") and ml.is_remote and ml.location == "Remote"
    assert ml.job_type == "internship" and ml.salary_min is None          # unpaid
    assert "PyTorch" in ml.description and "Unpaid" in ml.description
    assert ml.raw["end_date"] == "2027-01-01T23:58:00+05:30"
    assert ds.location == "Bengaluru" and not ds.is_remote
    assert ds.url == "https://unstop.com/internships/data-science-intern-acme-1888001"
    assert (ds.salary_min, ds.salary_max, ds.salary_period, ds.salary_currency) == (15000, 25000, "month", "INR")


def test_unstop_fetch_stops_at_last_page(monkeypatch):
    calls = []

    def fake_get_json(url, cache_dir=None, **kw):
        calls.append(url)
        return load("unstop_sample.json"), False

    monkeypatch.setattr(unstop, "get_json", fake_get_json)
    jobs = unstop.fetch(["machine learning intern"], kinds=("internships",), pages=3)
    assert len(calls) == 1 and len(jobs) == 2               # last_page = 1, so one request
    assert "searchTerm=machine+learning+intern" in calls[0] and "opportunity=internships" in calls[0]


# ---------------------------------------------------------------- Workday
NVIDIA = {"tenant": "nvidia", "wd": "wd5", "site": "NVIDIAExternalCareerSite", "company": "NVIDIA"}


def test_workday_urls():
    assert workday.list_url(NVIDIA) == ("https://nvidia.wd5.myworkdayjobs.com/wday/cxs/nvidia/"
                                        "NVIDIAExternalCareerSite/jobs")
    assert workday.detail_url(NVIDIA, "/job/X/Y_JR1").endswith("/NVIDIAExternalCareerSite/job/X/Y_JR1")


def test_workday_candidates_keep_india_and_multi_location():
    paths = [p["externalPath"] for p in workday.candidates(load("workday_list_sample.json"))]
    assert paths == ["/job/India-Bengaluru/Deep-Learning-Intern_JR100",
                     "/job/US-CA-Santa-Clara/AI-Research-Intern_JR200"]   # Austin-only dropped


def test_workday_fetch_keeps_only_india(monkeypatch):
    posted = []

    def fake_post(url, body, cache_dir=None, **kw):
        posted.append(body)
        return load("workday_list_sample.json"), False

    def fake_get(url, cache_dir=None, **kw):
        return load("workday_detail_india.json" if "JR100" in url else "workday_detail_us.json"), False

    monkeypatch.setattr(workday, "post_json", fake_post)
    monkeypatch.setattr(workday, "get_json", fake_get)
    jobs = workday.fetch([NVIDIA], search_texts=("intern",), delay=0)
    assert posted[0] == {"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": "intern"}
    assert len(jobs) == 1
    j = jobs[0]
    assert j.source == "workday:nvidia" and j.company == "NVIDIA" and j.source_id == "JR100"
    assert j.location == "India, Bengaluru" and j.job_type == "internship"
    assert "CNNs" in j.description and j.url.startswith("https://nvidia.wd5.myworkdayjobs.com/")


# ------------------------------------------------------ Google Jobs (SerpApi)
def test_serpapi_parses_results():
    jobs = serpapi_google.parse_results(load("serpapi_sample.json"))
    assert len(jobs) == 2                                   # record without job_id skipped
    ml, ds = jobs
    assert ml.url.startswith("https://www.naukri.com/") and ml.job_type == "internship"
    assert ml.raw["apply_sites"] == ["Naukri", "LinkedIn"]
    assert ds.is_remote and ds.job_type == "full_time" and ds.url.startswith("https://www.google.com/")


def test_serpapi_queries():
    assert serpapi_google.queries(["ml intern", "ds intern"], ["Delhi", "Pune"], False) == [
        "ml intern in India", "ds intern in India"]
    assert len(serpapi_google.queries(["a", "b"], ["x", "y", "z"], True)) == 6


def test_serpapi_budget_counts_only_real_calls_and_stops(monkeypatch, tmp_path):
    db = Database(tmp_path / "t.sqlite3")
    replies = iter([(load("serpapi_sample.json"), False), (load("serpapi_sample.json"), True)])
    monkeypatch.setattr(serpapi_google, "get_json", lambda url, cache_dir=None, **kw: next(replies))
    jobs = serpapi_google.fetch(db, "KEY", ["a", "b"], [], max_calls_per_month=5)
    assert len(jobs) == 4 and db.api_calls_this_month("google_jobs") == 1   # cached call is free
    db.add_api_calls("google_jobs", 4)
    with pytest.raises(serpapi_google.QuotaExceeded):
        serpapi_google.fetch(db, "KEY", ["a"], [], max_calls_per_month=5)
    db.close()


def test_serpapi_missing_key_and_redaction():
    with pytest.raises(http.FetchError, match="SERPAPI_API_KEY"):
        serpapi_google.fetch(None, "", ["a"], [])
    assert "SECRET" not in http.redact(serpapi_google.build_url("ml intern", "SECRET"))


# ------------------------------------------------------------ HTTP POST
def test_post_json_caches_by_body(monkeypatch, tmp_path):
    calls = []

    def fake_fetch(url, **kw):
        calls.append(kw["data"])
        return b'{"total": 1}'

    monkeypatch.setattr(http, "fetch_bytes", fake_fetch)
    a1 = http.post_json("https://x/jobs", {"searchText": "intern"}, cache_dir=tmp_path)
    a2 = http.post_json("https://x/jobs", {"searchText": "intern"}, cache_dir=tmp_path)
    b1 = http.post_json("https://x/jobs", {"searchText": "ml"}, cache_dir=tmp_path)
    assert a1 == ({"total": 1}, False) and a2 == ({"total": 1}, True) and b1[1] is False
    assert len(calls) == 2


# ------------------------------------------------- official sites, scheduling
def test_sub_sites_of_the_same_organisation_count_as_own():
    assert notices.site_of("careers.cdac.in") == notices.site_of("www.cdac.in") == "cdac.in"
    assert notices.site_of("recruit.barc.gov.in") == notices.site_of("barc.gov.in") == "barc.gov.in"
    assert notices.site_of("www.drdo.gov.in") != notices.site_of("www.isro.gov.in")
    html = """<div><h3>C-DAC Bengaluru invites applications for Project Engineer (AI/ML)</h3>
    <p>Last date 20/01/2027</p><a href="https://careers.cdac.in/advt-details/BLR-01-2027">Apply</a>
    <a href="https://twitter.com/cdac">Recruitment updates on X</a></div>"""
    found = notices.parse_page(html, "https://www.cdac.in/index.aspx?id=current_jobs", "C-DAC")
    assert [n["url"] for n in found] == ["https://careers.cdac.in/advt-details/BLR-01-2027"]


def test_ran_recently(tmp_path):
    db = Database(tmp_path / "t.sqlite3")
    assert not collect.ran_recently(db, "google_jobs", 2)
    run = db.start_run("google_jobs")
    db.finish_run(run, fetched=5)
    assert collect.ran_recently(db, "google_jobs", 2)
    old = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    db.conn.execute("UPDATE source_runs SET finished_at = ?", (old,))
    db.conn.commit()
    assert not collect.ran_recently(db, "google_jobs", 2)
    db.close()


def test_example_config_has_all_new_sources():
    cfg = json.loads((Path(__file__).parents[1] / "config" / "sources.example.json").read_text())
    assert cfg["google_jobs"]["enabled"] is False            # optional, needs a key
    assert "google" not in cfg["jobspy"]["sites"]
    assert {b["tenant"] for b in cfg["workday"]["boards"]} == {"nvidia", "adobe", "salesforce"}
    assert len(cfg["notices"]["pages"]) == 13