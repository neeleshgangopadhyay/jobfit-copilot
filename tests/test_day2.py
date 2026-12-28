"""Day 2 tests: Lever, Ashby, JobSpy mapping, notice watcher, dedup, new DB tables.

No network: every source is tested on saved sample payloads, and JobSpy is
replaced by a fake `scrape` function that returns rows shaped like
python-jobspy 1.5.0's real output (NaN for missing values included).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from jobfit.core.db import Database
from jobfit.core.schema import Job
from jobfit.ml.dedup.rules import group_duplicates, norm_company, norm_location
from jobfit.sources import ashby, jobspy_adapter, lever, notices

FIX = Path(__file__).parent / "fixtures"


def load(name: str):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Lever
def test_lever_parses_and_skips_broken():
    jobs = lever.parse_postings(load("lever_sample.json"), "example", "Example")
    assert len(jobs) == 2                       # the record with no id is skipped
    ml = jobs[0]
    assert ml.source == "lever:example" and ml.job_type == "internship"
    assert ml.location == "Bengaluru"
    assert (ml.salary_min, ml.salary_max, ml.salary_currency, ml.salary_period) == (30000, 40000, "INR", "month")
    assert "Train models" in ml.description and "Stipend" in ml.description
    assert ml.posted_at and ml.posted_at.startswith("2025-12-20")


def test_lever_remote_and_location_fallback():
    eng = lever.parse_postings(load("lever_sample.json"), "example", "Example")[1]
    assert eng.is_remote and eng.location == "Remote, India"
    assert eng.job_type == "full_time" and eng.salary_min is None


# ------------------------------------------------------------------ Ashby
def test_ashby_parses_salary_and_skips_unlisted():
    jobs = ashby.parse_board(load("ashby_sample.json"), "example", "Example")
    assert [j.title for j in jobs] == ["AI Research Intern", "Staff Engineer"]
    intern = jobs[0]
    assert intern.job_type == "internship" and not intern.is_remote
    # equity component ignored, salary component used
    assert (intern.salary_min, intern.salary_max, intern.salary_currency, intern.salary_period) == (50000, 60000, "INR", "month")
    assert jobs[1].is_remote and jobs[1].description == "Rust."


# ----------------------------------------------------------------- JobSpy
NAN = float("nan")
JOBSPY_ROWS = [
    {"id": "in-1", "site": "indeed", "job_url": "https://in.indeed.com/viewjob?jk=1",
     "job_url_direct": NAN, "title": "Data Science Intern", "company": "Acme Analytics",
     "location": "Bengaluru, Karnataka, India", "date_posted": "2026-12-20",
     "job_type": "fulltime, internship", "interval": "monthly", "min_amount": 20000.0,
     "max_amount": 25000.0, "currency": "INR", "is_remote": False, "description": "Python, ML"},
    {"id": "in-2", "site": "indeed", "job_url": "https://in.indeed.com/viewjob?jk=2",
     "job_url_direct": "https://acme.example/careers/2", "title": "ML Engineer",
     "company": "Acme", "location": "Remote", "date_posted": NAN, "job_type": NAN,
     "interval": "weekly", "min_amount": 12000.0, "max_amount": NAN, "currency": "INR",
     "is_remote": True, "description": NAN},
    {"id": "in-3", "site": "indeed", "job_url": "https://x", "title": NAN, "company": "Bad"},
]


class FakeFrame:
    def __init__(self, rows, errors=None):
        self.rows, self.attrs = rows, {"errors": errors or {}}

    def to_dict(self, orient):
        assert orient == "records"
        return self.rows


def test_jobspy_rows_mapping_handles_nan():
    jobs = jobspy_adapter.rows_to_jobs(JOBSPY_ROWS, "indeed")
    assert len(jobs) == 2                        # row with NaN title is skipped
    a, b = jobs
    assert a.source == "jobspy:indeed" and a.job_type == "internship"
    assert (a.salary_min, a.salary_period, a.salary_currency) == (20000.0, "month", "INR")
    assert b.url == "https://acme.example/careers/2"      # direct link preferred
    assert b.is_remote and b.posted_at is None and b.description == ""
    assert b.salary_period == "month" and math.isclose(b.salary_min, 12000 * 52 / 12, rel_tol=1e-3)


def test_jobspy_scrape_site_passes_india_and_reports_errors():
    seen = {}

    def fake_scrape(**kwargs):
        seen.update(kwargs)
        return FakeFrame(JOBSPY_ROWS[:1], errors={"glassdoor": "403 blocked"})

    jobs, err = jobspy_adapter.scrape_site("glassdoor", "ml intern", "Delhi", scrape=fake_scrape)
    assert seen["country_indeed"] == "india" and seen["site_name"] == ["glassdoor"]
    assert len(jobs) == 1 and err == "403 blocked"


def test_jobspy_exception_does_not_raise():
    def boom(**kwargs):
        raise RuntimeError("layout changed")

    jobs, err = jobspy_adapter.scrape_site("naukri", "ml", "Delhi", scrape=boom)
    assert jobs == [] and "layout changed" in err
    assert jobspy_adapter.scrape_site("monster", "ml", "Delhi")[1].startswith("unsupported")


# ---------------------------------------------------------------- notices
def test_notice_watcher_finds_openings_only():
    html = (FIX / "notices_sample.html").read_text(encoding="utf-8")
    found = notices.parse_page(html, "https://www.drdo.gov.in/drdo/en/offerings/vacancies", "DRDO")
    urls = [n["url"] for n in found]
    assert urls == [
        "https://www.drdo.gov.in/drdo/sites/default/files/vacancy/advtCVRDE2026.pdf",
        "https://www.drdo.gov.in/drdo/sites/default/files/vacancy/dipas_jrf.pdf",
    ]                                            # annual report, nav, twitter, mailto all dropped
    cvrde = found[0]
    assert cvrde["is_pdf"] and "Paid Internship" in cvrde["title"]   # generic "View" replaced
    assert "15/06/2026" in cvrde["context"]


def test_notices_table_reports_only_new(tmp_path):
    db = Database(tmp_path / "t.sqlite3")
    html = (FIX / "notices_sample.html").read_text(encoding="utf-8")
    found = notices.parse_page(html, "https://www.drdo.gov.in/x", "DRDO")
    assert len(db.upsert_notices(found)) == 2
    assert db.upsert_notices(found) == []        # second run: nothing new
    db.set_notice_pdf_text(found[0]["id"], "Stipend Rs 5000")
    stored = {n["id"]: n for n in db.list_notices()}
    assert stored[found[0]["id"]]["pdf_text"] == "Stipend Rs 5000"
    db.close()


# ------------------------------------------------------------------ dedup
def _job(i, title, company, location, remote=False):
    return {"id": f"id{i:02d}", "title": title, "company": company,
            "location": location, "is_remote": remote}


def test_normalisers():
    assert norm_company("Acme Technologies Pvt. Ltd.") == norm_company("ACME") == "acme"
    assert norm_location("Bangalore, Karnataka").startswith("bengaluru")


def test_dedup_groups_same_job_across_portals():
    jobs = [
        _job(1, "Machine Learning Intern", "Acme Technologies Pvt Ltd", "Bengaluru"),
        _job(2, "Machine Learning Intern - 2026 (Hiring)", "ACME", "Bangalore, Karnataka, India"),
        _job(3, "Intern, Machine Learning", "Acme", "Remote", remote=True),
        _job(4, "Machine Learning Intern", "Acme", "Pune"),          # other city: different job
        _job(5, "Backend Intern", "Acme", "Bengaluru"),             # other role
        _job(6, "Machine Learning Intern", "Globex", "Bengaluru"),  # other company
        _job(7, "Machine Learning Intern", "", "Bengaluru"),        # no company: never merged
    ]
    g = group_duplicates(jobs)
    assert g["id01"] == g["id02"] == "id01"
    # the Remote copy matches both the Bengaluru group and the Pune job:
    # ambiguous, so it must NOT chain them together
    for other in ("id03", "id04", "id05", "id06", "id07"):
        assert g[other] == other


def test_dedup_remote_copy_joins_when_unambiguous():
    jobs = [
        _job(1, "Computer Vision Intern", "Initech", "Hyderabad"),
        _job(2, "Computer Vision Intern", "Initech India Pvt Ltd", "Hyderabad, Telangana"),
        _job(3, "Computer Vision Intern (Remote)", "Initech", "", remote=True),
    ]
    g = group_duplicates(jobs)
    assert g["id01"] == g["id02"] == g["id03"] == "id01"


def test_job_groups_table_counts_duplicates(tmp_path):
    db = Database(tmp_path / "t.sqlite3")
    jobs = [Job(source="s", source_id=str(i), title="ML Intern", company="Acme",
                url=f"https://x/{i}") for i in range(3)]
    db.upsert_jobs(jobs)
    ids = [j.id for j in jobs]
    db.save_groups({ids[0]: ids[0], ids[1]: ids[0], ids[2]: ids[2]})
    assert db.duplicate_count() == 1
    db.close()


def test_example_config_is_valid_json_and_linkedin_off():
    cfg = json.loads((Path(__file__).parents[1] / "config" / "sources.example.json").read_text())
    assert cfg["adzuna"]["enabled"] is False
    assert cfg["jobspy"]["linkedin_opt_in"] is False



def test_dedup_rejects_titles_that_only_add_words():
    # first live run: token_set_ratio scored these 100 and merged them
    jobs = [
        _job(1, "Software Engineer", "Stripe", "Bengaluru"),
        _job(2, "Software Engineer, Infrastructure", "Stripe", "Bengaluru"),
        _job(3, "Senior Software Engineer", "Stripe", "Bengaluru"),
        _job(4, "Account Executive", "Stripe", "New York"),
        _job(5, "Account Executive", "Stripe", "Newark"),   # "new" is not inside "newark"
        _job(6, "Account Executive", "Stripe", "San Francisco, CA"),
        _job(7, "Account Executive", "Stripe", "San Jose, CA"),   # same first word, other city
    ]
    g = group_duplicates(jobs)
    assert len(set(g.values())) == 7


def test_view_more_links_take_the_heading_as_title():
    html = """<div><h3>ADE Bengaluru invites applications for JRF in Machine Learning</h3>
    <a href="/drdo/en/vacancy/ade-jrf">View More</a></div>"""
    found = notices.parse_page(html, "https://www.drdo.gov.in/drdo/en/offerings/vacancies", "DRDO")
    assert found[0]["title"].startswith("ADE Bengaluru invites")