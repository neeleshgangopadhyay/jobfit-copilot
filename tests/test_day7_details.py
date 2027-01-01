"""Day 7: the facts on each job card (pay, apply-by, start, duration,
qualification, experience...) and the JobSpy description option."""
from __future__ import annotations

from datetime import date

import pytest

from jobfit.core import details as X
from jobfit.sources import jobspy_adapter

TODAY = date(2026, 12, 30)


def job(desc="", **kw):
    base = {"id": "j", "title": "ML Intern", "company": "Acme", "location": "Bengaluru, India",
            "description": desc, "source": "jobspy:naukri", "url": "https://x/1", "raw": {}}
    base.update(kw)
    return base


@pytest.mark.parametrize("n, want", [(999, "999"), (15000, "15,000"), (1250000, "12,50,000"), (100000, "1,00,000")])
def test_indian_digit_grouping(n, want):
    assert X.inr(n) == want


def test_pay_from_portal_and_text():
    assert X.pay(job(salary_min=15000, salary_max=15000, salary_period="month",
                     salary_currency="INR")) == ("₹15,000 /month", "portal")
    assert X.pay(job(salary_min=600000, salary_max=1000000, salary_period="year",
                     salary_currency="INR"))[0] == "₹6–10 LPA"
    assert X.pay(job(salary_min=120000, salary_max=150000, salary_period="year",
                     salary_currency="USD"))[0] == "$120,000–150,000 /year"
    assert X.pay(job("Stipend: Rs. 10,000 - 12,000 per month")) == ("₹10,000–12,000", "description")
    assert X.pay(job("This is an unpaid internship."))[0] == "Unpaid"
    assert X.pay(job("We value growth."))[0] == X.NOT_STATED


def test_apply_by_from_greenhouse_field_or_text():
    assert X.apply_by(job(raw={"application_deadline": "2027-01-15T23:59:00Z"})) == ("2027-01-15", "portal")
    assert X.apply_by(job("Apply by 20 January 2027. Joining soon."))[0] == "2027-01-20"
    assert X.apply_by(job("Last date to apply: 05/02/2027"))[0] == "2027-02-05"
    assert X.apply_by(job("Founded on 12/03/2015, we build AI."))[0] is None   # a date alone is not a deadline


def test_start_duration_qualification_experience():
    assert X.start(job("Start date: 1 Feb 2027"))[0] == "01 Feb 2027"
    assert X.start(job("Immediate joiners preferred"))[0] == "Immediately"
    assert X.start(job("", title="Summer 2027 Intern- Technical Support"))[0] == "Summer 2027"
    assert X.duration(job("This is a 6-month, full-time internship."))[0] == "6 months"
    assert X.duration(job("The internship program offers a 3 months paid internship"))[0] == "3 months"
    assert X.duration(job("Internship duration: three months"))[0] == "3 months"
    assert X.duration(job("You have 6 months of experience with Python"))[0] == X.NOT_STATED
    q = X.qualification(job("Pursuing B.Tech / M.Tech in CS, 2027 batch, CGPA above 7"))[0]
    assert "B.Tech/B.E." in q and "M.Tech/M.E." in q and "batch 2027" in q and "CGPA cut-off" in q
    assert X.qualification(job("Enrolled in a bachelor's degree program"))[0] == "Bachelor's"
    assert X.experience(job(raw={"experience_range": "0-1 Yrs"}))[0] == "0-1 years"
    assert X.experience(job(url="https://naukri.com/x-chennai-3-to-8-years-231226"))[0] == "3–8 years"
    assert X.experience(job("Freshers welcome"))[0] == "Fresher"


def test_work_mode_openings_posted_skills_summary():
    assert X.work_mode(job(raw={"work_from_home_type": "Hybrid"})) == "Hybrid"
    assert X.work_mode(job(location="Remote - India")) == "Remote"
    assert X.work_mode(job(raw={"workplaceType": "onsite"})) == "On-site"
    assert X.openings(job(raw={"vacancy_count": 4.0})) == 4
    assert X.openings(job("Job Type: Internship No of Vacancies: 03")) == 3
    assert X.posted(job(posted_at="2026-12-27"), TODAY)[1] == "3 days ago"
    assert X.posted(job(first_seen="2026-12-30T08:00:00"), TODAY)[1] == "seen today"
    assert X.skills(job(raw={"skills": "['Python', ' SQL ']"})) == ["Python", "SQL"]
    s = X.summary(job("**ML Intern**\n\n## About\nWe build *vision* models. " + "Long text. " * 60, title="ML Intern"))
    assert s.startswith("About We build vision models.") and s.endswith("…") and len(s) <= 262


def test_facts_bundle_and_days_left():
    f = X.facts(job("Apply by 2 January 2027. A 2-month internship.", job_type="internship",
                    salary_min=20000, salary_period="month", salary_currency="INR",
                    raw={"company_rating": "4.1"}), TODAY)
    assert f["pay"] == "₹20,000 /month" and f["apply_by"] == "2027-01-02" and f["days_left"] == 3
    assert f["duration"] == "2 months" and f["employment"] == "Internship" and f["rating"] == 4.1
    assert f["portal"] == "Naukri" and f["has_description"]
    assert X.facts(job(), TODAY)["start"] == X.NOT_STATED


def test_jobspy_asks_for_descriptions_when_supported():
    seen = {}

    def new_jobspy(site_name, search_term, location, results_wanted, hours_old, country_indeed,
                   verbose, fetch_description=False):
        seen["new"] = fetch_description
        return []

    def old_jobspy(site_name, search_term, location, results_wanted, hours_old, country_indeed, verbose):
        seen["old"] = True                       # would crash on an unknown keyword
        return []

    jobspy_adapter.scrape_site("naukri", "ml", "Delhi", scrape=new_jobspy, fetch_description=True)
    jobspy_adapter.scrape_site("naukri", "ml", "Delhi", scrape=old_jobspy, fetch_description=True)
    assert seen == {"new": True, "old": True}