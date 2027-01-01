"""Day 7 fix batch: clean news text, one batch line, merged drives, stale
drives hidden, real match %, the paid-course warning and the News page
search box. Plain-Python tests run on Windows too; the page tests need
Streamlit (Ubuntu/WSL)."""
from __future__ import annotations

from datetime import date

import pytest

from jobfit import config
from jobfit.app import data as D
from jobfit.core import details as X
from jobfit.core.db import Database
from jobfit.core.schema import Job
from jobfit.sources.news import clean_post_text, post_closed

from .test_day7_app import _open, app, cards, project  # noqa: F401  (fixtures)

POST = """Amazon Off Campus Drive 2027 – SDE Intern
December 31, 2026 by Mahant
Join Our Official Telegram Channel for daily updates
Company Name: Amazon
Batch: 2027, 2028
Amazon is hiring SDE interns in Bengaluru. Work on real services with Python and Java.
Click here
Related Posts
Google Off Campus Drive 2027 – 2026 batch graduates, MBA"""


def test_clean_post_text_keeps_only_the_job():
    t = clean_post_text(POST, "Amazon Off Campus Drive 2027 – SDE Intern")
    assert t.splitlines() == ["Company Name: Amazon", "Batch: 2027, 2028",
                              "Amazon is hiring SDE interns in Bengaluru. Work on real services with Python and Java."]


def test_clean_post_text_leaves_normal_text_alone():
    text = "We build ML systems.\nYou know Python.\nApply by 10 Jan 2027."
    assert clean_post_text(text, "ML Intern") == text


def test_qualification_gives_one_batch_line():
    job = {"title": "x", "description": "B.Tech, 2027 batch or graduating in 2028; 2027 graduates welcome"}
    q = X.qualification(job)[0]
    assert q.count("batch") == 1 and "batch 2027/2028" in q and "B.Tech/B.E." in q


def _news(db, key, company, url, *, official=True, site="freshershunt.in", posted=None, desc="Python intern.",
          title="SDE Intern"):
    db.upsert_jobs([Job(f"news:{site.split('.')[0]}", key, title, company, url,
                        location="Bengaluru, India", description=desc, posted_at=posted,
                        raw={"via": key, "news_site": site, "post_title": "SDE Intern", "official_link": official})])


def test_same_drive_on_two_sites_is_shown_once(project):
    db, profile = _open()
    _news(db, "https://freshershunt.in/a/", "Acme", "https://careers.acme.com/job/1?src=fh")
    _news(db, "https://jobcode.in/a/", "Acme", "https://careers.acme.com/job/1/", site="jobcode.in")
    _news(db, "https://jobcode.in/c/", "Acme", "https://careers.acme.com/job/1", site="jobcode.in",
          title="Software Development Engineer Intern")
    _news(db, "https://jobcode.in/b/", "Beta", "https://jobcode.in/b/", official=False, site="jobcode.in")
    rows, _ = D.feed(db, profile, news="only", tech_only=False)
    acme = [r for r in rows if r["job"]["company"] == "Acme"]
    # same title+company (the ranker) and same company page under another title (merge_same_drives)
    assert len(acme) == 1
    own = acme[0]["job"]["raw"]["news_site"]
    others = {s for s, _ in acme[0]["also_via"]}
    assert others == {"freshershunt.in", "jobcode.in"} - {own}        # never "also on" its own site
    assert any(r["job"]["company"] == "Beta" for r in rows)          # post-only drives are never merged


def test_old_drives_without_a_closing_date_are_hidden(project):
    db, profile = _open()
    _news(db, "https://freshershunt.in/old/", "Oldco", "https://oldco.com/j", posted="2026-10-01")
    _news(db, "https://freshershunt.in/new/", "Newco", "https://newco.com/j", posted="2026-12-28")
    _news(db, "https://freshershunt.in/dl/", "Dlco", "https://dlco.com/j", posted="2026-10-01",
          desc="Python intern. Last date to apply: 15 January 2027.")
    today = date(2026, 12, 30)
    names = lambda rows: {r["job"]["company"] for r in rows}            # noqa: E731
    shown, _ = D.feed(db, profile, news="only", tech_only=False, today=today, stale_days=30)
    everything, _ = D.feed(db, profile, news="only", tech_only=False, today=today)
    assert names(shown) == {"Newco", "Dlco"}
    assert names(everything) == {"Oldco", "Newco", "Dlco"}


def test_stored_news_text_is_cleaned_when_shown(project):
    db, profile = _open()
    _news(db, "https://freshershunt.in/p/", "Acme", "https://acme.com/j", desc=POST)
    rows, _ = D.feed(db, profile, news="only", tech_only=False, with_description=True)
    text = rows[0]["job"]["description"]
    assert "Telegram" not in text and "Mahant" not in text and "Google" not in text


# ------------------------------------------------------------ pages (WSL)
def test_card_shows_the_model_score_and_paid_course_warning(app):
    db = Database(config.DB_PATH)
    db.upsert_jobs([Job("jobspy:naukri", "t1", "Graduate Trainee Program - Python", "Nucot", "https://x/t1",
                        location="Bengaluru, India")])
    db.close()
    at = app.run()
    assert not at.exception
    text = " ".join(cards(at))
    assert "Check before applying" in text
    # fixture scores are 0.50 ... 0.80: the "match" is the model's score, not the percentile
    assert ">80%<small>resume match" in text                          # best fixture score is 0.80
    assert ">100%<small>" not in text                                 # its percentile would be 100


def test_news_page_search_and_sort_on_the_page(app):
    db = Database(config.DB_PATH)
    _news(db, "https://freshershunt.in/a/", "Acme", "https://acme.com/j")
    _news(db, "https://freshershunt.in/b/", "Beta", "https://beta.com/j")
    db.close()
    at = app.run()
    at.sidebar.radio[0].set_value("News drives").run()
    assert not at.exception
    assert not any(s.label == "Sort by" for s in at.sidebar.selectbox)
    assert any(s.label == "Sort by" for s in at.selectbox)
    at.text_input(key="news_search").set_value("beta").run()
    shown = " ".join(cards(at))
    assert "Beta" in shown and "Acme" not in shown


CLOSED_POST = """December 30, 2026December 19, 2026 by Mahant 118 views
This drive has closed — applications are no longer accepted. Don't worry — new drives open every day.
See all live off-campus drives → or prepare with our free tools so you're ready for the next one.
Company Name: Oldco
Oldco hired Python interns in Pune."""


def test_glued_byline_views_and_site_promos_are_removed():
    t = clean_post_text(CLOSED_POST, "Oldco Off Campus Drive")
    assert t.splitlines() == ["Company Name: Oldco", "Oldco hired Python interns in Pune."]


def test_closed_phrases_and_normal_text():
    assert post_closed(CLOSED_POST)
    assert post_closed("Registrations are now closed.") and post_closed("No longer accepting applications")
    assert not post_closed("Work on closed-loop control and a closed beta. Applications open till 10 Jan.")


def test_drive_the_post_calls_closed_is_hidden(project):
    db, profile = _open()
    _news(db, "https://freshershunt.in/c/", "Oldco", "https://oldco.com/j", desc=CLOSED_POST)
    _news(db, "https://freshershunt.in/o/", "Openco", "https://openco.com/j")
    rows, _ = D.feed(db, profile, news="only", tech_only=False)
    assert {r["job"]["company"] for r in rows} == {"Openco"}