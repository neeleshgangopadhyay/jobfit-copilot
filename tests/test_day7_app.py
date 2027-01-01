"""Day 7 tests: dashboard data (plain Python, Windows too) and the Streamlit
pages (only where Streamlit is installed, i.e. Ubuntu/WSL)."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from jobfit import config
from jobfit.app import data as D
from jobfit.core.db import Database
from jobfit.core.profile import load_profile
from jobfit.core.schema import Job
from jobfit.ml.fit.score import FIT_SCORES_SQL
from jobfit.ml.notices.classify import NOTICE_CLASSES_SQL
from jobfit.ml.ranker import store

TODAY = date(2026, 12, 30)
PROFILE = {
    "name": "N", "resume_path": "data/resume.txt", "keywords": ["ml intern"],
    "cities": ["Bengaluru"], "remote_ok": True, "job_types": ["internship"],
    "experience_years": 0, "salary_min": 15000, "salary_max": 0, "salary_currency": "INR",
    "salary_period": "month",
    "priorities": {"fit": 5, "salary": 2, "location": 2, "company": 1, "deadline": 2},
    "blocked_companies": []}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project: profile, resume, jobs with fit scores, notices."""
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "resume.txt").write_text("Python, SQL, machine learning. " * 10, encoding="utf-8")
    (tmp_path / "config" / "profile.json").write_text(json.dumps(PROFILE), encoding="utf-8")
    db_path = tmp_path / "data" / "j.sqlite3"
    d = Database(db_path)
    d.upsert_jobs([Job("jobspy:naukri", str(i), f"ML Intern {i}", f"Co{i}", f"https://x/{i}",
                       location="Bengaluru, India", description="python docker kubernetes")
                   for i in range(1, 7)]
                  + [Job("jobspy:naukri", "99", "Data Intern", "Other", "https://x/99",
                         location="Pune, India", description="python")])
    d.conn.executescript(FIT_SCORES_SQL + NOTICE_CLASSES_SQL)
    ids = sorted(j["id"] for j in d.list_jobs())
    d.conn.executemany("INSERT INTO fit_scores VALUES (?, 'rung3_bi_encoder', ?, ?, ?, '[]', 't')",
                       [(j, 0.5 + k / 20, json.dumps(["python"]), json.dumps(["docker", "communication"]))
                        for k, j in enumerate(ids)])
    d.upsert_notices([
        {"id": f"n{k}", "page_name": "DRDO", "page_url": "https://p", "url": f"https://p/{k}",
         "title": t, "context": ""} for k, t in enumerate(
            ["JRF at DEBEL [Last Date: 07/01/2027]", "Apprentices", "Old internship", "Consultant", "Undated JRF"])])
    d.conn.executemany("INSERT INTO notice_classes VALUES (?, ?, ?, ?, ?, 't')", [
        ("n0", "research_post", 1.0, "you", "2027-01-07"),
        ("n1", "internship", 0.8, "rung1_tfidf_softmax", "2026-12-31"),
        ("n2", "internship", 1.0, "you", "2026-12-01"),
        ("n3", "senior_or_retired", 1.0, "you", "2027-02-01"),     # not for students: hidden
        ("n4", "research_post", 0.9, "rung1_tfidf_softmax", None)])
    d.start_run("greenhouse:acme")
    d.conn.commit()
    d.close()
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", db_path)
    return tmp_path


def _open():
    return Database(config.DB_PATH), load_profile(config.CONFIG_DIR / "profile.json")


# --------------------------------------------------------------- feed
def test_feed_search_why_and_marks(project):
    db, profile = _open()
    rows, info = D.feed(db, profile)
    assert len(rows) == 7 and info["weights"]["fit"] == pytest.approx(5 / 12)
    top = rows[0]
    assert [w[0] for w in top["why"]] == ["fit", "salary", "location", "company", "freshness"]
    assert sum(p for _, _, p in top["why"]) == pytest.approx(top["prior"])
    assert top["matched"] == ["python"] and top["missing"] == ["docker"]     # soft skill dropped
    assert [r["job"]["title"] for r in D.feed(db, profile, search="data pune")[0]] == ["Data Intern"]

    D.mark(db, top, "skip")
    D.mark(db, rows[1], "save")
    shown = {r["job"]["id"] for r in D.feed(db, profile)[0]}
    assert top["job"]["id"] not in shown and rows[1]["job"]["id"] in shown
    assert db.get_application(rows[1]["job"]["id"])["status"] == "saved"
    D.unmark(db, top["job"]["id"])
    assert top["job"]["id"] in {r["job"]["id"] for r in D.feed(db, profile)[0]}
    db.close()


def test_technical_role_filter(project):
    from jobfit.ml.ranker.features import is_technical
    for t in ("Machine Learning, AI Intern", "Data Analyst Intern", "FDE Intern", "Python Developer Intern",
              "FPGA Intern", "Web Development Intern", "Security Researcher - Intern", "IT Intern",
              "Summer 2027 Intern- Technical Support"):
        assert is_technical(t), t
    for t in ("Sales Intern (AI or ML background)", "Customer Experience Intern", "Ui Ux Design Intern",
              "Talent Acquisition Intern", "Mis Intern/Data Management", "Data Entry Intern",
              "Graphic Design & AI Video Editing Intern", "Marketing Intern", "Intern"):
        assert not is_technical(t), t                 # a non-technical role wins over AI/ML words
    db, profile = _open()
    db.upsert_jobs([Job("jobspy:naukri", "50", "Sales Intern (AI or ML background)", "W",
                        "https://x/50", location="Bengaluru, India")])
    titles = lambda **kw: {r["job"]["title"] for r in D.feed(db, profile, **kw)[0]}
    assert "Sales Intern (AI or ML background)" not in titles()            # dashboard default
    assert "Sales Intern (AI or ML background)" in titles(tech_only=False)
    assert D.overview(db, TODAY) == {"saved": 0, "applied": 0, "skipped": 0,
                                     "notices_open": 2, "notices_soon": 1}
    db.close()


# ------------------------------------------------------------ notices
def test_notices_open_undated_closed(project):
    db, _ = _open()
    n = D.notices(db, TODAY)
    assert [d["id"] for d in n["open"]] == ["n1", "n0"]                 # soonest first
    assert [d["days_left"] for d in n["open"]] == [1, 8]
    assert [d["id"] for d in n["undated"]] == ["n4"]
    assert [d["id"] for d in n["closed"]] == ["n2"]
    assert n["counts"]["senior_or_retired"] == 1                        # counted, not listed
    db.conn.execute("DROP TABLE notice_classes")
    assert D.notices(db, TODAY) is None                                 # classify not run yet
    db.close()


def test_ics_calendar_file(project):
    db, _ = _open()
    text = D.ics(D.notices(db, TODAY)["open"], now=datetime(2026, 12, 30, 8, 0, tzinfo=timezone.utc))
    db.close()
    lines = text.split("\r\n")
    assert lines[0] == "BEGIN:VCALENDAR" and lines[-2] == "END:VCALENDAR" and text.endswith("\r\n")
    assert text.count("BEGIN:VEVENT") == 2 and "DTSTART;VALUE=DATE:20270107" in lines
    assert "DTEND;VALUE=DATE:20270108" in lines and "TRIGGER:-P2D" in lines
    assert "DTSTAMP:20261230T080000Z" in lines
    assert any(l.startswith("SUMMARY:Closes: JRF at DEBEL [Last Date: 07/01/2027]") for l in lines)
    assert D._ics_text("a,b;c\\d") == "a\\,b\\;c\\\\d"


# ------------------------------------------------------------ tracker
def test_tracker_status_notes_remove(project):
    db, profile = _open()
    rows, _ = D.feed(db, profile)
    D.mark(db, rows[0], "save")
    D.mark(db, rows[1], "applied")
    t = D.tracker(db)
    assert [r["status"] for r in t] == ["saved", "applied"]             # pipeline order
    D.set_status(db, rows[0]["job"]["id"], "interview", "round 1 on 5 Jan")
    got = {r["job_id"]: r for r in D.tracker(db)}[rows[0]["job"]["id"]]
    assert got["status"] == "interview" and got["notes"] == "round 1 on 5 Jan"
    with pytest.raises(ValueError):
        D.set_status(db, rows[0]["job"]["id"], "hired", "")
    D.remove_from_tracker(db, rows[1]["job"]["id"])
    assert len(D.tracker(db)) == 1
    assert len(store.marks(db)) == 2                                    # ranker marks untouched
    db.close()


# ----------------------------------------------- insights and sources
def test_insights_and_sources(project):
    db, profile = _open()
    rows, _ = D.feed(db, profile)
    ins = D.insights(db, profile, rows, project)
    assert ins["has_resume"] and ins["n_best"] == 7
    assert {g["skill"] for g in ins["gaps"]} >= {"docker", "kubernetes"}
    assert sum(n for _, n in ins["fit_hist"]) == 7 and len(ins["fit_hist"]) == 10
    assert ins["evaluation"]["days"] == 0
    s = D.sources(db)
    assert s["total"] == 7 and s["per_source"] == {"jobspy:naukri": 7}
    assert s["runs"][0]["state"] == "never finished"
    assert s["notice_pages"] == {"DRDO": 5}
    db.close()


# ------------------------------------------------------------ profile
def test_save_profile_checks_and_backs_up(project):
    path = config.CONFIG_DIR / "profile.json"
    assert D.save_profile(path, {"priorities": {"fit": 8, "salary": 1, "location": 2,
                                                "company": 1, "deadline": 2}}) == []
    assert load_profile(path).priorities["fit"] == 8
    assert json.loads(path.with_name("profile.json.bak").read_text())["priorities"]["fit"] == 5
    errors = D.save_profile(path, {"priorities": {"fit": -1}})
    assert errors and "fit" in errors[0]
    assert load_profile(path).priorities["fit"] == 8                    # bad edit not written
    assert D.block_company(path, "Co1") == [] and D.block_company(path, "co1") == []
    assert load_profile(path).blocked_companies == ["Co1"]             # no duplicates
    db, profile = _open()
    assert "Co1" not in {r["job"]["company"] for r in D.feed(db, profile)[0]}
    db.close()


# ------------------------------------------- the pages (Streamlit only)
APP = Path(__file__).resolve().parents[1] / "jobfit" / "app" / "streamlit_app.py"


@pytest.fixture
def app(project, tmp_path_factory):
    st_testing = pytest.importorskip("streamlit.testing.v1", exc_type=ImportError)
    # a wrapper script that points config at the temporary project first
    wrapper = tmp_path_factory.mktemp("app") / "run_app.py"
    wrapper.write_text(
        "from pathlib import Path\nfrom jobfit import config\n"
        f"config.CONFIG_DIR = Path({str(project / 'config')!r})\n"
        f"config.PROJECT_ROOT = Path({str(project)!r})\n"
        f"config.DB_PATH = Path({str(config.DB_PATH)!r})\n"
        f"p = {str(APP)!r}\n"
        "exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), {'__file__': p, '__name__': '__main__'})\n",
        encoding="utf-8")
    return st_testing.AppTest.from_file(str(wrapper), default_timeout=60)


def cards(at):
    return [m.value for m in at.markdown if 'class="jf-title"' in m.value and "jf-facts" in m.value]


def test_every_page_renders(app):
    at = app.run()
    assert at.sidebar.radio[0].value == "Feed"              # a profile exists: start on the feed
    for page in ("Setup", "Feed", "News drives", "Notices", "Tracker", "Insights", "Sources"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])


def test_first_run_opens_setup(app, project):
    (project / "config" / "profile.json").unlink()
    at = app.run()
    assert at.sidebar.radio[0].value == "Setup" and not at.exception
    assert any("Welcome" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("Feed").run()
    assert any("Start with Setup" in i.value for i in at.info)


def test_feed_buttons_change_the_database(app):
    at = app.run()
    assert "1. ML Intern" in cards(at)[0] and "resume match" in cards(at)[0]
    next(b for b in at.button if b.label == "Details").click().run()
    assert not at.exception and "About the job" in [h.value for h in at.subheader]
    at = app.run()
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception and "Saved</span>" in cards(at)[0]
    assert any(b.label == "Undo mark" for b in at.button)
    db = Database(config.DB_PATH)
    assert [m["action"] for m in store.marks(db)] == ["save"]
    db.close()
    at.sidebar.radio[0].set_value("Tracker").run()
    assert any("ML Intern" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Remove").click().run()
    assert any("Nothing tracked" in i.value for i in at.info)


def test_notice_links_survive_brackets_and_parentheses(app):
    db = Database(config.DB_PATH)
    db.conn.execute("UPDATE notices SET url = 'https://iitd/Advt (DR).pdf' WHERE id = 'n0'")
    db.conn.execute("UPDATE notice_classes SET end_date = '2099-01-01' WHERE notice_id = 'n0'")  # stays open
    db.conn.commit()
    db.close()
    at = app.run()
    at.sidebar.radio[0].set_value("Notices").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "JRF at DEBEL [Last Date: 07/01/2027]" in text                 # escaped, shown as text
    assert "https://iitd/Advt%20(DR).pdf" in [b.proto.url for b in at.get("link_button")]


def test_scraped_text_cannot_inject_html(app):
    db = Database(config.DB_PATH)
    db.conn.execute("UPDATE jobs SET title = '<img src=x onerror=alert(1)>ML Intern 9' "
                    "WHERE source_id = '6'")
    db.conn.commit()
    db.close()
    at = app.run()
    text = " ".join(cards(at))
    assert "<img" not in text and "&lt;img src=x onerror=alert(1)&gt;" in text


def test_setup_saves_resume_and_answers(project):
    rel, text = D.save_resume(("Python, PyTorch and SQL. " * 20).encode(), "cv.txt", project)
    assert rel == "data/resume.txt" and "pytorch" in D.resume_skills(text)
    with pytest.raises(ValueError, match="pdf or .txt"):
        D.save_resume(b"x", "cv.docx", project)
    with pytest.raises(ValueError, match="Almost no text"):
        D.save_resume(b"hi", "cv.txt", project)
    assert (project / "data" / "resume.txt").read_text().startswith("Python")   # old resume kept
    errors = D.save_setup(project / "config", {"cities": [], "keywords": ["ml intern"]})
    assert errors and "cities" in errors[0]
    assert D.save_setup(project / "config", {"name": "Neelesh", "cities": ["Bhopal"],
                                             "job_types": ["internship", "nonsense"]}) == []
    p = load_profile(project / "config" / "profile.json")
    assert p.name == "Neelesh" and p.cities == ["Bhopal"] and p.job_types == ["internship"]
    assert (project / "config" / "profile.json.bak").exists()
    assert D.rescore_command()[1:3] == ["-m", "jobfit.ml.fit.score"]


def test_feed_sort_filters_and_borrowed_description(project):
    db, profile = _open()
    db.upsert_jobs([
        Job("jobspy:naukri", "70", "Data Science Intern", "Paycorp", "https://x/70", location="Bengaluru, India",
            salary_min=30000, salary_max=30000, salary_period="month", salary_currency="INR",
            raw={"work_from_home_type": "Remote"}),
        Job("greenhouse:paycorp", "71", "Data Science Intern", "Paycorp", "https://x/71",
            location="Bangalore", description="A 6-month internship. Apply by 10 January 2027.")])
    rows, _ = D.feed(db, profile, today=TODAY)
    pay = next(r for r in rows if r["job"]["company"] == "Paycorp")
    assert pay["facts"]["duration"] == "6 months" and pay["facts"]["apply_by"] == "2027-01-10"
    by_pay = D.feed(db, profile, sort="Highest pay", today=TODAY)[0]
    assert by_pay[0]["job"]["company"] == "Paycorp"
    assert [r["job"]["company"] for r in D.feed(db, profile, min_pay=20000, today=TODAY)[0]] == ["Paycorp"]
    remote = D.feed(db, profile, modes=("Remote",), today=TODAY)[0]
    assert {r["facts"]["work_mode"] for r in remote} == {"Remote"}
    closed = D.feed(db, profile, today=date(2027, 2, 1))[0]
    assert "Paycorp" not in {r["job"]["company"] for r in closed}      # apply-by passed: hidden
    db.close()


def test_setup_company_radar_explains_unreadable_sites(app, project):
    (project / "config" / "sources.json").write_text(json.dumps(
        {"greenhouse": {"enabled": True, "boards": [{"token": "rubrik", "company": "Rubrik"}]}}), encoding="utf-8")
    at = app.run()
    at.sidebar.radio[0].set_value("Setup").run()
    next(t for t in at.text_input if t.label == "Careers link").set_value(
        "https://apply.careers.microsoft.com/careers").run()
    next(b for b in at.button if b.label == "Check this company").click().run()
    assert not at.exception and any("Eightfold" in w.value for w in at.warning)
    assert any("Companies you watch (1)" == x.label for x in at.expander)
    assert any("SERPAPI_API_KEY" in i.value for i in at.info)                # key goes in .env, not chat


def test_news_drives_page_shows_the_post_and_the_company_page(app):
    db = Database(config.DB_PATH)
    db.upsert_jobs([Job("news:freshershunt", "https://freshershunt.in/plum-internship-2027/",
                        "SDE Intern - Backend & AI", "Plum", "https://careers.kula.ai/plumhq/2740",
                        location="Bengaluru, India", description="A 6-month internship.",
                        raw={"via": "https://freshershunt.in/plum-internship-2027/"})])
    db.close()
    at = app.run()
    assert "Plum" not in " ".join(cards(at))                      # Feed leaves news out by default
    at.sidebar.radio[0].set_value("News drives").run()
    assert not at.exception
    assert any("Third-party source" in w.value for w in at.warning)
    urls = {b.label: b.proto.url for b in at.get("link_button")}
    assert urls["Read the post on freshershunt.in"] == "https://freshershunt.in/plum-internship-2027/"
    assert urls["Apply on the company page"] == "https://careers.kula.ai/plumhq/2740"


def test_news_drive_without_company_link_links_only_the_post(app):
    db = Database(config.DB_PATH)
    db.upsert_jobs([Job("news:freshershunt", "https://freshershunt.in/x-drive-2027/",
                        "Data Analyst Intern", "Xco", "https://freshershunt.in/x-drive-2027/",
                        location="Pune, India", raw={"via": "https://freshershunt.in/x-drive-2027/",
                                                     "official_link": False})])
    db.close()
    at = app.run()
    at.sidebar.radio[0].set_value("News drives").run()
    assert not at.exception
    urls = {b.label: b.proto.url for b in at.get("link_button")}
    assert urls == {"Open the post on freshershunt.in": "https://freshershunt.in/x-drive-2027/"}
    assert any("No company link in the post" in m.value for m in at.markdown)
    assert any("0 link to the company's own page, 1 only to the news post" in c.value for c in at.caption)


def test_setup_news_paging_form(app, project):
    from jobfit.sources import companies as C
    path = project / "config" / "sources.json"
    path.write_text("{}", encoding="utf-8")
    C.set_news_site(path, "Jobcode", True)
    at = app.run()
    at.sidebar.radio[0].set_value("Setup").run()
    assert any("How far back to read the news sites (now: 100 pages" in x.label for x in at.expander)
    next(n for n in at.number_input if n.label == "List pages per category").set_value(30)
    next(b for b in at.button if b.label == "Save").click().run()
    assert not at.exception and C.news_paging(path)["max_pages"] == 30