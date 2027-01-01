"""Day 7b: company radar (hiring-system detection, SmartRecruiters) and
off-campus news posts that must link to the company's own page."""
from __future__ import annotations

import json
from datetime import date

import pytest

from jobfit.collect import _job_plans
from jobfit.core.db import Database
from jobfit.core.details import facts
from jobfit.core.profile import Profile
from jobfit.sources import companies as C
from jobfit.sources import news, smartrecruiters as SR
from jobfit.sources.http import FetchError


# ----------------------------------------------------------- detection
@pytest.mark.parametrize("url, kind, entry", [
    ("https://boards.greenhouse.io/rubrik", "greenhouse", {"token": "rubrik"}),
    ("job-boards.greenhouse.io/Databricks/jobs/123", "greenhouse", {"token": "databricks"}),
    ("https://boards-api.greenhouse.io/v1/boards/mongodb/jobs", "greenhouse", {"token": "mongodb"}),
    ("https://jobs.lever.co/cred/abc-123", "lever", {"site": "cred"}),
    ("https://jobs.ashbyhq.com/sarvam", "ashby", {"board": "sarvam"}),
    ("https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/x", "workday",
     {"tenant": "nvidia", "wd": "wd5", "site": "NVIDIAExternalCareerSite"}),
    ("https://salesforce.wd12.myworkdayjobs.com/External_Career_Site", "workday",
     {"tenant": "salesforce", "wd": "wd12", "site": "External_Career_Site"}),
    ("https://careers.smartrecruiters.com/Visa", "smartrecruiters", {"company_id": "Visa"}),
    ("https://jobs.smartrecruiters.com/Bosch/744000012345", "smartrecruiters", {"company_id": "Bosch"}),
])
def test_detect_known_systems(url, kind, entry):
    assert C.detect(url) == {"kind": kind, "entry": entry}


def test_detect_explains_what_it_cannot_read():
    ms = C.detect("https://apply.careers.microsoft.com/careers?domain=microsoft.com")
    assert ms["kind"] is None and "Eightfold" in ms["why"] and "Google Jobs" in ms["why"]
    other = C.detect("https://www.flipkartcareers.com/")
    assert other["kind"] is None and "that job's link" in other["why"]


# ------------------------------------------------------ SmartRecruiters
LIST = {"offset": 0, "limit": 100, "totalFound": 3, "content": [
    {"id": "1", "name": "Data Science Intern", "releasedDate": "2026-12-20T10:00:00.000Z",
     "company": {"identifier": "Visa", "name": "Visa"},
     "location": {"city": "Bengaluru", "region": "KA", "country": "in", "remote": False},
     "typeOfEmployment": {"label": "Internship"}, "experienceLevel": {"label": "Entry Level"}},
    {"id": "2", "name": "ML Intern", "location": {"city": "Austin", "country": "us"}},
    {"id": "3", "name": "AI Intern", "location": {"city": "", "country": "in", "remote": True},
     "typeOfEmployment": {"label": "Internship"}}]}
DETAIL = {"postingUrl": "https://jobs.smartrecruiters.com/Visa/1-data-science-intern",
          "jobAd": {"sections": {"jobDescription": {"title": "Job Description",
                                                    "text": "<p>A <b>6-month</b> internship. Apply by 15 January 2027.</p>"},
                                 "qualifications": {"title": "Qualifications", "text": "<ul><li>Pursuing B.Tech</li></ul>"}}}}


def test_smartrecruiters_keeps_india_and_reads_details():
    calls = []

    def fake_get(url, cache_dir=None):
        calls.append(url)
        if url.endswith("/postings/1"):
            return DETAIL, False
        if url.endswith("/postings/3"):
            raise FetchError("HTTP 404")
        return LIST, False

    jobs, seen = SR.fetch_company("Visa", "Visa", delay=0, get=fake_get)
    assert seen == 3 and [j.source_id for j in jobs] == ["1", "3"]           # Austin dropped
    j = jobs[0]
    assert j.source == "smartrecruiters:Visa" and j.url == DETAIL["postingUrl"]
    assert j.job_type == "internship" and "6-month" in j.description and "B.Tech" in j.description
    assert j.location == "Bengaluru, KA, IN"
    assert jobs[1].description == "" and jobs[1].is_remote                  # detail failed: kept, no text
    assert "q=intern&limit=100&offset=0" in calls[0]
    f = facts(j.to_row() | {"raw": j.raw}, date(2026, 12, 30))
    assert f["experience"] == "Entry Level" and f["apply_by"] == "2027-01-15" and f["duration"] == "6 months"


# --------------------------------------------------------------- news
LIST_HTML = """<html><body><nav><a href="/category/x/">Cat</a></nav>
<article><h2><a href="https://freshershunt.in/metlife-off-campus-drive-2027/">MetLife Off Campus Drive 2027 |
Software Engineer I (AI) | Hyderabad</a></h2><p>December 29, 2026 by Mahant</p>
<a href="https://freshershunt.in/metlife-off-campus-drive-2027/"><img src="x.jpg"></a></article>
<article><h2><a href="/scam-drive-2027/">QuickCash Hiring Data Entry | Remote</a></h2></article>
<h2><a href="https://freshershunt.in/off-campus-drive/page/2/">Older posts</a></h2>
<h2><a href="https://other.site/x">External</a></h2></body></html>"""

POST_HTML = """<html><head><title>MetLife Off Campus Drive 2027 - Freshershunt</title></head><body>
<header><a href="https://telegram.me/freshershunt">Join Telegram</a></header>
<article><h1>MetLife Off Campus Drive 2027 | Software Engineer I (AI) | Hyderabad</h1>
<table><tr><td>Company</td><td>MetLife</td></tr><tr><td>Role</td><td>Software Engineer I (AI)</td></tr>
<tr><td>Location</td><td>Hyderabad, Telangana</td></tr><tr><td>Experience</td><td>Not stated</td></tr>
<tr><td>Degree and batch</td><td>B.E/B.Tech, 2025/2026 batch</td></tr>
<tr><td>Last date</td><td>15 January 2027</td></tr></table>
<p>Join our <a href="https://telegram.me/freshershunt">Telegram channel</a> and
<a href="https://play.google.com/store/apps/details?id=x">app</a>.</p>
<ol><li>Open the <a href="https://www.metlifecareers.com/en_US/ml/JobDetail/Software-Engineer-I/21680">official
MetLife job page</a>.</li></ol><a href="#">Apply on official portal</a></article>
<footer><a href="https://www.youtube.com/@freshershunt"></a></footer></body></html>"""

SCAM_HTML = """<html><body><article><h1>QuickCash Hiring Data Entry | Remote</h1>
<p>Send your details on <a href="https://wa.me/919999999999">WhatsApp</a> or
<a href="https://bit.ly/xyz">apply here</a>.</p></article></body></html>"""


def test_post_links_and_official_link():
    links = news.post_links(LIST_HTML, "https://freshershunt.in/off-campus-drive/")
    assert links == ["https://freshershunt.in/metlife-off-campus-drive-2027/",
                     "https://freshershunt.in/scam-drive-2027/"]                 # no pages, no external
    job = news.parse_post(POST_HTML, links[0], "Freshershunt")
    assert job.url.startswith("https://www.metlifecareers.com/")                  # not telegram/app/#
    assert (job.company, job.title) == ("MetLife", "Software Engineer I (AI)")
    assert job.location == "Hyderabad, Telangana, India" and job.source == "news:freshershunt"
    f = facts(job.to_row() | {"raw": job.raw}, date(2026, 12, 30))
    assert f["apply_by"] == "2027-01-15" and f["apply_by_source"] == "news post"
    assert f["qualification"] == "B.E/B.Tech, 2025/2026 batch"
    assert f["experience"] == "Not stated"                    # the post's "Not stated" is not a value
    assert f["portal"] == "Freshershunt (news post)" and f["via"] == links[0]
    assert job.raw["official_link"] is True
    # no company link: kept, but its link is the post itself and it is marked
    scam = news.parse_post(SCAM_HTML, "https://freshershunt.in/scam-drive-2027/", "Freshershunt")
    assert scam.url == "https://freshershunt.in/scam-drive-2027/" and scam.raw["official_link"] is False


def test_news_fetch_obeys_robots_skips_known_and_drops_unofficial():
    pages = {"https://freshershunt.in/robots.txt": "User-agent: *\nDisallow: /feed/\nDisallow: /secret/\n",
             "https://freshershunt.in/off-campus-drive-jobs/": LIST_HTML,
             "https://freshershunt.in/metlife-off-campus-drive-2027/": POST_HTML,
             "https://freshershunt.in/scam-drive-2027/": SCAM_HTML}
    asked = []

    def fake_get(url, cache_dir=None, ttl_hours=12):
        asked.append(url)
        if url not in pages:
            raise FetchError(f"HTTP 404 from {url}")         # past the last list page
        return pages[url], False

    # the old address is moved to the archive whose pages work (see news.MOVED)
    site = {"name": "Freshershunt", "list_url": "https://freshershunt.in/off-campus-drive/", "max_posts": 5}
    lines = []
    jobs = news.fetch_site(site, set(), delay=0, get=fake_get, progress=lines.append)
    assert [(j.company, j.raw["official_link"]) for j in jobs] == [("MetLife", True), ("QuickCash", False)]
    assert "1 with the company's own link, 1 with only the news post" in lines[0]
    asked.clear()
    news.fetch_site(site, {"https://freshershunt.in/metlife-off-campus-drive-2027/"}, delay=0, get=fake_get)
    assert "https://freshershunt.in/metlife-off-campus-drive-2027/" not in asked  # already stored
    blocked = dict(site, list_url="https://freshershunt.in/feed/")
    pages["https://freshershunt.in/feed/"] = LIST_HTML
    with pytest.raises(FetchError, match="robots.txt"):
        news.fetch_site(blocked, set(), delay=0, get=fake_get)


# ------------------------------------------------------- sources.json
@pytest.fixture
def sources(tmp_path):
    p = tmp_path / "sources.json"
    p.write_text(json.dumps({"greenhouse": {"enabled": True, "boards": [{"token": "rubrik", "company": "Rubrik"}]},
                             "google_jobs": {"enabled": False}}), encoding="utf-8")
    return p


def test_add_remove_watch_and_switches(sources, tmp_path):
    assert "already" in C.add(sources, "greenhouse", {"token": "RUBRIK", "company": "Rubrik"})
    assert "Added NVIDIA" in C.add(sources, "workday", {"tenant": "nvidia", "wd": "wd5",
                                                        "site": "NVIDIAExternalCareerSite", "company": "NVIDIA"})
    C.add(sources, "smartrecruiters", {"company_id": "Visa", "company": "Visa"})
    data = json.loads(sources.read_text())
    assert data["workday"]["enabled"] and data["smartrecruiters"]["search_texts"] == ["intern"]
    assert {w["company"] for w in C.watched(sources)} == {"Rubrik", "NVIDIA", "Visa"}
    assert (tmp_path / "sources.json.bak").exists()
    C.remove(sources, "greenhouse", {"token": "rubrik"})
    assert "Rubrik" not in {w["company"] for w in C.watched(sources)}
    assert not C.news_enabled(sources)
    C.set_news(sources, True)
    assert C.news_enabled(sources) and json.loads(sources.read_text())["news"]["sites"][0]["name"] == "Freshershunt"
    env = tmp_path / ".env"
    assert C.google_jobs_status(sources, env) == "needs key"
    env.write_text("SERPAPI_API_KEY=\n", encoding="utf-8")
    assert C.google_jobs_status(sources, env) == "needs key"                   # empty value is no key
    env.write_text("SERPAPI_API_KEY=abc123\n", encoding="utf-8")
    assert C.google_jobs_status(sources, env) == "off"
    C.set_google_jobs(sources, True)
    assert C.google_jobs_status(sources, env) == "on"


def test_check_reports_counts_and_errors(monkeypatch):
    from jobfit.core.schema import Job
    monkeypatch.setattr(C.greenhouse, "fetch", lambda boards, cache_dir=None: [
        Job("greenhouse:x", "1", "ML Intern", "X", "https://x/1", location="Bengaluru, India"),
        Job("greenhouse:x", "2", "ML Intern", "X", "https://x/2", location="Berlin")])
    res = C.check("greenhouse", {"token": "x"})
    assert res == {"ok": True, "jobs": 2, "india": 1, "examples": ["ML Intern | Bengaluru, India"]}

    def boom(boards, cache_dir=None):
        raise FetchError("HTTP 404 from boards-api")
    monkeypatch.setattr(C.greenhouse, "fetch", boom)
    assert C.check("greenhouse", {"token": "nope"}) == {"ok": False, "error": "HTTP 404 from boards-api"}


def test_collect_plans_include_new_sources():
    db = Database(":memory:")
    profile = Profile(name="N", resume_path="r.txt", keywords=["ml"], cities=["Delhi"])
    plans = _job_plans(db, {"smartrecruiters": {"enabled": True, "boards": [{"company_id": "Visa"}]},
                            "news": {"enabled": True, "sites": [{"name": "F", "list_url": "https://f.in/x/"}]}},
                       profile)
    assert [n for n, _ in plans] == ["smartrecruiters", "news"]
    db.close()


def test_news_jobs_rank_as_employer_pages_and_are_searchable(tmp_path):
    from jobfit.app import data as D
    from jobfit.core.schema import Job
    from jobfit.ml.ranker.features import company_feature
    assert company_feature({"source": "news:freshershunt"}) == 1.0
    assert company_feature({"source": "news:freshershunt", "raw": {"official_link": False}}) == 0.5
    assert company_feature({"source": "jobspy:naukri"}) == 0.5
    db = Database(":memory:")
    db.upsert_jobs([Job("news:freshershunt", "https://freshershunt.in/plum-internship-2027/",
                        "SDE Intern", "Plum", "https://careers.kula.ai/plumhq/1", location="Bengaluru, India"),
                    Job("jobspy:naukri", "1", "SDE Intern", "Other", "https://x/1", location="Bengaluru, India")])
    profile = Profile(name="N", resume_path="r.txt", keywords=["sde intern"], cities=["Bengaluru"])
    for word in ("freshershunt", "news"):
        assert [r["job"]["company"] for r in D.feed(db, profile, search=word)[0]] == ["Plum"]
    db.close()


def test_feed_can_leave_out_or_show_only_news():
    from jobfit.app import data as D
    from jobfit.core.schema import Job
    db = Database(":memory:")
    db.upsert_jobs([Job("news:freshershunt", "https://freshershunt.in/plum-internship-2027/",
                        "SDE Intern", "Plum", "https://careers.kula.ai/plumhq/1", location="Bengaluru, India",
                        raw={"via": "https://freshershunt.in/plum-internship-2027/"}),
                    Job("greenhouse:acme", "1", "SDE Intern", "Acme", "https://x/1", location="Bengaluru, India")])
    profile = Profile(name="N", resume_path="r.txt", keywords=["sde intern"], cities=["Bengaluru"])
    companies = lambda mode: sorted(r["job"]["company"] for r in D.feed(db, profile, news=mode)[0])
    assert companies("include") == ["Acme", "Plum"]
    assert companies("exclude") == ["Acme"]
    assert companies("only") == ["Plum"]
    with pytest.raises(ValueError):
        D.feed(db, profile, news="maybe")
    db.close()


# ------------------------------------------------------------ Jobcode
# Shaped like jobcode.in (31 Dec 2026): titles in <h3> on category pages, a
# "Recent Posts" sidebar in <h2>, a Particulars | Details table, the apply
# link as "Apply Link", and WhatsApp/Telegram share and join links around it.
JC_INTERNSHIPS = """<html><body><main>
<a href="https://jobcode.in/category/internships/">Internships</a>
<h3><a href="https://jobcode.in/paypal-machine-learning-internship-ai-ml-intern-recruitment/">PayPal Machine
Learning Internship | AI/ML Intern Recruitment</a></h3>
<a href="https://jobcode.in/paypal-machine-learning-internship-ai-ml-intern-recruitment/"><img src="t.jpg"></a>
<h3><a href="https://jobcode.in/software-engineer-internship-at-ge-vernova/">Software Engineer Internship at
GE Vernova</a></h3>
<a href="https://jobcode.in/category/internships/page/2/">2</a></main>
<aside><h2><a href="https://jobcode.in/barclays-software-engineer-recruitment-apply-now/">Barclays Software
Engineer Recruitment</a></h2></aside></body></html>"""
JC_JOBS = """<html><body><h3><a href="https://jobcode.in/barclays-software-engineer-recruitment-apply-now/">Barclays
Software Engineer Recruitment</a></h3></body></html>"""
JC_POST = """<html><head><title>PayPal Machine Learning Internship | AI/ML Intern Recruitment - Jobcode</title></head>
<body><header><a href="https://chat.whatsapp.com/jobcodeteam">Join WhatsApp</a>
<a href="https://t.me/jobcodeteam">Join Telegram</a></header>
<h1>PayPal Machine Learning Internship | AI/ML Intern Recruitment</h1>
<div class="share"><a href="https://api.whatsapp.com/send?text=x">WhatsApp</a>
<a href="https://telegram.me/share/url?url=x">Telegram</a><a href="https://www.linkedin.com/shareArticle?x">in</a></div>
<div class="entry-content"><p>PayPal is hiring machine learning interns.</p>
<table><tr><th>Particulars</th><th>Details</th></tr>
<tr><td>Company</td><td>PayPal</td></tr><tr><td>Job Role</td><td>Machine Learning Intern</td></tr>
<tr><td>Job Location</td><td>Bangalore</td></tr>
<tr><td>Educational Qualification</td><td>Pursuing B.Tech/M.Tech in CS or related</td></tr>
<tr><td>Salary</td><td>Not disclosed</td></tr><tr><td>Official Apply Link</td><td>Available below</td></tr></table>
<p><a href="https://paypal.eightfold.ai/careers/job/274903">Apply Link</a></p></div>
<footer><a href="https://jobcode.in/category/remote/">Remote</a></footer></body></html>"""


def test_jobcode_lists_both_categories_and_reads_the_table():
    pages = {"https://jobcode.in/robots.txt": "User-agent: *\nDisallow: /wp-admin/\nAllow: /wp-admin/admin-ajax.php\n",
             "https://jobcode.in/category/internships/": JC_INTERNSHIPS,
             "https://jobcode.in/category/jobs/": JC_JOBS,
             "https://jobcode.in/paypal-machine-learning-internship-ai-ml-intern-recruitment/": JC_POST,
             "https://jobcode.in/software-engineer-internship-at-ge-vernova/": "<html><h1>GE</h1></html>",
             "https://jobcode.in/barclays-software-engineer-recruitment-apply-now/": "<html><h1>B</h1></html>"}
    def fake_get(url, cache_dir=None, ttl_hours=12):
        if url not in pages:
            raise FetchError(f"HTTP 404 from {url}")         # past the last list page
        return pages[url], False
    site = C.NEWS_SITES["Jobcode"]
    lines = []
    jobs = news.fetch_site(site, set(), delay=0, get=fake_get, progress=lines.append)
    assert [j.source_id.rsplit("/", 2)[1] for j in jobs] == [          # both pages, sidebar copy once
        "paypal-machine-learning-internship-ai-ml-intern-recruitment",
        "software-engineer-internship-at-ge-vernova", "barclays-software-engineer-recruitment-apply-now"]
    j = jobs[0]
    assert (j.company, j.title, j.source) == ("PayPal", "Machine Learning Intern", "news:jobcode")
    assert j.url == "https://paypal.eightfold.ai/careers/job/274903"   # not WhatsApp/Telegram/LinkedIn
    assert j.location == "Bangalore, India" and j.raw["official_link"] is True
    f = facts(j.to_row() | {"raw": j.raw}, date(2026, 12, 31))
    assert f["qualification"].startswith("Pursuing B.Tech/M.Tech") and f["portal"] == "Jobcode (news post)"
    assert "1 with the company's own link, 2 with only the news post" in lines[0]


def test_news_site_switches(sources):
    assert C.news_sites(sources) == {"Freshershunt": False, "Jobcode": False}
    C.set_news_site(sources, "Jobcode", True)
    assert C.news_sites(sources) == {"Freshershunt": False, "Jobcode": True}
    C.set_news_site(sources, "Freshershunt", True)
    sec = json.loads(sources.read_text())["news"]
    assert sec["enabled"] and [s["name"] for s in sec["sites"]] == ["Jobcode", "Freshershunt"]
    C.set_news_site(sources, "Jobcode", False)
    C.set_news_site(sources, "Freshershunt", False)
    assert not json.loads(sources.read_text())["news"]["enabled"]
    with pytest.raises(ValueError):
        C.set_news_site(sources, "Nowhere", True)


# ------------------------------------------------------ paging back
def _list(urls):
    return "<html>" + "".join(f'<h2><a href="{u}">post</a></h2>' for u in urls) + "</html>"


def _post(day, n):
    return (f'<html><head><meta property="article:published_time" content="{day}T09:30:00+05:30">'
            f'</head><body><article><h1>Acme{n} Off Campus Drive | Data Analyst | Pune</h1>'
            f'<a href="https://careers.acme{n}.com/jobs/{n}">Apply Link</a></article></body></html>')


def test_backfill_walks_back_until_old_drives_then_reads_only_new():
    base = "https://news.example/drives/"
    days = ["2026-12-30", "2026-12-29", "2026-12-20", "2026-12-10",        # page 1
            "2026-12-01", "2026-11-25", "2026-11-01", "2026-10-01",        # page 2: last two are old
            "2026-09-01", "2026-08-01", "2026-07-01", "2026-06-01"]        # page 3: all old
    posts = [f"https://news.example/p{i}/" for i in range(12)]
    pages = {"https://news.example/robots.txt": "User-agent: *\nDisallow: /wp-admin/\n",
             base: _list(posts[0:4]), base + "page/2/": _list(posts[4:8]), base + "page/3/": _list(posts[8:12])}
    pages.update({u: _post(days[i], i) for i, u in enumerate(posts)})
    asked = []

    def get(url, cache_dir=None, ttl_hours=12):
        asked.append(url)
        if url not in pages:
            raise FetchError("HTTP 404")
        return pages[url], False

    site = {"name": "Demo", "list_url": base, "max_pages": 100, "max_age_days": 45, "backfill_posts": 200}
    state, lines = {}, []
    jobs = news.fetch_site(site, set(), delay=0, get=get, progress=lines.append, state=state,
                           today=date(2026, 12, 31))
    # 45 days back from 31 Dec is 16 Nov: p0..p5 kept, p6..p8 old (3 in a row) -> stop
    assert [j.source_id for j in jobs] == posts[:6]
    assert jobs[0].posted_at == "2026-12-30" and jobs[0].url == "https://careers.acme0.com/jobs/0"
    assert base + "page/4/" in asked                       # read until the pages ended (404)
    assert posts[9] not in asked                           # stopped after three old drives in a row
    assert state == {"backfilled": {"Demo": {"date": "2026-12-31", "lists": [base]}}}
    assert "backfill finished" in lines[0]
    assert "3 older than 45 days skipped" in lines[0]

    # next day: one new post on top; only page 1 is read and only the new post fetched
    pages[base] = _list(["https://news.example/new/"] + posts[0:3])
    pages["https://news.example/new/"] = _post("2026-12-31", 99)
    asked.clear()
    more = news.fetch_site(site, {j.source_id for j in jobs}, delay=0, get=get, state=state,
                           today=date(2027, 1, 1))
    assert [j.source_id for j in more] == ["https://news.example/new/"]
    assert base + "page/2/" not in asked and posts[3] not in asked


def test_backfill_cap_continues_at_the_next_run():
    base = "https://news.example/drives/"
    posts = [f"https://news.example/q{i}/" for i in range(6)]
    pages = {"https://news.example/robots.txt": "", base: _list(posts[:3]), base + "page/2/": _list(posts[3:])}
    pages.update({u: _post("2026-12-30", i) for i, u in enumerate(posts)})
    get = lambda url, cache_dir=None, ttl_hours=12: (pages[url], False) if url in pages else (_ for _ in ()).throw(
        FetchError("HTTP 404"))
    site = {"name": "Demo", "list_url": base, "max_pages": 100, "backfill_posts": 2}
    state, lines = {}, []
    first = news.fetch_site(site, set(), delay=0, get=get, progress=lines.append, state=state,
                            today=date(2026, 12, 31))
    assert len(first) == 2 and state["backfilled"] == {} and "continues at the next collect" in lines[0]
    known = {j.source_id for j in first}
    second = news.fetch_site(site, known, delay=0, get=get, state=state, today=date(2026, 12, 31))
    assert [j.source_id for j in second] == posts[2:4]     # carries on where the first run stopped


def test_published_date_and_paging_settings(sources):
    assert news.published_date("2026-12-29T10:15:00+05:30") == "2026-12-29"
    assert news.published_date("Dec 29") is None and news.published_date(None) is None
    assert news.page_url("https://jobcode.in/category/jobs/", 1) == "https://jobcode.in/category/jobs/"
    assert news.page_url("https://jobcode.in/category/jobs/", 7) == "https://jobcode.in/category/jobs/page/7/"
    C.set_news_site(sources, "Freshershunt", True)
    assert C.news_paging(sources)["max_pages"] == 100
    C.set_news_paging(sources, max_pages=40, max_age_days=60)
    site = json.loads(sources.read_text())["news"]["sites"][0]
    assert (site["max_pages"], site["max_age_days"]) == (40, 60)
    with pytest.raises(ValueError):
        C.set_news_paging(sources, pages=3)


def test_collect_keeps_the_backfill_state(monkeypatch):
    import jobfit.collect as collect
    db = Database(":memory:")
    seen = []

    def fake_fetch(sites, known, cache_dir=None, delay=2.0, progress=None, state=None):
        seen.append(json.loads(json.dumps(state)))
        state.setdefault("backfilled", {})["Freshershunt"] = "2026-12-31"
        return []
    monkeypatch.setattr(collect.news, "fetch", fake_fetch)
    nw = {"enabled": True, "sites": [C.NEWS_SITES["Freshershunt"]]}
    collect._news_with_state(db, nw, set())
    collect._news_with_state(db, nw, set())
    assert seen == [{}, {"backfilled": {"Freshershunt": "2026-12-31"}}]
    db.close()


def test_paging_follows_the_sites_next_link_and_notices_repeats():
    base = "https://news.example/jobs/"
    p1 = _list(["https://news.example/a/"]) .replace("</html>", '<a href="/jobs/page/2/">Older posts</a></html>')
    p2 = _list(["https://news.example/b/"])
    pages = {"https://news.example/robots.txt": "", base: p1, base + "page/2/": p2,
             "https://news.example/a/": _post("2026-12-30", 1), "https://news.example/b/": _post("2026-12-29", 2)}
    get = lambda url, cache_dir=None, ttl_hours=12: (pages[url], False) if url in pages else (_ for _ in ()).throw(
        FetchError("HTTP 404"))
    assert news.next_page(p1, base, 1) == base + "page/2/"
    jobs = news.fetch_site({"name": "D", "list_url": base}, set(), delay=0, get=get, today=date(2026, 12, 31))
    assert [j.source_id for j in jobs] == ["https://news.example/a/", "https://news.example/b/"]

    # a list whose page 2 repeats page 1 (Freshershunt's old address): stop and say so
    same = {"https://news.example/robots.txt": "", base: p2, base + "page/2/": p2,
            "https://news.example/b/": _post("2026-12-29", 2)}
    get2 = lambda url, cache_dir=None, ttl_hours=12: (same[url], False)
    lines = []
    jobs = news.fetch_site({"name": "D", "list_url": base}, set(), delay=0, get=get2, progress=lines.append,
                           today=date(2026, 12, 31))
    assert len(jobs) == 1 and "2 list pages" in lines[0] and "same posts on page 2" in lines[0]


def test_old_backfill_state_and_moved_address_start_again():
    assert news.list_urls({"list_url": "https://freshershunt.in/off-campus-drive/"}) == [
        "https://freshershunt.in/off-campus-drive-jobs/"]
    base = "https://news.example/jobs/"
    pages = {"https://news.example/robots.txt": "", base: _list(["https://news.example/a/"]),
             "https://news.example/a/": _post("2026-12-30", 1)}
    get = lambda url, cache_dir=None, ttl_hours=12: (pages[url], False) if url in pages else (_ for _ in ()).throw(
        FetchError("HTTP 404"))
    state = {"backfilled": {"D": "2026-12-31"}}                 # written by the first paging version
    lines = []
    news.fetch_site({"name": "D", "list_url": base}, set(), delay=0, get=get, progress=lines.append,
                    state=state, today=date(2027, 1, 1))
    assert "backfill finished" in lines[0] and state["backfilled"]["D"]["lists"] == [base]


def test_pruning_a_classified_notice_does_not_break_the_foreign_key():
    from jobfit.ml.notices.classify import NOTICE_CLASSES_SQL
    db = Database(":memory:")
    db.upsert_notices([{"id": f"n{i}", "page_name": "DRDO", "page_url": "https://p", "url": f"https://p/{i}",
                        "title": f"T{i}", "context": ""} for i in range(3)])
    db.conn.executescript(NOTICE_CLASSES_SQL)
    db.conn.execute("INSERT INTO notice_classes VALUES ('n1', 'internship', 1.0, 'you', NULL, 't')")
    db.conn.commit()
    assert db.prune_notices("https://p", {"n0"}) == 2          # n1 has a class row: used to crash
    assert [n["id"] for n in db.list_notices()] == ["n0"]
    assert db.conn.execute("SELECT COUNT(*) FROM notice_classes").fetchone()[0] == 0
    db.close()


def test_jobspy_site_stops_searching_when_it_asks_for_a_captcha(monkeypatch):
    import jobfit.collect as collect
    calls = []

    def fake_scrape(site, kw, city, **kw2):
        calls.append((kw, city))
        return [], "response status code 406 (recaptcha required): the address is rate limited"
    monkeypatch.setattr(collect.jobspy_adapter, "scrape_site", fake_scrape)
    db = Database(":memory:")
    profile = Profile(name="N", resume_path="r.txt", keywords=["ml", "ai"], cities=["Delhi", "Pune"])
    plans = dict(collect._job_plans(db, {"jobspy": {"enabled": True, "sites": ["naukri"]}}, profile))
    with pytest.raises(FetchError):
        plans["jobspy:naukri"]()
    assert calls == [("ml", "Delhi")]                           # no further searches after the CAPTCHA
    db.close()




def test_call_to_action_is_cut_from_the_location():
    html = ("<html><article><h1>Amazon Internship | SDE Intern</h1><p>Company: Amazon</p>"
            "<p>Location: India — Apply Now</p><a href='https://amazon.jobs/x'>Apply</a></article></html>")
    assert news.parse_post(html, "https://freshershunt.in/amazon/", "Freshershunt").location == "India"