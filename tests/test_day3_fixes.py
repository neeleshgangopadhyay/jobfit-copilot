"""Fixes after the first real run over every source (2026-12-29):
PDF links with spaces, month-name dates, non-opening notices, titles from the
"Advt. No." line, Workday rate limits, HTTP Retry-After, Unstop switched off."""
from __future__ import annotations

import email.message
import json
import urllib.error
from pathlib import Path

import pytest

from jobfit.sources import http, notices, workday

ROOT = Path(__file__).parents[1]


def test_links_with_spaces_are_encoded():
    html = """<p>Advt. No. E-II/05/2025(W) Dated March 5, 2025 for engaging 03 Consultants</p>
    <a href="uploads/Advt. No. E-II.05.2025(W) dated 05.03.2025.pdf">Advertisement</a>"""
    found = notices.parse_page(html, "https://home.iitd.ac.in/jobs-iitd/index.php", "IITD")
    assert found[0]["url"] == ("https://home.iitd.ac.in/jobs-iitd/uploads/"
                               "Advt.%20No.%20E-II.05.2025(W)%20dated%2005.03.2025.pdf")
    assert " " not in found[0]["url"]
    # the generic "Advertisement" link takes the long Advt. No. line as its title
    assert found[0]["title"].startswith("Advt. No. E-II/05/2025(W)")
    assert notices.safe_url("https://x.in/a%20b.pdf") == "https://x.in/a%20b.pdf"   # no double-encoding


@pytest.mark.parametrize("text,iso", [
    ("Last date 31/12/2026", "2026-12-31"),
    ("Opening Date Dec 20, 2022 Last Date Jan 09, 2023", "2022-12-20"),
    ("closes on 23 March 2026", "2026-03-23"),
    ("Dated 5th Jan 2027", "2027-01-05"),
    ("no date here", None),
])
def test_find_date_formats(text, iso):
    assert notices.find_date(text) == iso


def test_isro_style_table_with_month_name_dates_is_kept():
    html = """<table><tr><td>1</td><td>Recruitment to the post of Sci/Engr 'SC' on the basis of GATE Score</td>
    <td>ISRO:ICRB:01(1)(EMC):2022</td><td>Nov 29, 2022</td><td>Dec 19, 2022</td>
    <td><a href="/ISRO_EN/ICRB_Recruitment1.html">More Details</a></td></tr></table>"""
    found = notices.parse_page(html, "https://www.isro.gov.in/ISRO_EN/ViewAllOpportunities.html", "ISRO")
    assert len(found) == 1 and "GATE Score" in found[0]["title"]
    assert notices.notice_fields("Last Date of Submission Dec 19, 2022")["end_date"] == "2022-12-19"


def test_results_and_shortlists_are_not_openings():
    html = """<p>Advertisement for JRF in Machine Learning, last date 10/01/2027</p><a href="/a.pdf">JRF Machine Learning advertisement</a>
    <p>15/12/2026</p><a href="/b.pdf">Result of Screening Test held on 30.11.2026</a>
    <p>15/12/2026</p><a href="/c.pdf">List of Provisionally Shortlisted and Not-Shortlisted Applicants</a>
    <p>15/12/2026</p><a href="/d.pdf">Admit card for CBT</a>"""
    found = notices.parse_page(html, "https://home.iitd.ac.in/jobs/", "IITD")
    assert [n["url"].rsplit("/", 1)[1] for n in found] == ["a.pdf"]


def test_retry_after_is_read_and_capped():
    def err(value):
        h = email.message.Message()
        if value is not None:
            h["Retry-After"] = value
        return urllib.error.HTTPError("u", 429, "Too Many", h, None)
    assert http._retry_after(err("7")) == 7.0
    assert http._retry_after(err("999")) == 60.0
    assert http._retry_after(err(None)) is None
    assert http._retry_after(err("Wed, 21 Oct 2026 07:28:00 GMT")) is None


def test_one_workday_company_rate_limited_does_not_stop_the_others(monkeypatch):
    fix = Path(__file__).parent / "fixtures"
    def fake_post(url, body, cache_dir=None, **kw):
        if "nvidia" in url:
            raise http.FetchError("HTTP 429 from nvidia", status=429)
        return json.loads((fix / "workday_list_sample.json").read_text()), False
    def fake_get(url, cache_dir=None, **kw):
        name = "workday_detail_india.json" if "JR100" in url else "workday_detail_us.json"
        return json.loads((fix / name).read_text()), False
    monkeypatch.setattr(workday, "post_json", fake_post)
    monkeypatch.setattr(workday, "get_json", fake_get)
    boards = [{"tenant": "nvidia", "wd": "wd5", "site": "S", "company": "NVIDIA"},
              {"tenant": "adobe", "wd": "wd5", "site": "S", "company": "Adobe"}]
    lines = []
    jobs = workday.fetch(boards, delay=0, progress=lines.append)
    assert [j.company for j in jobs] == ["Adobe"]
    assert any("nvidia failed" in l for l in lines)
    with pytest.raises(http.FetchError, match="every Workday company failed"):
        workday.fetch(boards[:1], delay=0)


def test_config_after_first_real_run():
    cfg = json.loads((ROOT / "config" / "sources.example.json").read_text())
    assert cfg["unstop"]["enabled"] is False          # Unstop answered 403: respected, not bypassed
    assert cfg["notices"]["max_pdfs_per_page"] == 10
    assert cfg["workday"]["delay_seconds"] >= 1