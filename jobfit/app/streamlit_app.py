"""JobFit Copilot dashboard. Run in Ubuntu (WSL), from the project folder:

    python -m streamlit run jobfit/app/streamlit_app.py

(.streamlit/config.toml sets the look and keeps the server on this laptop
only) and open http://localhost:8501 in your Windows browser. Nothing here
applies for you: "Open posting" opens the employer's page and you apply there.

Pages: Setup (resume and what you want), Feed, News drives (third-party
posts, kept apart), Notices, Tracker, Insights, Sources. What they show
comes from jobfit/app/data.py; this file only draws.
Every piece of scraped text goes through html.escape before it is put into
HTML, so a posting cannot inject markup or scripts into the page.
"""
from __future__ import annotations

import hashlib
import html
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

# Streamlit runs this file as a script, so put the project folder on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from jobfit import config  # noqa: E402
from jobfit.app import data as D  # noqa: E402
from jobfit.core.db import Database  # noqa: E402
from jobfit.core.details import NOT_STATED  # noqa: E402
from jobfit.core.profile import PRIORITY_KEYS, load_profile  # noqa: E402
from jobfit.core.schema import JOB_TYPES  # noqa: E402
from jobfit.ml.ranker import blend as B  # noqa: E402
from jobfit.sources import companies as C  # noqa: E402

PROFILE = config.CONFIG_DIR / "profile.json"
SOURCES = config.CONFIG_DIR / "sources.json"
SYSTEM_NAMES = {"greenhouse": "Greenhouse", "lever": "Lever", "ashby": "Ashby", "workday": "Workday",
                "smartrecruiters": "SmartRecruiters"}
PAGES = ("Setup", "Feed", "News drives", "Notices", "Tracker", "Insights", "Sources")
ICONS = {"Setup": ":material/person:", "Feed": ":material/work:", "News drives": ":material/newspaper:",
         "Notices": ":material/campaign:",
         "Tracker": ":material/checklist:", "Insights": ":material/insights:", "Sources": ":material/dns:"}
PRIORITY_HELP = {
    "fit": "How well your resume matches the job (the fine-tuned bi-encoder)",
    "salary": "Pays at least your minimum",
    "location": "In one of your cities, or remote",
    "company": "Posted on the employer's own careers site rather than a job portal",
    "deadline": "Newer postings first (jobs rarely state a closing date)",
}

# titles that are often paid courses dressed as jobs (warned only when the portal gave no description)
PAID_COURSE = re.compile(r"\b(trainee|training|placement)\s+program(?:me)?\b|\bbootcamp\b|"
                         r"\bjob[- ]guarantee\b|\bpay after placement\b", re.I)

st.set_page_config(page_title="JobFit Copilot", page_icon=":material/work:", layout="wide")

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.jf-head {display: flex; gap: 14px; align-items: flex-start;}
.jf-avatar {width: 52px; height: 52px; border-radius: 14px; color: #fff; font-weight: 800;
  font-size: 1.15rem; display: flex; align-items: center; justify-content: center; flex: 0 0 52px;}
.jf-titles {flex: 1; min-width: 0;}
.jf-title {font-size: 1.3rem; font-weight: 750; color: #0F172A; line-height: 1.3;}
.jf-company {color: #475569; margin-top: 3px; font-size: 1rem;}
.jf-match {text-align: center; border-radius: 14px; padding: 8px 14px; font-weight: 800;
  font-size: 1.45rem; line-height: 1.05; flex: 0 0 auto;}
.jf-match small {display: block; font-size: .68rem; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; margin-top: 3px;}
.m-high {background: #DCFCE7; color: #166534;} .m-mid {background: #FEF3C7; color: #92400E;}
.m-low {background: #FEE2E2; color: #991B1B;} .m-none {background: #F1F5F9; color: #64748B;}
.jf-tags {margin: 12px 0 2px; display: flex; flex-wrap: wrap; gap: 7px;}
.jf-tag {padding: 3px 11px; border-radius: 999px; font-size: .86rem; font-weight: 650;
  background: #EEF2FF; color: #3730A3;}
.t-red {background: #FEE2E2; color: #991B1B;} .t-amber {background: #FEF3C7; color: #92400E;}
.t-green {background: #DCFCE7; color: #166534;} .t-gray {background: #F1F5F9; color: #475569;}
.t-violet {background: #EDE9FE; color: #5B21B6;}
.jf-facts {display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
  gap: 12px 20px; margin: 14px 0 10px; padding: 14px 16px; background: #F8FAFC;
  border: 1px solid #E2E8F0; border-radius: 12px;}
.jf-fact .k {font-size: .74rem; text-transform: uppercase; letter-spacing: .05em; color: #64748B;
  font-weight: 750;}
.jf-fact .v {font-size: 1rem; color: #0F172A; font-weight: 650; margin-top: 2px;}
.jf-fact .v.none {color: #94A3B8; font-weight: 500;}
.jf-summary {color: #334155; line-height: 1.6; margin: 8px 0 4px; font-size: 1rem;}
.jf-skills {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center;
  font-size: .92rem; color: #475569;}
.jf-skills b {margin-right: 2px;}
.jf-warn {background: #FFF7ED; border-left: 4px solid #F97316; padding: 9px 13px;
  border-radius: 8px; margin-top: 10px; color: #9A3412;}
.jf-note {color: #64748B; font-size: .9rem; font-style: italic; margin-top: 6px;}
.jf-hero {background: linear-gradient(120deg, #4F46E5, #7C3AED); color: #fff; border-radius: 16px;
  padding: 20px 24px; margin-bottom: 18px;}
.jf-hero h2 {color: #fff; margin: 0 0 4px; font-size: 1.6rem;}
.jf-hero p {margin: 0; opacity: .92; font-size: 1.02rem;}
.jf-days {font-size: 1.5rem; font-weight: 800; line-height: 1;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
def db() -> Database:
    # one connection per action: SQLite connections must stay on one thread,
    # and Streamlit may run callbacks and reruns on different threads
    return Database(config.DB_PATH)


def e(text) -> str:
    return html.escape(str(text if text is not None else ""))


def link(title: str, url: str) -> str:
    """Markdown link. Brackets in a title ("[Last Date: 12/01/2027]") and
    parentheses in a URL (IIT Delhi's "...03.2026(DR)...pdf") would break it."""
    url = url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
    return f"[{title.replace('[', '(').replace(']', ')')}]({url})"


def act(fn, *args, msg: str = "") -> None:
    """Run a change against the database, then remember what to say."""
    conn = db()
    try:
        fn(conn, *args)
    finally:
        conn.close()
    if msg:
        st.session_state["flash"] = msg


def avatar(company: str) -> str:
    words = [w for w in (company or "?").replace("&", " ").split() if w[:1].isalnum()]
    letters = "".join(w[0] for w in words[:2]).upper() or "?"
    hue = int(hashlib.md5((company or "").encode()).hexdigest()[:2], 16) * 360 // 256
    return f'<div class="jf-avatar" style="background:hsl({hue},55%,45%)">{e(letters)}</div>'


def nice_date(iso: str | None) -> str:
    return date.fromisoformat(iso).strftime("%d %b %Y") if iso else NOT_STATED


def fact(label: str, value) -> str:
    v = value if value not in (None, "") else NOT_STATED
    cls = "v none" if v == NOT_STATED else "v"
    return f'<div class="jf-fact"><div class="k">{e(label)}</div><div class="{cls}">{e(v)}</div></div>'


def deadline_tag(f: dict) -> str:
    d = f["days_left"]
    if d is None:
        return ""
    cls = "t-red" if d <= 3 else "t-amber" if d <= 7 else "t-green"
    when = "today" if d == 0 else "tomorrow" if d == 1 else f"in {d} days"
    return f'<span class="jf-tag {cls}">Apply by {e(nice_date(f["apply_by"]))} ({when})</span>'


def card_html(i: int, r: dict) -> str:
    j, f = r["job"], r["facts"]
    # the model's own score for this resume and job; the percentile (how it
    # ranks among all stored jobs) is a separate tag, not the "match"
    match = round(r["fit"][4] * 100) if r["fit"] else None
    top = max(1, round((1 - r["feats"]["fit"]) * 100)) if r["fit"] else None
    mcls = "m-none" if match is None else "m-high" if match >= 75 else "m-mid" if match >= 50 else "m-low"
    rating = f' · ★ {f["rating"]:.1f}' if f["rating"] else ""
    place = j["location"] + (f" (also {' / '.join(sorted(set(r['also_in'])))})" if r.get("also_in") else "")
    mark = {"save": '<span class="jf-tag t-violet">Saved</span>',
            "applied": '<span class="jf-tag t-green">Applied</span>',
            "skip": '<span class="jf-tag t-gray">Skipped</span>'}.get(r.get("mark"), "")
    tags = (f'<span class="jf-tag">{e(f["employment"])}</span>'
            f'<span class="jf-tag t-gray">{e(f["work_mode"])}</span>'
            + deadline_tag(f) + mark
            + (f'<span class="jf-tag t-violet">top {top}% of jobs for you</span>' if top and top <= 10 else "")
            + f'<span class="jf-tag t-gray">via {e(f["portal"])}</span>'
            + "".join(f'<span class="jf-tag t-gray">also on {e(site)}</span>' for site, _ in r.get("also_via", [])))
    items = [("📍 Location", place), ("💰 Stipend / salary", f["pay"]),
             ("📅 Apply by", nice_date(f["apply_by"]) if f["apply_by"] else NOT_STATED),
             ("🚀 Start", f["start"]), ("⏳ Duration", f["duration"]),
             ("🧑‍💻 Experience", f["experience"]), ("🎓 Qualification", f["qualification"]),
             ("🕒 Posted", f["posted_label"]), ("👥 Openings", f["openings"])]
    known = [(k, v) for k, v in items if v not in (None, "", NOT_STATED)]
    # the portal's silence is shown once, in one quiet line, not as six grey boxes
    unknown = [k.split(" ", 1)[1] for k, v in items if v in (None, "", NOT_STATED) and "Openings" not in k]
    facts = "".join(fact(k, v) for k, v in known)
    if unknown:
        facts += (f'<div class="jf-fact" style="grid-column: 1 / -1"><div class="k">Not stated in the posting'
                  f'</div><div class="v none">{e(", ".join(unknown))}</div></div>')
    summary = f["summary"]
    body = (f'<div class="jf-summary">{e(summary)}</div>' if summary else
            '<div class="jf-note">The portal gave no description for this job. '
            'Open the posting to read it before deciding.</div>')
    have = "".join(f'<span class="jf-tag t-green">{e(s)}</span>' for s in r["matched"][:8])
    miss = "".join(f'<span class="jf-tag t-red">{e(s)}</span>' for s in r["missing"][:8])
    portal_skills = "".join(f'<span class="jf-tag t-gray">{e(s)}</span>'
                            for s in f["skills"][:8] if s not in r["matched"])
    skills = ""
    if have or miss or portal_skills:
        skills = ('<div class="jf-skills">'
                  + (f"<b>You have</b>{have}" if have else "")
                  + (f"&nbsp; <b>Missing</b>{miss}" if miss else "")
                  + (f"&nbsp; <b>Listed</b>{portal_skills}" if portal_skills else "")
                  + "</div>")
    warn = ""
    if r["scam_flags"] or r["scam"] >= 0.3:
        warn = (f'<div class="jf-warn">⚠️ Scam check {r["scam"]:.0%}. '
                + e(" ".join(r["scam_flags"]) or "Read it carefully; never pay to apply.") + "</div>")
    elif not f["has_description"] and PAID_COURSE.search(j["title"] or ""):
        warn = ('<div class="jf-warn">⚠️ Check before applying: a "trainee / training program" with no '
                'description is sometimes a paid course. Look up the company, and never pay a fee to get a job.</div>')
    head = (f'<div class="jf-head">{avatar(j["company"])}<div class="jf-titles">'
            f'<div class="jf-title">{i}. {e(j["title"])}</div>'
            f'<div class="jf-company"><b>{e(j["company"])}</b>{e(rating)}</div></div>'
            f'<div class="jf-match {mcls}">{match if match is not None else "–"}{"%" if match is not None else ""}'
            f'<small>resume match</small></div></div>')
    return head + f'<div class="jf-tags">{tags}</div><div class="jf-facts">{facts}</div>' + body + skills + warn


@st.dialog("Job details", width="large")
def show_details(i: int, r: dict) -> None:
    j, f = r["job"], r["facts"]
    st.markdown(card_html(i, r), unsafe_allow_html=True)
    st.link_button("Open the posting and apply there", j["url"], type="primary",
                   icon=":material/open_in_new:", width="stretch")
    if f.get("via"):
        st.caption(f"Found through a news post: {f['via']}. The button above opens the company's own page; "
                   "check the details there, the post is a copy.")
    st.subheader("About the job")
    if f["has_description"]:
        if j.get("description_from"):
            st.caption(f"Description taken from the copy of this job on {j['description_from']}.")
        with st.container(height=420):
            st.markdown(j["description"])            # markdown only: raw HTML is not rendered
    else:
        st.info("The portal gave no description for this job. Open the posting to read it before deciding.")
    st.subheader("Why it is ranked here")
    st.table([{"part": p, "value": round(v, 2), "weight × value": round(pts, 3)} for p, v, pts in r["why"]])
    srcs = {k[:-7]: v for k, v in f.items() if k.endswith("_source") and v}
    if srcs:
        st.caption("Where each fact came from: " + ", ".join(f"{k} from the {v}" for k, v in srcs.items())
                   + ". Facts found in the text can be wrong; check the posting.")


# ------------------------------------------------------------------- setup
def page_setup() -> None:
    first = not PROFILE.exists()
    st.markdown('<div class="jf-hero"><h2>Set up your job search</h2><p>'
                + ("Welcome! Tell JobFit about you once: your resume, what you are looking for and what "
                   "matters most. Everything stays on this laptop." if first else
                   "Change your resume or preferences any time. Your current answers are filled in.")
                + "</p></div>", unsafe_allow_html=True)
    cur = D.current_profile(config.CONFIG_DIR)

    st.subheader("1 · Your resume")
    rp = st.session_state.get("resume_path") or cur.get("resume_path")
    if rp and (config.PROJECT_ROOT / rp).exists():
        st.success(f"Using {rp}. Upload a new file below to replace it.", icon=":material/description:")
    up = st.file_uploader("Resume (PDF or TXT, up to 5 MB)", type=["pdf", "txt"])
    if up is not None and st.session_state.get("resume_file_id") != up.file_id:
        try:
            rel, text = D.save_resume(up.getvalue(), up.name, config.PROJECT_ROOT)
            st.session_state.update(resume_file_id=up.file_id, resume_path=rel, resume_text=text)
            st.toast("Resume saved")
        except ValueError as exc:
            st.error(str(exc))
    text = st.session_state.get("resume_text")
    if text is None and rp and (config.PROJECT_ROOT / rp).exists():
        try:
            text = D.read_resume_text(load_profile(PROFILE), config.PROJECT_ROOT) if PROFILE.exists() else None
        except Exception:
            text = None
    if text:
        skills = D.resume_skills(text)
        st.markdown(f"**{len(skills)} skills found in your resume:** "
                    + " ".join(f":green-badge[{s}]" for s in skills))
        with st.expander("Resume text as JobFit reads it"):
            st.text(text[:4000])

    st.subheader("2 · What you are looking for, and what matters")
    with st.form("setup"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Your name", cur.get("name", ""))
        exp = c2.number_input("Years of work experience (0 for a student)", 0.0, 40.0,
                              float(cur.get("experience_years") or 0), 0.5)
        keywords = st.multiselect("Roles to search for", options=sorted(set(cur.get("keywords", []) + [
            "machine learning intern", "data science intern", "AI engineer intern", "data analyst intern",
            "deep learning intern", "NLP intern", "computer vision intern", "research intern",
            "software engineer intern", "python developer intern"])), default=cur.get("keywords", []),
            accept_new_options=True, help="Type your own and press Enter. Used when collecting jobs.")
        c1, c2, c3 = st.columns([2, 1, 1])
        cities = c1.multiselect("Cities", options=sorted(set(D.CITIES) | set(cur.get("cities", []))),
                                default=cur.get("cities", []), accept_new_options=True)
        remote = c2.toggle("Remote is fine", cur.get("remote_ok", True))
        job_types = c3.multiselect("Job types", JOB_TYPES, default=[t for t in cur.get("job_types", ["internship"])
                                                                    if t in JOB_TYPES])
        c1, c2 = st.columns(2)
        pay = c1.number_input("Minimum stipend / salary (₹)", 0, 10_000_000, int(cur.get("salary_min") or 0), 1000)
        period = c2.selectbox("per", ("month", "year"), index=0 if cur.get("salary_period", "month") == "month" else 1)
        st.markdown("**How much each thing matters** (0 = ignore, 10 = most important)")
        learned = B.deployed_info()
        if learned is not None:
            st.caption(f"Right now the ranking is learned from your {learned.get('n', '')} graded jobs, so these "
                       "sliders are not used. They come back if the learned ranking is removed "
                       "(delete data/models/ranker/blend.json).")
        pr = cur.get("priorities", {})
        cols = st.columns(len(PRIORITY_KEYS))
        priorities = {k: c.slider(k.title(), 0, 10, int(pr.get(k, 0)), help=PRIORITY_HELP[k])
                      for k, c in zip(PRIORITY_KEYS, cols)}
        blocked = st.text_area("Companies to hide (one per line)", "\n".join(cur.get("blocked_companies", [])))
        saved = st.form_submit_button("Save my answers", type="primary", icon=":material/save:")
    if saved:
        answers = {"name": name.strip(), "experience_years": exp, "keywords": keywords, "cities": cities,
                   "remote_ok": remote, "job_types": job_types or ["internship"], "salary_min": pay,
                   "salary_period": period, "salary_currency": "INR", "priorities": priorities,
                   "blocked_companies": [b.strip() for b in blocked.splitlines() if b.strip()],
                   "resume_path": rp or ""}
        errors = D.save_setup(config.CONFIG_DIR, answers)
        if errors:
            st.error("Not saved:\n\n- " + "\n- ".join(errors))
        else:
            st.success("Saved. Now update your matches (step 3).", icon=":material/check_circle:")

    st.subheader("3 · Update your matches")
    st.write("After a new resume, score every stored job against it (about a minute on the GPU). "
             "New roles or cities are searched at the next collect: in Windows cmd, "
             "`python -m jobfit.collect`.")
    if st.button("Score all jobs against my resume", icon=":material/refresh:", disabled=not PROFILE.exists()):
        with st.status("Scoring jobs…", expanded=True) as status:
            code, out = D.run_command(D.rescore_command(), config.PROJECT_ROOT)
            st.code(out[-2500:] or "(no output)")
            status.update(label="Done" if code == 0 else "Failed: see the output",
                          state="complete" if code == 0 else "error")
    section_companies()
def section_companies() -> None:
    st.subheader("4 · Companies to watch")
    st.write("Big companies post on their own careers sites. Paste a careers link (or one job's link) "
             "and JobFit finds which hiring system it runs on, checks it, and adds it to your sources.")
    if not SOURCES.exists():
        st.info("config/sources.json not found: copy config/sources.example.json first.")
        return
    c1, c2 = st.columns([3, 1])
    url = c1.text_input("Careers link", placeholder="e.g. https://boards.greenhouse.io/rubrik  or  "
                        "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite")
    name = c2.text_input("Company name", placeholder="e.g. Rubrik")
    if st.button("Check this company", icon=":material/travel_explore:", disabled=not url.strip()):
        found = C.detect(url)
        if not found["kind"]:
            st.warning(found["why"])
            st.session_state.pop("radar", None)
        else:
            entry = dict(found["entry"], company=name.strip() or next(iter(found["entry"].values())))
            with st.spinner(f"Fetching {entry['company']} from {SYSTEM_NAMES[found['kind']]}…"):
                res = C.check(found["kind"], entry, config.CACHE_DIR / "radar")
            st.session_state["radar"] = {"kind": found["kind"], "entry": entry, "res": res}
    radar = st.session_state.get("radar")
    if radar:
        res, entry = radar["res"], radar["entry"]
        if not res["ok"]:
            st.error(f"{SYSTEM_NAMES[radar['kind']]} answered: {res['error']}. Check the link or the name.")
        else:
            st.success(f"{entry['company']} runs on {SYSTEM_NAMES[radar['kind']]}: {res['jobs']} jobs found, "
                       f"{res['india']} in India.", icon=":material/check_circle:")
            for ex in res["examples"]:
                st.markdown(f"- {ex}")
            if st.button(f"Add {entry['company']} to my sources", type="primary", icon=":material/add:"):
                st.session_state["flash"] = C.add(SOURCES, radar["kind"], entry)
                st.session_state.pop("radar", None)
                st.rerun()

    rows = C.watched(SOURCES)
    with st.expander(f"Companies you watch ({len(rows)})", expanded=False):
        for i, w in enumerate(rows):
            a, b, c = st.columns([3, 2, 1], vertical_alignment="center")
            a.markdown(f"**{w['company']}**")
            b.markdown(f":gray-badge[{SYSTEM_NAMES[w['kind']]}]" + ("" if w["enabled"] else " :red-badge[system off]"))
            if c.button("Remove", key=f"rm{i}{w['kind']}", icon=":material/delete:"):
                C.remove(SOURCES, w["kind"], w["entry"])
                st.session_state["flash"] = f"Removed {w['company']}"
                st.rerun()

    st.markdown("**More sources for big companies**")
    st.caption("Off-campus news sites: daily fresher and intern drives of big companies, shown on the "
               "News drives page. Third-party sites; each post's link to the company is used when it has one.")
    for site, was_on in C.news_sites(SOURCES).items():
        host = urlparse(C.NEWS_SITES[site].get("list_url") or C.NEWS_SITES[site]["list_urls"][0]).netloc
        now_on = st.toggle(f"{site} ({host})", value=was_on, key=f"news_{site}")
        if now_on != was_on:
            C.set_news_site(SOURCES, site, now_on)
            st.session_state["flash"] = f"{site} " + ("on: run collect to fetch its drives" if now_on else "off")
            st.rerun()
    if any(C.news_sites(SOURCES).values()):
        pg = C.news_paging(SOURCES)
        with st.expander(f"How far back to read the news sites (now: {pg['max_pages']} pages, "
                         f"drives up to {pg['max_age_days']} days old)"):
            with st.form("news_paging", border=False):
                c1, c2, c3 = st.columns(3)
                pages = c1.number_input("List pages per category", 1, 200, int(pg["max_pages"]),
                                        help="Page 1 is the newest. The first collect walks back this far.")
                age = c2.number_input("Skip drives older than (days)", 7, 365, int(pg["max_age_days"]),
                                      help="Old drives are closed; the walk back stops at them.")
                per_run = c3.number_input("Posts to read per collect while catching up", 20, 500,
                                          int(pg["backfill_posts"]), 10,
                                          help="About 2 seconds each, to stay polite to the site.")
                if st.form_submit_button("Save", icon=":material/save:"):
                    C.set_news_paging(SOURCES, max_pages=pages, max_age_days=age, backfill_posts=per_run)
                    st.session_state["flash"] = "News paging saved: used from the next collect"
                    st.rerun()
            st.caption(f"The first collect reads up to {pg['backfill_posts']} posts per site (about "
                       f"{pg['backfill_posts'] * 2 // 60} minutes each, with a polite pause per page) and "
                       "continues at the next collect until it reaches old drives or the page limit. "
                       f"After that each collect reads only new posts (up to {pg['max_posts']}).")
    g = C.google_jobs_status(SOURCES, config.PROJECT_ROOT / ".env")
    if g == "needs key":
        st.info("Google Jobs (catches companies with no public listing, e.g. Google, Microsoft, Amazon) needs a "
                "free SerpApi key (250 searches a month). Sign up at serpapi.com yourself, then put "
                "`SERPAPI_API_KEY=...` in the .env file with Notepad. Never paste the key in a chat.",
                icon=":material/key:")
    else:
        on = st.toggle("Google Jobs via SerpApi (free plan: 250 searches a month)", value=g == "on")
        if on != (g == "on"):
            C.set_google_jobs(SOURCES, on)
            st.rerun()


# ------------------------------------------------------------------- feed
def page_feed(profile) -> None:
    with st.sidebar:
        st.subheader("Filters")
        tech_only = st.toggle("Only technical roles", value=True,
                              help="AI/ML, data, software. Hides sales, HR, design, finance...")
        modes = st.pills("Work mode", ("Remote", "Hybrid", "On-site"), selection_mode="multi")
        min_pay = st.select_slider("Minimum stipend (₹ / month)", options=[0, 5000, 10000, 15000, 20000,
                                                                          30000, 50000], value=0,
                                   help="Jobs that do not state pay are hidden when this is above 0")
        posted = st.selectbox("Posted within", ("Any time", "3 days", "7 days", "14 days", "30 days"))
        with_desc = st.toggle("Only jobs with a description")
        india = not st.toggle("All locations (not only India)")
        any_level = st.toggle("Also senior roles")
        show_marked = st.toggle("Show jobs I skipped or applied to")
        with_news = st.toggle("Include off-campus news drives",
                              help="Jobs found through third-party news posts. They have their own "
                                   "page, News drives, which shows the post next to the apply link.")
        top = st.slider("Jobs to show", 10, 500, 200, 10,
                        help="How many cards to draw at most. The filters above decide which jobs qualify.")

    st.markdown(f'<div class="jf-hero"><h2>Hi {e((profile.name or "there").split()[0])} 👋</h2>'
                f'<p>Jobs ranked for you from {e(", ".join(profile.cities))}'
                f'{" and remote" if profile.remote_ok else ""}. You apply on the employer\'s own page.</p></div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    search = c1.text_input("Search", placeholder="Search title, company or city, e.g. data bengaluru",
                           label_visibility="collapsed", icon=":material/search:")
    sort = c2.selectbox("Sort by", D.SORTS, label_visibility="collapsed")
    within = {"Any time": 0, "3 days": 3, "7 days": 7, "14 days": 14, "30 days": 30}[posted]
    conn = db()
    try:
        rows, info = D.feed(conn, profile, india, any_level, show_marked, search, tech_only, sort,
                            tuple(modes or ()), min_pay, within, with_desc,
                            news="include" if with_news else "exclude")
        ov = D.overview(conn)
    finally:
        conn.close()

    c = st.columns(4)
    c[0].metric("Jobs for you", len(rows), help=f"of {info['jobs']} after the location/level/role filters")
    c[1].metric("Saved", ov["saved"])
    c[2].metric("Applied", ov["applied"])
    c[3].metric("Notices closing in 7 days", ov["notices_soon"], help=f"{ov['notices_open']} open in all")
    if info["no_fit"]:
        st.info(f"{info['no_fit']} jobs have no resume match yet. Setup → step 3 scores them.",
                icon=":material/info:")
    learned = B.deployed_info()
    if learned is not None:
        st.caption(f"\"Best for me\" is learned from your {learned.get('n', '')} graded jobs "
                   f"(cross-validated AUC {learned.get('cv_auc', 0):.2f}; the priority sliders are not used). "
                   "Your Save / Skip / Applied marks refine it further.")
    if info["learner_share"]:
        st.success(f"Learning from your {info['n_marks']} marks ({info['learner_share']:.0%} of the ranking).",
                   icon=":material/school:")
    elif learned is None:
        st.caption(f"{info['marks']} marks so far. The ranking starts learning your taste after "
                   "5 Save/Applied and 5 Skip.")
    if not rows:
        st.warning("No jobs match these filters.")

    for i, r in enumerate(rows[:top], 1):
        j, jid = r["job"], r["job"]["id"]
        with st.container(border=True):
            st.markdown(card_html(i, r), unsafe_allow_html=True)
            b = st.columns([1.5, 1, 1, 1, 1, 1.3])
            b[0].link_button("Open posting", j["url"], type="primary", icon=":material/open_in_new:",
                             width="stretch")
            if b[1].button("Details", key=f"d{jid}", icon=":material/article:", width="stretch"):
                show_details(i, r)
            b[2].button("Save", key=f"s{jid}", icon=":material/bookmark:", width="stretch",
                        on_click=act, args=(D.mark, r, "save"), kwargs={"msg": f"Saved: {j['title']}"})
            b[3].button("Skip", key=f"k{jid}", icon=":material/close:", width="stretch",
                        on_click=act, args=(D.mark, r, "skip"), kwargs={"msg": f"Skipped: {j['title']}"})
            b[4].button("Applied", key=f"a{jid}", icon=":material/check:", width="stretch",
                        on_click=act, args=(D.mark, r, "applied"),
                        kwargs={"msg": f"Marked applied: {j['title']}"})
            if r.get("mark"):
                b[5].button("Undo mark", key=f"u{jid}", icon=":material/undo:", width="stretch",
                            on_click=act, args=(D.unmark, jid), kwargs={"msg": f"Mark removed: {j['title']}"})
            elif b[5].button("Hide company", key=f"b{jid}", icon=":material/block:", width="stretch"):
                errors = D.block_company(PROFILE, j["company"])
                st.session_state["flash"] = "; ".join(errors) or f"Hidden: {j['company']}"
                st.rerun()


# ------------------------------------------------------------- news drives
def page_news(profile) -> None:
    with st.sidebar:
        st.subheader("Filters")
        posted = st.selectbox("Posted within", ("Any time", "3 days", "7 days", "14 days", "30 days"),
                              key="news_posted")
        tech_only = st.toggle("Only technical roles", value=True, key="news_tech")
        show_marked = st.toggle("Show jobs I skipped or applied to", key="news_marked")
        show_old = st.toggle("Show drives older than 30 days", key="news_old",
                             help="Drives that give no closing date are hidden after 30 days: most have "
                                  "closed by then. Drives with a closing date stay until that date.")
        top = st.slider("Drives to show", 10, 500, 200, 10, key="news_top",
                        help="How many cards to draw at most. The filters decide which drives qualify.")
    st.markdown('<div class="jf-hero"><h2>Off-campus news drives</h2><p>Fresher and intern openings '
                'found through third-party news sites. Where a post links to the company\'s own page, '
                'that is the apply button; otherwise only the post is linked.</p></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    search = c1.text_input("Search drives", placeholder="Search title, company or city, e.g. amazon bengaluru",
                           label_visibility="collapsed", icon=":material/search:", key="news_search")
    sort = c2.selectbox("Sort by", ("Best for me", "Newest", "Best resume match", "Apply-by soonest"),
                        key="news_sort", label_visibility="collapsed",
                        help="Best for me = your priorities (fit, location, freshness...) plus your marks")
    conn = db()
    try:
        within = {"Any time": 0, "3 days": 3, "7 days": 7, "14 days": 14, "30 days": 30}[posted]
        rows, _ = D.feed(conn, profile, show_marked=show_marked, search=search, tech_only=tech_only, sort=sort,
                         posted_within=within, news="only", stale_days=0 if show_old else 30)
    finally:
        conn.close()
    names = sorted({(r["job"].get("raw") or {}).get("news_site") or "a news site" for r in rows})
    st.warning(f"**Third-party source.** These come from news posts ({', '.join(names) or 'news sites'}), "
               "not from the company. Read the post for context, but take dates, pay and eligibility from "
               "the company's page, and never pay anyone to apply.", icon=":material/info:")
    if not rows:
        st.info("No news drives yet. Switch on a news site in Setup → step 4, then run collect "
                "in Windows cmd: python -m jobfit.collect", icon=":material/newspaper:")
        return
    direct = sum((r["job"].get("raw") or {}).get("official_link", True) for r in rows)
    st.caption(f"{len(rows)} drives match (sorted: {sort.lower()}), showing {min(top, len(rows))}: {direct} link "
               f"to the company's own page, {len(rows) - direct} only to the news post. Left out by the filters: "
               "senior or non-technical roles, outside India, already marked"
               + ("" if show_old else ", and drives over 30 days old with no closing date") + ".")
    for i, r in enumerate(rows[:top], 1):
        j, f, jid = r["job"], r["facts"], r["job"]["id"]
        site = urlparse(f.get("via") or "").netloc.removeprefix("www.") or "the news site"
        with st.container(border=True):
            st.markdown(card_html(i, r), unsafe_allow_html=True)
            b = st.columns([1.6, 1.6, 1, 1, 1])
            official = (j.get("raw") or {}).get("official_link", True)
            if official:
                if f.get("via"):
                    b[0].link_button(f"Read the post on {site}", f["via"], icon=":material/newspaper:",
                                     width="stretch")
                b[1].link_button("Apply on the company page", j["url"], type="primary",
                                 icon=":material/open_in_new:", width="stretch")
            else:
                b[0].link_button(f"Open the post on {site}", j["url"], type="primary",
                                 icon=":material/newspaper:", width="stretch")
                b[1].markdown(":orange-badge[:material/warning: No company link in the post]")
            b[2].button("Save", key=f"ns{jid}", icon=":material/bookmark:", width="stretch",
                        on_click=act, args=(D.mark, r, "save"), kwargs={"msg": f"Saved: {j['title']}"})
            b[3].button("Skip", key=f"nk{jid}", icon=":material/close:", width="stretch",
                        on_click=act, args=(D.mark, r, "skip"), kwargs={"msg": f"Skipped: {j['title']}"})
            b[4].button("Applied", key=f"na{jid}", icon=":material/check:", width="stretch",
                        on_click=act, args=(D.mark, r, "applied"),
                        kwargs={"msg": f"Marked applied: {j['title']}"})
            if official:
                st.caption(f"Apply link goes to {urlparse(j['url']).netloc}. Found via {site}.")
            else:
                st.caption(f"Only the third-party post on {site}. Find the opening on the company's own "
                           "careers site before you apply, and never pay or share documents over "
                           "WhatsApp or Telegram.")


# ---------------------------------------------------------------- notices
def page_notices() -> None:
    conn = db()
    try:
        n = D.notices(conn)
    finally:
        conn.close()
    if n is None:
        st.info("No classified notices yet. Run: python -m jobfit.ml.notices.classify")
        return
    st.markdown('<div class="jf-hero"><h2>Government and institute notices</h2><p>Internships, research '
                'posts (JRF/RA) and entry-level jobs from DRDO, ISRO, CSIR, IISc, IITs and others, by '
                'closing date.</p></div>', unsafe_allow_html=True)
    if n["open"]:
        st.download_button("Add all closing dates to my calendar (.ics)", D.ics(n["open"]),
                           file_name="jobfit-deadlines.ics", mime="text/calendar", icon=":material/event:")
    for d in n["open"]:
        days = d["days_left"]
        cls = "t-red" if days <= 3 else "t-amber" if days <= 7 else "t-green"
        guess = "" if d["source"] == "you" else f" · model {d['prob']:.0%} sure"
        with st.container(border=True):
            a, b = st.columns([1, 6], vertical_alignment="center")
            a.markdown(f'<div class="jf-tag {cls}" style="text-align:center;padding:10px 6px">'
                       f'<div class="jf-days">{days}</div>day{"" if days == 1 else "s"} left</div>',
                       unsafe_allow_html=True)
            b.markdown(f'<div class="jf-title" style="font-size:1.12rem">{e(d["title"])}</div>'
                       f'<div class="jf-tags"><span class="jf-tag">{e(d["label"].replace("_", " "))}{e(guess)}'
                       f'</span><span class="jf-tag t-gray">{e(d["page_name"])}</span>'
                       f'<span class="jf-tag {cls}">Closes {e(nice_date(d["end_date"]))}</span></div>',
                       unsafe_allow_html=True)
            b.link_button("Open notice", d["url"].replace(" ", "%20"), icon=":material/open_in_new:")
    with st.expander(f"No closing date found ({len(n['undated'])}): open the notice to check"):
        for d in n["undated"]:
            st.markdown(f"`{d['label']}` · {d['page_name']} · {link(d['title'], d['url'])}")
    with st.expander(f"Closed ({len(n['closed'])})"):
        for d in n["closed"][:50]:
            st.markdown(f"closed {d['end_date']} · `{d['label']}` · {link(d['title'], d['url'])}")
    st.caption("All notices by class: " + ", ".join(f"{k} {v}" for k, v in n["counts"].most_common()))


# ---------------------------------------------------------------- tracker
def page_tracker() -> None:
    conn = db()
    try:
        rows = D.tracker(conn)
    finally:
        conn.close()
    if not rows:
        st.info("Nothing tracked yet. Save or mark Applied in the Feed.")
        return
    counts = {s: sum(r["status"] == s for r in rows) for s in D.STATUSES}
    cols = st.columns(len(D.STATUSES))
    for c, s in zip(cols, D.STATUSES):
        c.metric(s.title(), counts[s])
    for r in rows:
        with st.container(border=True):
            a, b, c = st.columns([4, 2, 1])
            a.markdown(f'<div class="jf-head">{avatar(r["company"])}<div class="jf-titles">'
                       f'<div class="jf-title" style="font-size:1.12rem">{e(r["title"])}</div>'
                       f'<div class="jf-company"><b>{e(r["company"])}</b> · {e(r["location"])}</div>'
                       f'<div class="jf-note">updated {e(r["updated_at"][:10])}</div></div></div>',
                       unsafe_allow_html=True)
            a.link_button("Open posting", r["url"], icon=":material/open_in_new:")
            with b.form(key=f"f{r['job_id']}", border=False):
                status = st.selectbox("Status", D.STATUSES, index=D.STATUSES.index(r["status"]))
                notes = st.text_input("Notes", r["notes"])
                if st.form_submit_button("Update"):
                    act(D.set_status, r["job_id"], status, notes, msg=f"Updated: {r['title']}")
                    st.rerun()
            c.button("Remove", key=f"r{r['job_id']}", on_click=act,
                     args=(D.remove_from_tracker, r["job_id"]),
                     kwargs={"msg": f"Removed from tracker: {r['title']}"})


# --------------------------------------------------------------- insights
def page_insights(profile) -> None:
    conn = db()
    try:
        rows, info = D.feed(conn, profile)
        ins = D.insights(conn, profile, rows, config.PROJECT_ROOT)
    finally:
        conn.close()
    m = ins["marks"]
    c = st.columns(4)
    c[0].metric("Jobs in your feed", len(rows))
    c[1].metric("Saved", m.get("save", 0))
    c[2].metric("Skipped", m.get("skip", 0))
    c[3].metric("Applied", m.get("applied", 0))

    st.subheader(f"Skill gaps in your {ins['n_best']} best-fitting jobs")
    if not ins["has_resume"]:
        st.info("Resume not found: add it on the Setup page.")
    elif ins["gaps"]:
        st.bar_chart({g["skill"]: g["share"] * 100 for g in ins["gaps"]}, horizontal=True,
                     x_label="% of jobs asking for it", y_label="skill")
        st.table([{"skill": g["skill"], "jobs": g["jobs"], "share": f"{g['share']:.0%}",
                   "e.g.": ", ".join(g["companies"])} for g in ins["gaps"]])

    st.subheader("Resume match spread (bi-encoder, jobs in your feed)")
    st.bar_chart({k: v for k, v in ins["fit_hist"]}, x_label="fit score", y_label="jobs")

    st.subheader("Does learning from your marks help?")
    ev = ins["evaluation"]
    if ev["days"]:
        st.write(f"NDCG@10 over {ev['days']} held-out day(s): your priorities "
                 f"**{ev['ndcg_prior']:.3f}**, priorities + learned **{ev['ndcg_blend']:.3f}**")
    else:
        st.write("Needs marks on at least 2 different days, with a Save or Applied among them.")
    if ins["marks_by_day"]:
        st.caption("Marks per day: " + ", ".join(f"{d} {n}" for d, n in ins["marks_by_day"]))


# ---------------------------------------------------------------- sources
def page_sources() -> None:
    conn = db()
    try:
        s = D.sources(conn)
    finally:
        conn.close()
    c = st.columns(3)
    c[0].metric("Jobs stored", s["total"])
    c[1].metric("Duplicate copies", s["duplicates"])
    c[2].metric("Sources", len(s["per_source"]))
    st.subheader("Last run of each source")
    bad = [r for r in s["runs"] if r["state"] != "ok"]
    if bad:
        st.warning(f"{len(bad)} sources failed or never finished on their last run.")
    st.dataframe(s["runs"], width="stretch", hide_index=True)
    st.subheader("Jobs per source")
    st.bar_chart(s["per_source"], horizontal=True)
    if s["api_usage"]:
        st.write("API calls this month: " + ", ".join(f"{k} {v}" for k, v in s["api_usage"].items()))
    st.subheader("Notices per page")
    st.table([{"page": k, "notices": v} for k, v in s["notice_pages"].items()])


# ------------------------------------------------------------------- main
def main() -> None:
    st.sidebar.markdown("## :material/work: JobFit Copilot")
    if "page" not in st.session_state:
        st.session_state["page"] = "Feed" if PROFILE.exists() else "Setup"
    page = st.sidebar.radio("Page", PAGES, key="page", label_visibility="collapsed",
                            format_func=lambda p: f"{ICONS[p]} {p}")
    st.sidebar.caption(f"Today {date.today():%d %b %Y}. You apply yourself: nothing is sent anywhere.")
    if msg := st.session_state.pop("flash", None):
        st.toast(msg)
    if page == "Setup":
        page_setup()
        return
    if not PROFILE.exists():
        st.info("Start with Setup: add your resume and what you are looking for.", icon=":material/person:")
        return
    try:
        profile = load_profile(PROFILE)
    except ValueError as exc:
        st.error(f"{exc}\n\nFix it on the Setup page.")
        return
    try:
        if page == "Feed":
            page_feed(profile)
        elif page == "News drives":
            page_news(profile)
        elif page == "Notices":
            page_notices()
        elif page == "Tracker":
            page_tracker()
        elif page == "Insights":
            page_insights(profile)
        else:
            page_sources()
    except sqlite3.OperationalError as exc:
        if "locked" not in str(exc):
            raise
        st.warning("The database is busy: another program is writing to it (a collect or "
                   "score run, or the dashboard open in a second tab). Wait for it to finish, "
                   "then press R to reload.", icon=":material/hourglass_top:")


main()