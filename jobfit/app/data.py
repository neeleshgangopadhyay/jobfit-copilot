"""What the dashboard shows, as plain Python: no Streamlit in this file.

Keeping the logic here (and the page layout in streamlit_app.py) means it
runs and is tested on Windows, where Streamlit's compiled files are blocked,
and the pages stay thin: they only draw what these functions return.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ..core.db import Database
from ..core.details import facts
from ..core.profile import Profile, load_profile, read_resume_text, validate
from ..core.schema import JOB_TYPES
from ..ml.fit.skills import extract_skills
from ..ml.notices.labels import CLASSES, FOR_STUDENTS
from ..ml.ranker import rank as R
from ..ml.ranker import store
from ..ml.ranker.features import near_dup_key
from ..ml.ranker.model import evaluate, weights
from ..ml.ranker.skillgap import SOFT, skill_gaps
from ..sources.news import clean_post_text, post_closed

STATUSES = ("saved", "applied", "interview", "offer", "rejected", "withdrawn")
SORTS = ("Best for me", "Best resume match", "Newest", "Highest pay", "Apply-by soonest")
CITIES = ("Bengaluru", "Delhi", "Mumbai", "Hyderabad", "Pune", "Chennai", "Kolkata", "Bhopal",
          "Noida", "Gurugram", "Ahmedabad", "Indore", "Jaipur", "Chandigarh", "Kochi")
CLASS_HELP = dict(CLASSES)
NEWS_MODES = ("include", "exclude", "only")


def is_news(job: dict) -> bool:
    """Found through a third-party news post (e.g. Freshershunt), not read
    from the employer's or a job portal's own listing."""
    return (job.get("source") or "").startswith("news:")


def _same_drive_key(row: dict) -> str | None:
    """Two news posts are the same drive when they send you to the same
    company page (query string and trailing slash ignored)."""
    j = row["job"]
    if not (j.get("raw") or {}).get("official_link", True):
        return None
    u = (j.get("url") or "").split("?")[0].split("#")[0].rstrip("/").lower()
    return u.removeprefix("https://").removeprefix("http://").removeprefix("www.") or None


def merge_same_drives(rows: list[dict]) -> list[dict]:
    """Keep the best-ranked copy of each drive; the others become
    row["also_via"] = [(site, post url)], shown as "also posted on"."""
    kept, seen = [], {}
    for r in rows:
        key = _same_drive_key(r) if is_news(r["job"]) else None
        if key and key in seen:
            raw = r["job"].get("raw") or {}
            seen[key].setdefault("also_via", []).extend([(raw.get("news_site") or "?", raw.get("via") or "")]
                                                        + r.get("also_via", []))   # and its own copies
            continue
        if key:
            seen[key] = r
        kept.append(r)
    return kept


def tables(db: Database) -> set[str]:
    return {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


# -------------------------------------------------------------------- feed
def _with_borrowed_description(db: Database, rows: list[dict]) -> None:
    """A job without a description (Naukri and Glassdoor search results have
    none) borrows one from another copy of the same job, e.g. Askgalore's
    Glassdoor copy from the copy on askgalore.com."""
    need = {near_dup_key(r["job"]) for r in rows if not (r["job"].get("description") or "").strip()}
    if not need:
        return
    found: dict[tuple, dict] = {}
    for j in db.list_jobs(limit=1_000_000):
        k = near_dup_key(j)
        if k in need and (j.get("description") or "").strip() and k not in found:
            found[k] = j
    for r in rows:
        k = near_dup_key(r["job"])
        if not (r["job"].get("description") or "").strip() and k in found:
            r["job"] = dict(r["job"], description=found[k]["description"],
                            description_from=found[k]["source"])


def _monthly_pay(job: dict) -> float:
    v = job.get("salary_max") or job.get("salary_min")
    if not v or (job.get("salary_currency") or "INR").upper() != "INR":
        return 0.0
    return {"year": v / 12, "month": v, "hour": v * 160}.get(job.get("salary_period") or "", 0.0)


def feed(db: Database, profile, india_only=True, any_level=False, show_marked=False,
         search: str = "", tech_only: bool = True, sort: str = "Best for me",
         modes: tuple = (), min_pay: float = 0, posted_within: int = 0,
         with_description: bool = False, today: date | None = None,
         news: str = "include", stale_days: int = 0) -> tuple[list[dict], dict]:
    """The ranked feed (same ranker as the command line) plus a summary.
    tech_only (on by default here) hides sales, HR, design and other
    non-technical roles that the fit model matched on their AI/ML words.
    news: "include", "exclude" (jobs found through third-party news posts
    left out) or "only" (just those, for the News drives page).
    stale_days > 0 hides news drives older than that which give no closing
    date (they never expire by themselves). Copies of one drive posted on
    two news sites are merged (merge_same_drives).
    Each row also gets r["facts"]: pay, apply-by, start, duration..."""
    if news not in NEWS_MODES:
        raise ValueError(f"news must be one of {NEWS_MODES}")
    today = today or date.today()
    rows, learner, info = R.feed(db, profile, india_only, any_level, show_marked, tech_only)
    if news != "include":
        rows = [r for r in rows if is_news(r["job"]) == (news == "only")]
    if search.strip():
        words = search.lower().split()
        # the source is searchable too: "news" or "freshershunt" finds the news drives
        rows = [r for r in rows if all(w in f"{r['job']['title']} {r['job']['company']} "
                                            f"{r['job']['location']} {r['job']['source']}".lower()
                                       for w in words)]
    _with_borrowed_description(db, rows)
    for r in rows:
        if is_news(r["job"]):                           # posts stored before the cleaner existed
            raw = r["job"].get("raw") or {}
            text = r["job"].get("description") or ""
            # "This drive has closed", "Internship 2027 is closed", "Bangalore — Closed"
            r["closed_post"] = bool(raw.get("closed")) or post_closed(f"{text}\n{r['job'].get('location') or ''}")
            r["job"] = dict(r["job"], description=clean_post_text(text, raw.get("post_title") or ""))
    w = weights(profile.priorities)
    for r in rows:
        # feature, value, points: the slider features, or the learned blend's inputs
        r["why"] = [(f, r["feats"][f], r["parts"][f]) for f in r["parts"]]
        f = r["fit"]
        r["matched"] = json.loads(f[2] or "[]") if f else []
        r["missing"] = [m for m in json.loads(f[3] or "[]") if m not in SOFT] if f else []
        r["facts"] = facts(r["job"], today)
        r["monthly_pay"] = _monthly_pay(r["job"])
    if modes:
        rows = [r for r in rows if r["facts"]["work_mode"] in modes]
    if min_pay:
        rows = [r for r in rows if r["monthly_pay"] >= min_pay]
    if posted_within:
        rows = [r for r in rows if r["facts"]["posted"]
                and (today - date.fromisoformat(r["facts"]["posted"])).days <= posted_within]
    if with_description:
        rows = [r for r in rows if r["facts"]["has_description"]]
    rows = [r for r in rows if r["facts"]["days_left"] is None or r["facts"]["days_left"] >= 0]  # closed
    rows = [r for r in rows if not r.get("closed_post")]       # the news post says the drive is over
    if stale_days:
        rows = [r for r in rows if not (is_news(r["job"]) and r["facts"]["apply_by"] is None
                                        and r["facts"]["posted"]
                                        and (today - date.fromisoformat(r["facts"]["posted"])).days > stale_days)]
    if sort == "Best resume match":
        rows.sort(key=lambda r: -r["feats"]["fit"])
    elif sort == "Newest":
        rows.sort(key=lambda r: r["facts"]["posted"] or "", reverse=True)
    elif sort == "Highest pay":
        rows.sort(key=lambda r: -r["monthly_pay"])
    elif sort == "Apply-by soonest":
        rows.sort(key=lambda r: r["facts"]["apply_by"] or "9999")
    if news != "exclude":
        rows = merge_same_drives(rows)
        for r in rows:                                  # "also on jobcode.in" once, never its own site
            if r.get("also_via"):
                own = (r["job"].get("raw") or {}).get("news_site")
                r["also_via"] = list({s: (s, u) for s, u in r["also_via"] if s != own}.values())
    info.update(weights=w, learner_share=learner.share, learned=learner.weights(), n_marks=learner.n)
    return rows, info


def overview(db: Database, today: date | None = None) -> dict:
    """The numbers at the top of the Feed page."""
    marks = Counter(m["action"] for m in store.marks(db))
    n = notices(db, today)
    soon = [d for d in (n["open"] if n else []) if d["days_left"] <= 7]
    return {"saved": marks.get("save", 0), "applied": marks.get("applied", 0),
            "skipped": marks.get("skip", 0), "notices_open": len(n["open"]) if n else 0,
            "notices_soon": len(soon)}


def mark(db: Database, row: dict, action: str) -> None:
    """Save / Skip / Applied from a feed card (by job, not by position)."""
    store.mark(db, [{"job_id": row["job"]["id"], "prior": row["prior"], "x": row["x"]}], action)


def unmark(db: Database, job_id: str) -> None:
    store.unmark(db, [job_id])


# ----------------------------------------------------------------- notices
def notices(db: Database, today: date | None = None, classes=FOR_STUDENTS) -> dict | None:
    """Open notices by deadline, undated ones, and closed ones; None until
    python -m jobfit.ml.notices.classify has run once."""
    if "notice_classes" not in tables(db):
        return None
    today = today or date.today()
    rows = db.conn.execute(
        "SELECT n.id, n.page_name, n.url, n.title, n.first_seen, c.label, c.prob, c.source, c.end_date "
        "FROM notices n JOIN notice_classes c ON c.notice_id = n.id").fetchall()
    out = {"open": [], "undated": [], "closed": [], "counts": Counter()}
    for r in rows:
        d = dict(r)
        out["counts"][d["label"]] += 1
        if d["label"] not in classes:
            continue
        if not d["end_date"]:
            out["undated"].append(d)
            continue
        d["days_left"] = (date.fromisoformat(d["end_date"]) - today).days
        out["open" if d["days_left"] >= 0 else "closed"].append(d)
    out["open"].sort(key=lambda d: d["end_date"])
    out["undated"].sort(key=lambda d: d["first_seen"], reverse=True)
    out["closed"].sort(key=lambda d: d["end_date"], reverse=True)
    return out


def _ics_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", " ")


def ics(open_notices: list[dict], now: datetime | None = None) -> str:
    """A calendar file of closing dates (all-day events, reminder 2 days
    before). Opens in Google Calendar, Outlook or the Windows Calendar app."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//JobFit Copilot//Notices//EN",
             "CALSCALE:GREGORIAN"]
    for n in open_notices:
        day = date.fromisoformat(n["end_date"])
        lines += ["BEGIN:VEVENT", f"UID:{n['id']}@jobfit-copilot", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
                  f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
                  f"SUMMARY:{_ics_text('Closes: ' + n['title'][:120])}",
                  f"DESCRIPTION:{_ics_text(n['page_name'] + ' - ' + n['url'])}",
                  f"URL:{n['url']}",
                  "BEGIN:VALARM", "ACTION:DISPLAY", "TRIGGER:-P2D",
                  f"DESCRIPTION:{_ics_text('2 days left: ' + n['title'][:80])}", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"            # the iCalendar standard wants CRLF


# ----------------------------------------------------------------- tracker
def tracker(db: Database) -> list[dict]:
    rows = db.conn.execute(
        "SELECT a.job_id, a.status, a.notes, a.updated_at, j.title, j.company, j.location, j.url "
        "FROM applications a JOIN jobs j ON j.id = a.job_id ORDER BY a.updated_at DESC").fetchall()
    order = {s: i for i, s in enumerate(STATUSES)}
    return sorted((dict(r) for r in rows), key=lambda r: order.get(r["status"], 99))


def set_status(db: Database, job_id: str, status: str, notes: str) -> None:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    db.set_application(job_id, status, notes)


def remove_from_tracker(db: Database, job_id: str) -> None:
    """Drop a job from the tracker. Your ranker mark stays (use Undo in the feed)."""
    with db.transaction() as conn:
        conn.execute("DELETE FROM applications WHERE job_id = ?", (job_id,))


# ---------------------------------------------------------------- insights
def insights(db: Database, profile, rows: list[dict], project_root: Path) -> dict:
    """Skill gaps, fit-score spread, your marks and the ranker's evaluation."""
    try:
        resume = read_resume_text(profile, project_root)
    except (FileNotFoundError, RuntimeError, ValueError):
        resume = ""
    best = sorted((r for r in rows if r["fit"]), key=lambda r: -r["feats"]["fit"])[:50]
    raw = [r["fit"][4] for r in rows if r["fit"]]
    bins = Counter(min(int(s * 10), 9) for s in raw)
    marks = store.marks(db)
    return {
        "gaps": skill_gaps(resume, [r["job"] for r in best]) if resume else [],
        "n_best": len(best),
        "fit_hist": [(f"{10 * b}-{10 * b + 10}%", bins.get(b, 0)) for b in range(10)],
        "marks": Counter(m["action"] for m in marks),
        "marks_by_day": sorted(Counter(m["day"] for m in marks).items()),
        "evaluation": evaluate(marks),
        "has_resume": bool(resume),
    }


# ----------------------------------------------------------------- sources
def sources(db: Database) -> dict:
    per_source = {r[0]: r[1] for r in db.conn.execute(
        "SELECT source, COUNT(*) FROM jobs GROUP BY source ORDER BY COUNT(*) DESC")}
    runs = []
    for r in db.last_runs():
        state = "ok" if not r["error"] else "error"
        if not r["finished_at"]:
            state = "never finished"
        runs.append({"source": r["source"], "state": state, "fetched": r["fetched"],
                     "new": r["inserted"], "finished": (r["finished_at"] or "")[:16].replace("T", " "),
                     "error": (r["error"] or "")[:160]})
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    usage = {r[0]: r[1] for r in db.conn.execute(
        "SELECT source, calls FROM api_usage WHERE month = ?", (month,))}
    pages = {r[0]: r[1] for r in db.conn.execute(
        "SELECT page_name, COUNT(*) FROM notices GROUP BY page_name ORDER BY COUNT(*) DESC")}
    return {"per_source": per_source, "runs": runs, "api_usage": usage, "notice_pages": pages,
            "total": sum(per_source.values()), "duplicates": db.duplicate_count()}


# ----------------------------------------------------------------- profile
def save_profile(path: Path, changes: dict) -> list[str]:
    """Change some fields of profile.json. Checks the result first and keeps
    a backup (profile.json.bak), so a bad edit can never break the ranker."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    errors = validate(data, path.parent.parent)
    if errors:
        return errors
    shutil.copyfile(path, path.with_name(path.name + ".bak"))
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return []


def block_company(path: Path, company: str) -> list[str]:
    blocked = list(load_profile(path).blocked_companies)
    if company and company.lower() not in (b.lower() for b in blocked):
        blocked.append(company)
    return save_profile(path, {"blocked_companies": blocked})


# ------------------------------------------------------------------- setup
def example_profile(config_dir: Path) -> dict:
    p = config_dir / "profile.example.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return data | {"name": "", "resume_path": ""}


def current_profile(config_dir: Path) -> dict:
    """profile.json as a dict, or the example's choices when there is none."""
    p = config_dir / "profile.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else example_profile(config_dir)


MAX_RESUME_BYTES = 5_000_000


def save_resume(data: bytes, filename: str, project_root: Path) -> tuple[str, str]:
    """Store an uploaded resume as data/resume.pdf or data/resume.txt (data/
    is git-ignored). Returns (path relative to the project, its text). The
    text is read back at once, so an unreadable file is refused here and
    not discovered later by the fit scorer."""
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".txt"):
        raise ValueError("Upload a .pdf or .txt resume.")
    if len(data) > MAX_RESUME_BYTES:
        raise ValueError("That file is over 5 MB; a resume should be far smaller.")
    rel = f"data/resume{ext}"
    target = Path(project_root) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("resume.upload" + ext)              # keeps the extension the reader needs
    tmp.write_bytes(data)
    try:
        text = read_resume_text(Profile(name="x", resume_path=str(tmp.relative_to(project_root)),
                                        keywords=["x"], cities=["x"]), project_root)
    except Exception as exc:                                     # pypdf errors vary
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Could not read that file: {exc}") from None
    if len(text.strip()) < 100:
        tmp.unlink(missing_ok=True)
        raise ValueError("Almost no text came out of that file (a scanned PDF?). "
                         "Save the resume as text or a text-based PDF.")
    tmp.replace(target)
    return rel, text


def resume_skills(text: str) -> list[str]:
    return sorted(extract_skills(text))


def save_setup(config_dir: Path, answers: dict) -> list[str]:
    """Write profile.json from the Setup page. Checked first; the old file is
    kept as profile.json.bak."""
    path = config_dir / "profile.json"
    data = current_profile(config_dir) | answers
    data["job_types"] = [t for t in data.get("job_types", []) if t in JOB_TYPES] or ["internship"]
    errors = validate(data, config_dir.parent)
    if errors:
        return errors
    if path.exists():
        shutil.copyfile(path, path.with_name(path.name + ".bak"))
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return []


def rescore_command() -> list[str]:
    """Re-score every job against the (new) resume. The bi-encoder needs
    PyTorch (Ubuntu); without it the best numpy model is used."""
    cmd = [sys.executable, "-m", "jobfit.ml.fit.score", "--top", "5"]
    try:
        has_torch = importlib.util.find_spec("torch") is not None
    except ImportError:                                     # installed but blocked
        has_torch = False
    if has_torch:
        cmd += ["--model", "rung3_bi_encoder"]
    return cmd


def run_command(cmd: list[str], project_root: Path, timeout: int = 3600) -> tuple[int, str]:
    """Run one of our own commands (never user text) and return its output."""
    p = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-4000:]