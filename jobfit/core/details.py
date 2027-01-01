"""The facts a job seeker looks for first, pulled out of each posting.

Job sites put these on every card (Internshala: start date, duration,
stipend, apply by, posted; Naukri: experience, salary, location, skills).
Our sources give them in different places: a structured field from the
portal when there is one (salary, Naukri's experience range and work mode,
Greenhouse's application deadline), else a pattern in the description
("Apply by 15 Jan 2027", "6-month internship", "B.Tech / M.Tech").

Every fact says where it came from, and a fact we could not find is
"Not stated": a guess shown as a fact would be worse than a gap.
"""
from __future__ import annotations

import ast
import json
import re
from datetime import date, datetime

from ..sources.notices import _DATE, _DATE_DMY_WORD, _DATE_MDY_WORD, _MONTHS, _iso

NOT_STATED = "Not stated"


# ------------------------------------------------------------------ helpers
def inr(n: float) -> str:
    """15000 -> "15,000"; 1250000 -> "12,50,000" (Indian digit grouping)."""
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def plain(md: str) -> str:
    """Markdown/HTML-ish description -> plain sentences."""
    t = re.sub(r"<[^>]+>", " ", md or "")
    t = re.sub(r"[#*_`>|]+", " ", t)
    t = re.sub(r"^\s*[-+]\s+", "", t, flags=re.M)
    t = re.sub(r"-{3,}|={3,}", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _raw(job: dict) -> dict:
    r = job.get("raw") or {}
    if isinstance(r, str):
        try:
            r = json.loads(r)
        except ValueError:
            r = {}
    return r


def _dates_in(text: str) -> list[date]:
    out = []
    for rx, order in ((_DATE, "dmy"), (_DATE_DMY_WORD, "dWy"), (_DATE_MDY_WORD, "Wdy")):
        for m in rx.finditer(text or ""):
            g = m.groups()
            if order == "dmy":
                d, mo, y = g[0], g[1], g[2]
            elif order == "dWy":
                d, mo, y = g[0], str(_MONTHS[g[1][:3].lower()]), g[2]
            else:
                mo, d, y = str(_MONTHS[g[0][:3].lower()]), g[1], g[2]
            iso = _iso(d, mo, y)
            if iso:
                out.append((m.start(), date.fromisoformat(iso)))
    return [d for _, d in sorted(out)]


def _after(text: str, rx: re.Pattern, width: int = 60) -> list[str]:
    """The text just after each match of rx (where the date or value sits)."""
    return [text[m.end():m.end() + width] for m in rx.finditer(text)]


# -------------------------------------------------------------------- facts
def pay(job: dict) -> tuple[str, str]:
    """(text, source). Portal salary first, else a stipend in the text."""
    lo, hi = job.get("salary_min"), job.get("salary_max")
    cur = (job.get("salary_currency") or "INR").upper()
    period = job.get("salary_period") or ""
    if lo or hi:
        lo, hi = lo or hi, hi or lo
        if cur == "INR":
            if period == "year":
                f = lambda v: f"{v / 1e5:.1f}".rstrip("0").rstrip(".")
                rng = f(lo) if lo == hi else f"{f(lo)}–{f(hi)}"
                return f"₹{rng} LPA", "portal"
            rng = inr(lo) if lo == hi else f"{inr(lo)}–{inr(hi)}"
            return f"₹{rng} /{period or 'month'}", "portal"
        sym = {"USD": "$", "EUR": "€", "GBP": "£"}.get(cur, cur + " ")
        rng = f"{lo:,.0f}" if lo == hi else f"{lo:,.0f}–{hi:,.0f}"
        return f"{sym}{rng} /{period or 'year'}", "portal"
    m = re.search(r"(?:stipend|salary|ctc|compensation)[^.\n]{0,40}?(?:₹|rs\.?|inr)\s*([\d,]{4,9})"
                  r"(?:\s*(?:-|–|to)\s*(?:₹|rs\.?|inr)?\s*([\d,]{4,9}))?", job.get("description") or "", re.I)
    if m:
        a = float(m.group(1).replace(",", ""))
        b = float(m.group(2).replace(",", "")) if m.group(2) else a
        rng = inr(a) if a == b else f"{inr(a)}–{inr(b)}"
        return f"₹{rng}", "description"
    if re.search(r"\bunpaid\b", job.get("description") or "", re.I):
        return "Unpaid", "description"
    return NOT_STATED, ""


_APPLY = re.compile(r"(apply by|apply before|last date(?: to apply| of application| for (?:receipt of )?applications?)?|"
                    r"applications? (?:close|closing|deadline)(?: on| date)?|deadline(?: to apply)?|closing date)"
                    r"\s*(?:is|:|-|–|on)?\s*", re.I)


def apply_by(job: dict) -> tuple[str | None, str]:
    """ISO date and source."""
    r = _raw(job)
    dl = r.get("application_deadline")                            # Greenhouse field
    if not dl and r.get("last date"):                             # news post's "Last date" field
        ds = _dates_in(str(r["last date"]))
        if ds:
            return ds[0].isoformat(), "news post"
    if dl:
        try:
            return datetime.fromisoformat(str(dl).replace("Z", "+00:00")).date().isoformat(), "portal"
        except ValueError:
            pass
    for chunk in _after(job.get("description") or "", _APPLY):
        ds = _dates_in(chunk)
        if ds:
            return ds[0].isoformat(), "description"
    return None, ""


_START = re.compile(r"(start date|joining date|date of joining|start(?:s|ing)? (?:on|from|in|by)|"
                    r"internship (?:starts|begins)|commenc\w+ (?:on|from))\s*(?::|-|–)?\s*", re.I)
_IMMEDIATE = re.compile(r"\b(immediate(?:ly)? (?:joiner|joining|start)|start(?:s)? immediately|"
                        r"join immediately|immediate joiners?)\b", re.I)
_SEASON = re.compile(r"\b(summer|winter|spring|fall|autumn)\s+(20\d\d)\b", re.I)
_MONTH_YEAR = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+(20\d\d)\b", re.I)


def start(job: dict) -> tuple[str, str]:
    text = job.get("description") or ""
    for chunk in _after(text, _START):
        ds = _dates_in(chunk)
        if ds:
            return ds[0].strftime("%d %b %Y"), "description"
        m = _MONTH_YEAR.search(chunk[:30])
        if m:
            return f"{m.group(1).title()[:3]} {m.group(2)}", "description"
        if re.match(r"\s*immediate", chunk, re.I):
            return "Immediately", "description"
    if _IMMEDIATE.search(text):
        return "Immediately", "description"
    m = _SEASON.search(job.get("title") or "") or _SEASON.search(text[:600])
    if m:
        return f"{m.group(1).title()} {m.group(2)}", "title" if _SEASON.search(job.get("title") or "") else "description"
    return NOT_STATED, ""


_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_DURATION = re.compile(r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
                       r"(?:\s*(?:-|–|to)\s*(\d{1,2}))?[\s-]*(month|week)s?\b", re.I)


def duration(job: dict) -> tuple[str, str]:
    """Only where the text ties the period to the internship or role, so
    "3+ months of experience" or "every 6 months" are not read as duration."""
    text = job.get("description") or ""
    for m in _DURATION.finditer(text):
        around = text[max(0, m.start() - 60):m.end() + 40].lower()
        if not re.search(r"intern|duration|program|tenure|contract|full[- ]time|paid", around):
            continue
        if re.search(r"experience|every|notice|within|after|probation", around[40:110]):
            continue
        a = m.group(1).lower()
        a = str(_WORDS.get(a, a))
        unit = m.group(3).lower()
        n = f"{a}–{m.group(2)}" if m.group(2) else a
        return f"{n} {unit}{'' if n == '1' else 's'}", "description"
    return NOT_STATED, ""


_DEGREES = [
    (r"\bb\.?\s?tech\b|\bb\.?e\.?(?=\W)(?!\w)|bachelor of engineering|bachelor of technology", "B.Tech/B.E."),
    (r"\bm\.?\s?tech\b|\bm\.?e\.(?=\W)|master of technology", "M.Tech/M.E."),
    (r"\bmca\b", "MCA"), (r"\bbca\b", "BCA"),
    (r"\bb\.?\s?sc\b", "B.Sc"), (r"\bm\.?\s?sc\b", "M.Sc"), (r"\bmba\b", "MBA"),
    (r"\bph\.?\s?d\b", "PhD"), (r"\bdiploma\b", "Diploma"),
    (r"bachelor'?s", "Bachelor's"), (r"master'?s", "Master's"),
]
_STUDENT = re.compile(r"\b(pursuing|currently enrolled|final[- ]year|pre[- ]final|penultimate|"
                      r"(?:20\d\d)\s*(?:batch|graduates?|passouts?)|graduating in\s*20\d\d|"
                      r"expected graduation)\b", re.I)


def qualification(job: dict) -> tuple[str, str]:
    r = _raw(job)
    for key in ("degree and batch", "qualification"):               # news post fields
        v = str(r.get(key) or "")
        if v and not re.match(r"not stated", v, re.I):
            return v[:80], "news post"
    text = job.get("description") or ""
    found = []
    for rx, name in _DEGREES:
        if re.search(rx, text, re.I) and name not in found:
            found.append(name)
    # "Bachelor's" adds nothing next to B.Tech/B.Sc; same for "Master's"
    if any(f in found for f in ("B.Tech/B.E.", "B.Sc", "BCA")) and "Bachelor's" in found:
        found.remove("Bachelor's")
    if any(f in found for f in ("M.Tech/M.E.", "M.Sc", "MCA", "MBA")) and "Master's" in found:
        found.remove("Master's")
    for m in _STUDENT.finditer(text):                    # "pursuing", "2027 batch", "final year"
        word = m.group(1).strip().lower().replace("currently enrolled", "students")
        if word not in found:
            found.append(word)
    # "2028 batch", "graduating in 2028", "2027 graduates"... -> one "batch 2027/2028"
    years = sorted({y for f in found for y in re.findall(r"\b20\d\d\b", f)})
    if years:
        found = [f for f in found if not re.search(r"\b20\d\d\b", f)] + [f"batch {'/'.join(years)}"]
    if re.search(r"\bcgpa\b|\bgpa\b", text, re.I):
        found.append("CGPA cut-off")
    return (" · ".join(found[:5]), "description") if found else (NOT_STATED, "")


def experience(job: dict) -> tuple[str, str]:
    r = _raw(job)
    if r.get("experience_range"):
        return str(r["experience_range"]).replace("Yrs", "years"), "portal"
    if r.get("experienceLevel"):                                   # SmartRecruiters
        return str(r["experienceLevel"]), "portal"
    if r.get("experience") and not re.match(r"not stated", str(r["experience"]), re.I):
        return str(r["experience"])[:60], "news post"
    m = re.search(r"-(\d{1,2})-to-(\d{1,2})-years", job.get("url") or "")
    if m:
        return f"{m.group(1)}–{m.group(2)} years", "portal"
    m = re.search(r"(\d{1,2})\+?\s*(?:-|–|to)?\s*(\d{1,2})?\+?\s*years?\s+(?:of\s+)?(?:\w+\s+){0,3}experience",
                  job.get("description") or "", re.I)
    if m:
        return (f"{m.group(1)}–{m.group(2)} years" if m.group(2) else f"{m.group(1)}+ years"), "description"
    if re.search(r"\b(fresher|freshers|no experience|0 years)\b", job.get("description") or "", re.I):
        return "Fresher", "description"
    return NOT_STATED, ""


def work_mode(job: dict) -> str:
    r = _raw(job)
    v = str(r.get("work_from_home_type") or r.get("workplaceType") or "").lower()
    loc = (job.get("location") or "").lower()
    if "hybrid" in v or "hybrid" in loc:
        return "Hybrid"
    if job.get("is_remote") or "remote" in v or "remote" in loc or "work from home" in v:
        return "Remote"
    if v:
        return "On-site"
    if re.search(r"\bhybrid\b", job.get("description") or "", re.I):
        return "Hybrid"
    return "On-site" if job.get("location") else NOT_STATED


def openings(job: dict) -> int | None:
    v = _raw(job).get("vacancy_count")
    try:
        if v not in (None, "", "None"):
            return int(float(v))
    except ValueError:
        pass
    m = re.search(r"(?:no\.? of vacancies|vacancies|openings|positions)\W{0,8}(\d{1,3})", job.get("description") or "", re.I)
    return int(m.group(1)) if m else None


def posted(job: dict, today: date) -> tuple[date | None, str]:
    for key in ("posted_at", "first_seen"):
        v = job.get(key)
        if v:
            try:
                d = datetime.fromisoformat(str(v).replace("Z", "+00:00")[:19]).date()
            except ValueError:
                continue
            days = (today - d).days
            label = ("today" if days <= 0 else "yesterday" if days == 1 else f"{days} days ago"
                     if days < 30 else f"{days // 30} month{'s' if days >= 60 else ''} ago")
            return d, label if key == "posted_at" else f"seen {label}"
    return None, NOT_STATED


def skills(job: dict) -> list[str]:
    v = _raw(job).get("skills")
    if isinstance(v, str) and v.startswith("["):
        try:
            v = ast.literal_eval(v)                          # stored as "['python', 'sql']"
        except (ValueError, SyntaxError):
            v = None
    if isinstance(v, str):
        v = v.split(",")
    return [s.strip() for s in (v or []) if s and s.strip()][:12]


def summary(job: dict, n: int = 260) -> str:
    """The first real sentences, skipping headings and the title repeated."""
    text = plain(job.get("description") or "")
    title = (job.get("title") or "").lower()
    if text.lower().startswith(title):
        text = text[len(title):].strip(" -–:")
    if len(text) <= n:
        return text
    cut = text[:n]
    return cut[:cut.rfind(" ")] + "…"


def employment(job: dict) -> str:
    return {"internship": "Internship", "full_time": "Full-time", "part_time": "Part-time",
            "contract": "Contract"}.get(job.get("job_type") or "", "Job")


def facts(job: dict, today: date | None = None) -> dict:
    """Everything a job card and the details view show."""
    today = today or date.today()
    r = _raw(job)
    p, p_src = pay(job)
    ab, ab_src = apply_by(job)
    st, st_src = start(job)
    du, du_src = duration(job)
    q, q_src = qualification(job)
    ex, ex_src = experience(job)
    pd, pd_label = posted(job, today)
    rating = r.get("company_rating")
    try:
        rating = float(rating) if rating not in (None, "", "None") else None
    except ValueError:
        rating = None
    days_left = (date.fromisoformat(ab) - today).days if ab else None
    return {
        "pay": p, "pay_source": p_src,
        "apply_by": ab, "apply_by_source": ab_src, "days_left": days_left,
        "start": st, "start_source": st_src,
        "duration": du, "duration_source": du_src,
        "qualification": q, "qualification_source": q_src,
        "experience": ex, "experience_source": ex_src,
        "work_mode": work_mode(job), "employment": employment(job),
        "openings": openings(job), "posted": pd.isoformat() if pd else None, "posted_label": pd_label,
        "rating": rating, "reviews": r.get("company_reviews_count"),
        "skills": skills(job), "summary": summary(job),
        "has_description": bool((job.get("description") or "").strip()),
        "portal": (f"{r.get('news_site', 'news')} (news post)" if (job.get("source") or "").startswith("news:")
                   else (job.get("source") or "").replace("jobspy:", "").split(":")[0].title()),
        "via": r.get("via"),
    }