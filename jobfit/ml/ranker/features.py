"""Features for the ranker, each in [0, 1], plus the filters.

Every feature is a simple, explainable number, so "why is this job #3?" has
an answer in the feed: fit 0.86 x weight 0.42 = 0.36 points, and so on.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime

from ..fit.score import in_india, is_entry_level
from ..fit.skills import years_required

FEATURES = ("fit", "salary", "location", "company", "freshness")
# which priority slider (profile.json) weighs which feature
PRIORITY_OF = {"fit": "fit", "salary": "salary", "location": "location", "company": "company",
               "freshness": "deadline"}
# fit models, best first (Day 4 results): use the best one that scored the job
FIT_MODELS = ("rung3_bi_encoder", "rung4_cross_encoder", "rung2_gbdt", "rung1_logreg",
              "rung0_tfidf_cosine")
DIRECT_BOARDS = ("greenhouse", "lever", "ashby", "workday", "smartrecruiters")     # the employer's own careers site

CITY_ALIASES = {"bengaluru": ("bengaluru", "bangalore", "ka, india"),
                "delhi": ("delhi", "new delhi", "gurugram", "gurgaon", "noida", "ncr")}


# A job no fit model has scored yet (collected after the last scoring run).
# Pessimistic on purpose: on the first real run these got 0.5 and, helped by
# salary and freshness, "Performance Marketing" ranked above every ML intern.
MISSING_FIT = 0.25


# ------------------------------------------------------------- the scores
def percentiles(values: list[float]) -> list[float]:
    """Each value's rank among all, from 0 (lowest) to 1 (highest); ties share."""
    if len(values) == 1:
        return [0.5]
    order = sorted(values)
    pos = {}
    for i, v in enumerate(order):
        pos.setdefault(v, []).append(i)
    return [sum(pos[v]) / len(pos[v]) / (len(values) - 1) for v in values]


def load_scores(db) -> tuple[dict, dict, dict]:
    """fit[job_id] = (percentile, model, matched, missing, raw score);
    scam[job_id] = (score, flagged, flags); counts of fit scores per model.

    The fit feature is the job's PERCENTILE among all jobs that model scored,
    not the raw probability: the bi-encoder puts most jobs between 0.6 and
    0.9, so raw scores barely separate jobs, and different models (bi-encoder
    for old jobs, GBDT for new ones) would not be on the same scale."""
    fit, counts = {}, {}
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "fit_scores" in tables:
        rank = {m: i for i, m in enumerate(FIT_MODELS)}
        by_model: dict[str, list] = {}
        for row in db.conn.execute("SELECT job_id, model, score, matched, missing FROM fit_scores"):
            by_model.setdefault(row[1], []).append(row)
        for model, rows in by_model.items():
            counts[model] = len(rows)
            for (job_id, _, score, matched, missing), pct in zip(rows, percentiles([r[2] for r in rows])):
                old = fit.get(job_id)
                if old is None or rank.get(model, 99) < rank.get(old[1], 99):
                    fit[job_id] = (pct, model, matched, missing, score)
    scam = {}
    if "scam_scores" in tables:
        for job_id, score, flagged, flags in db.conn.execute(
                "SELECT job_id, score, flagged, flags FROM scam_scores"):
            old = scam.get(job_id)
            if old is None or score > old[0]:            # several models: keep the most cautious
                scam[job_id] = (score, bool(flagged), flags)
    return fit, scam, counts


# --------------------------------------------------------------- features
def monthly(amount: float | None, period: str) -> float | None:
    if amount is None:
        return None
    return {"year": amount / 12, "month": amount, "week": amount * 4.33, "day": amount * 22,
            "hour": amount * 160}.get(period)


def salary_feature(job: dict, want_min: float, currency: str = "INR") -> float:
    """1 when the job pays at least your minimum, less in proportion when it
    pays less, 0.5 when it does not say (most postings) or pays in another
    currency (no exchange-rate guessing)."""
    if not want_min:
        return 0.5
    cur = (job.get("salary_currency") or "").upper()
    if cur and cur != currency.upper():
        return 0.5
    pay = monthly(job.get("salary_max") or job.get("salary_min"), job.get("salary_period") or "")
    if pay is None or pay <= 0:
        return 0.5
    return min(1.0, pay / want_min)


def location_feature(job: dict, cities: list[str], remote_ok: bool) -> float:
    loc = (job.get("location") or "").lower()
    for city in cities:
        c = city.lower()
        if any(a in loc for a in CITY_ALIASES.get(c, (c,))):
            return 1.0
    if job.get("is_remote") or "remote" in loc:
        return 0.9 if remote_ok else 0.2
    return 0.5 if in_india(job, []) else 0.0


def company_feature(job: dict) -> float:
    """A posting on the employer's own careers board is a real opening at a
    known company; a job-portal listing may be an agency or a reseller.
    A news-post job counts as the employer's own when the post links to the
    company's page (that page is what you open); with only the post, it
    counts like a portal listing."""
    kind = job.get("source", "").split(":")[0]
    if kind == "news":
        raw = job.get("raw") or {}
        if isinstance(raw, str):
            raw = json.loads(raw or "{}")
        return 1.0 if raw.get("official_link", True) else 0.5
    return 1.0 if kind in DIRECT_BOARDS else 0.5


def _when(job: dict) -> date | None:
    for key in ("posted_at", "first_seen"):
        v = job.get(key)
        if v:
            try:
                return datetime.fromisoformat(str(v).replace("Z", "+00:00")[:19]).date()
            except ValueError:
                continue
    return None


def freshness_feature(job: dict, today: date) -> float:
    """Halves every 14 days: a job posted today is 1.0, four weeks old 0.25.
    Jobs carry no deadline, so being early is the closest thing."""
    d = _when(job)
    if d is None:
        return 0.5
    return math.exp(-math.log(2) * max(0, (today - d).days) / 14)


def job_features(job: dict, fit: dict, profile, today: date) -> dict[str, float]:
    f = fit.get(job["id"])
    return {"fit": f[0] if f else MISSING_FIT,
            "salary": salary_feature(job, profile.salary_min, profile.salary_currency),
            "location": location_feature(job, profile.cities, profile.remote_ok),
            "company": company_feature(job),
            "freshness": freshness_feature(job, today)}


# ---------------------------------------------------------------- filters
_URL_YEARS = re.compile(r"-(\d{1,2})-to-(\d{1,2})-years")


def min_years(job: dict) -> float:
    """Years of experience the job asks for. Naukri puts it in the link
    ("...-chennai-3-to-8-years-231226..."), others in the text."""
    m = _URL_YEARS.search(job.get("url") or "")
    if m:
        return float(m.group(1))
    return years_required(f"{job.get('title', '')} {job.get('description', '')}")


def entry_ok(job: dict, experience_years: float) -> bool:
    """An entry-level title AND no more experience asked than you have + 1.
    Day 3's title check alone let "Agentic AI & Data Engineer, 3 to 8 years"
    through because its title has no seniority word."""
    return is_entry_level(job.get("title", "")) and min_years(job) <= experience_years + 1


# Role filter. A job is "technical" when its TITLE names technical work and
# no non-technical role. Non-technical wins, because the fit model matched
# "Sales Intern (AI or ML background)" on its AI/ML words: the job is sales.
_TECH = re.compile(
    r"\b(ai|a\.i\.|ml|mlops|llm|genai|gen ai|generative|machine learning|deep learning|nlp|"
    r"computer vision|data|analytics|analyst|scientist|science|research|python|java|"
    r"software|developer|engineer|engineering|sde|programmer|backend|back end|full stack|"
    r"fullstack|devops|cloud|fde|forward deployed|automation|technical|technology|"
    r"artificial intelligence|robotics|quant|researcher|it|web|front ?end|mobile|android|ios|"
    r"app|fpga|vlsi|embedded|firmware|iot|cyber|security|qa|testing|sql|annotation)\b", re.I)
_NON_TECH = re.compile(
    r"\b(sales|marketing|business development|bde|bdm|hr|human resources?|talent|recruit\w*|"
    r"customer|client servic\w*|ui|ux|graphic|visual design|content|writer|copywrit\w*|"
    r"finance|accounts?|accounting|operations|mis|admin\w*|legal|social media|seo|"
    r"tele(?:calling|caller|sales)|counsel+or|product management|founder'?s office|data entry|"
    r"animation|video edit\w*|creative)\b", re.I)


def is_technical(title: str) -> bool:
    t = title or ""
    return bool(_TECH.search(t)) and not _NON_TECH.search(t)


def near_dup_key(job: dict) -> tuple[str, str]:
    """Company's first word + the title's words in order of the alphabet.
    Catches what portal-level dedup missed on Day 4: "Askgalore digital Indi"
    vs "Askgalore Digital", and Satyukt in "KA, India" vs "Bengaluru"."""
    words = re.findall(r"[a-z0-9]+", (job.get("company") or "").lower())
    first = next((w for w in words if len(w) >= 3), words[0] if words else "")
    title = " ".join(sorted(re.findall(r"[a-z0-9]+", (job.get("title") or "").lower())))
    return first, title