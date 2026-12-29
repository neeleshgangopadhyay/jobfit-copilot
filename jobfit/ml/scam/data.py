"""EMSCAD data for the scam detector: download, clean, featurise, split.

Dataset: the Employment Scam Aegean Dataset (University of the Aegean;
17,880 job ads posted 2012-2014, 866 marked fraudulent). The same CSV as
Kaggle's "Real or Fake Job Posting Prediction", mirrored on Hugging Face under
CC0 (victor/real-or-fake-fake-jobposting-prediction), so no Kaggle login.

Three decisions worth defending in an interview:

1. Only "portable" fields go into the deployed model. EMSCAD has columns like
   has_company_logo and has_questions that are strong scam signals but do
   not exist for a job we fetch from Naukri or Lever. A model that leans on
   them scores well on EMSCAD and blind on our feed. train.py still trains
   one model WITH them, to measure what we give up.

2. Duplicate-aware split. Scammers post the same ad many times (often only the
   city changes). A random split puts copies on both sides, so the model is
   tested on ads it has memorised. We group ads by their cleaned description
   and keep each group on one side; `leak_report` measures the difference.

3. Same cleaning for training and live data. EMSCAD replaced every URL, email
   and phone number with a token like #EMAIL_3b5f...#; live ads contain real
   ones. Both are mapped to the same words (urltoken, emailtoken, phonetoken),
   or the model would learn "#EMAIL_" and never see it again.
"""
from __future__ import annotations

import csv
import hashlib
import math
import random
import re
import sys
from pathlib import Path

from ...config import DATA_DIR
from ...sources.http import FetchError, fetch_bytes
from . import redflags

DATASET_DIR = DATA_DIR / "datasets" / "emscad"
FILE = "fake_job_postings.csv"
URL = ("https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction"
       "/resolve/main/" + FILE)

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))     # long fields; 32-bit C long on Windows


# ----------------------------------------------------------------- download
def download(dest: Path = DATASET_DIR, progress=print) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / FILE
    if path.exists() and path.stat().st_size > 0:
        progress(f"   {FILE}: already downloaded")
        return path
    progress(f"   {FILE}: downloading...")
    try:
        body = fetch_bytes(URL, accept="text/csv,*/*", timeout=120, max_bytes=200_000_000)
    except FetchError as exc:
        raise RuntimeError(f"{exc}\nDownload it in your browser instead: {URL}\n"
                           f"and save it as {path}") from exc
    path.write_bytes(body)
    progress(f"   {FILE}: {len(body) / 1e6:.1f} MB")
    return path


# -------------------------------------------------------------------- clean
_EMSCAD_TOKEN = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#", re.I)
_REAL_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_REAL_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_REAL_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{8,}\d)(?!\d)")
_GLUED = re.compile(r"([a-z])([A-Z])")      # EMSCAD lost line breaks: "experienceWe offer"


def clean(text: str) -> str:
    """Same cleaning for EMSCAD and for live jobs (decision 3)."""
    t = text or ""
    t = _EMSCAD_TOKEN.sub(lambda m: f" {m.group(1).lower()}token ", t)
    t = _REAL_EMAIL.sub(" emailtoken ", t)
    t = _REAL_URL.sub(" urltoken ", t)
    t = _REAL_PHONE.sub(" phonetoken ", t)
    t = _GLUED.sub(r"\1 \2", t)
    return " ".join(t.split())


def posting_text(row: dict) -> str:
    """What the text models read: title, location, then the ad body."""
    return clean(f"{row['title']}. {row['location']}. {row['description']}")


# ------------------------------------------------------------ meta features
PORTABLE_META = ["has_salary", "is_remote", "log_chars", "short_ad", "n_email", "n_url",
                 "n_phone", "caps_ratio", "n_exclaim", "title_words", "n_money"]
EMSCAD_ONLY = ["has_company_profile", "has_logo", "has_questions", "no_employment_type",
               "no_experience_level", "no_education", "no_industry", "no_function"]
FLAG_COLS = [f"flag_{n}" for n in redflags.NAMES]


def meta_features(row: dict, emscad_extras: bool = False) -> list[float]:
    raw = f"{row['title']} {row['description']}"
    text = clean(raw)
    letters = [c for c in raw if c.isalpha()]
    feats = [
        float(bool(row.get("has_salary"))),
        float(bool(row.get("is_remote"))),
        math.log1p(len(text)),
        float(len(text) < 300),
        min(text.count("emailtoken"), 5),
        min(text.count("urltoken"), 5),
        min(text.count("phonetoken"), 5),
        sum(c.isupper() for c in letters) / max(len(letters), 1),
        min(raw.count("!"), 10),
        len(row["title"].split()),
        min(len(re.findall(r"[$₹€£]|\brs\.?\s?\d|\binr\b", raw, re.I)), 10),
    ]
    # flags read the RAW text: cleaning would hide "gmail.com" inside emailtoken
    feats += [float(v) for v in redflags.flags(raw).values()]
    if emscad_extras:
        feats += [float(bool(row.get("company_profile", "").strip())),
                  float(bool(row.get("has_logo"))), float(bool(row.get("has_questions"))),
                  *(float(not row.get(k, "").strip())
                    for k in ("employment_type", "required_experience", "required_education",
                              "industry", "function"))]
    return feats


def feature_names(emscad_extras: bool = False) -> list[str]:
    return PORTABLE_META + FLAG_COLS + (EMSCAD_ONLY if emscad_extras else [])


# --------------------------------------------------------------------- load
def group_key(row: dict) -> str:
    """Ads with the same body (ignoring case, spacing, digits) share a group."""
    body = re.sub(r"[^a-z]+", " ", clean(row["description"]).lower()).strip()
    if len(body) < 50:                        # near-empty ad: fall back to the title
        body += " | " + row["title"].lower()
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]


def from_emscad(r: dict) -> dict:
    row = {
        "title": r.get("title", "") or "",
        "location": r.get("location", "") or "",
        # our own jobs keep one description field, so merge the three EMSCAD ones
        "description": " ".join(x for x in (r.get("description"), r.get("requirements"),
                                             r.get("benefits")) if x),
        "has_salary": bool((r.get("salary_range") or "").strip()),
        "is_remote": (r.get("telecommuting") or "0").strip() == "1",
        "company_profile": r.get("company_profile", "") or "",
        "has_logo": (r.get("has_company_logo") or "0").strip() == "1",
        "has_questions": (r.get("has_questions") or "0").strip() == "1",
        "employment_type": r.get("employment_type", "") or "",
        "required_experience": r.get("required_experience", "") or "",
        "required_education": r.get("required_education", "") or "",
        "industry": r.get("industry", "") or "",
        "function": r.get("function", "") or "",
        "y": int((r.get("fraudulent") or "0").strip() == "1"),
    }
    row["group"] = group_key(row)
    return row


def from_job(job: dict) -> dict:
    """One of OUR jobs (a database row) in the same shape, portable fields only."""
    row = {"title": job.get("title") or "", "location": job.get("location") or "",
           "description": job.get("description") or "",
           "has_salary": job.get("salary_min") is not None or job.get("salary_max") is not None,
           "is_remote": bool(job.get("is_remote")), "y": 0}
    row["group"] = group_key(row)
    return row


def load_dataset(path: Path = DATASET_DIR / FILE) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [from_emscad(r) for r in csv.DictReader(f)]


# -------------------------------------------------------------------- split
def group_split(rows: list[dict], test_size: float = 0.2, seed: int = 42
                ) -> tuple[list[dict], list[dict]]:
    """Duplicate groups stay on one side, and the split is stratified: groups
    with a fraudulent ad and clean groups are split separately, so with only
    ~5% positives every side still gets its share of scams."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    rnd = random.Random(seed)
    train, test = [], []
    for has_fraud in (True, False):
        keys = sorted(k for k, g in groups.items() if any(r["y"] for r in g) == has_fraud)
        rnd.shuffle(keys)
        target = test_size * sum(len(groups[k]) for k in keys)
        n = 0
        for k in keys:
            if n < target:
                test += groups[k]
                n += len(groups[k])
            else:
                train += groups[k]
    return train, test


def leak_report(rows: list[dict], test_size: float = 0.2, seed: int = 42) -> dict:
    """What a plain random split would leak: share of test ads (and of test
    scams) whose duplicate group is also in train."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(test_size * len(rows))
    test, train = [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]
    seen = {r["group"] for r in train}
    fraud = [r for r in test if r["y"]]
    return {
        "rows": len(rows),
        "fraud": sum(r["y"] for r in rows),
        "groups": len({r["group"] for r in rows}),
        "random_split_test_in_train": round(sum(r["group"] in seen for r in test) / max(len(test), 1), 4),
        "random_split_fraud_in_train": round(sum(r["group"] in seen for r in fraud) / max(len(fraud), 1), 4),
    }


# ---------------------------------------------------------- synthetic data
# Tests and `--synthetic` smoke runs only; never reported as a result.
_REAL = ["We are a software company looking for a {role} to join our engineering team. "
         "Requirements: {skill} and {skill2}. Benefits: health insurance, paid leave.",
         "Our hospital is hiring a {role}. You will work with {skill} every day. "
         "Bachelor degree required. Apply through our careers page."]
_FAKE = ["Earn $500 per day from the comfort of your home! Data entry work, no experience "
         "required. Contact us on WhatsApp. Small registration fee of $50.",
         "URGENT hiring {role}!!! Guaranteed job, no interview. Send your bank account "
         "details and passport copy to get started. Weekly pay."]
_ROLES = ["data analyst", "nurse", "web developer", "accountant", "driver", "teacher"]
_SKILLS = ["python", "excel", "sql", "patient care", "javascript", "tally", "driving"]


def synthetic_postings(n: int = 600, fraud_rate: float = 0.15, seed: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        fake = rnd.random() < fraud_rate
        tpl = rnd.choice(_FAKE if fake else _REAL)
        if rnd.random() < 0.08:                              # some label noise, like real data
            tpl = rnd.choice(_REAL if fake else _FAKE)
        role = rnd.choice(_ROLES)
        desc = tpl.format(role=role, skill=rnd.choice(_SKILLS), skill2=rnd.choice(_SKILLS))
        desc += f" Ref {rnd.randint(1, 40)}."             # digits are ignored by group_key
        row = {"title": role.title(), "location": rnd.choice(["Pune", "Austin, TX", "London"]),
               "description": desc, "has_salary": rnd.random() < 0.3, "is_remote": rnd.random() < 0.2,
               "company_profile": "" if fake else "A trusted company since 1990.",
               "has_logo": not fake, "has_questions": rnd.random() < 0.5,
               "employment_type": "Full-time", "required_experience": "", "required_education": "",
               "industry": "", "function": "", "y": int(fake)}
        row["group"] = group_key(row)
        rows.append(row)
    return rows