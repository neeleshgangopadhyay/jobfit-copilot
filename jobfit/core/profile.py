"""The user's onboarding answers: resume, salary range, cities, priorities.

Stored as JSON (config/profile.json), not YAML or TOML: JSON is in the standard
library on every Python from 3.10 up, so nothing needs installing.

The priority weights are what make the ranker *personal*: the same job ranks
differently for someone who cares most about salary than for someone who
cares most about location. They are normalised to sum to 1 so they read as
shares ("40% of the score is fit").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .schema import JOB_TYPES

PRIORITY_KEYS = ("fit", "salary", "location", "company", "deadline")


@dataclass
class Profile:
    name: str
    resume_path: str
    keywords: list[str]                     # search terms, e.g. "machine learning intern"
    cities: list[str]                       # e.g. ["Delhi", "Bengaluru"]
    remote_ok: bool = True
    job_types: list[str] = field(default_factory=lambda: ["internship"])
    salary_min: float = 0.0                 # in salary_currency per salary_period
    salary_max: float = 0.0                 # 0 = no upper preference
    salary_currency: str = "INR"
    salary_period: str = "month"            # internships in India quote a monthly stipend
    priorities: dict[str, float] = field(default_factory=dict)
    blocked_companies: list[str] = field(default_factory=list)
    # Years of real work experience. The resume parser cannot tell school and
    # college years from job years (it read a student's resume as 15 years),
    # so when this is set the fit scorer uses it instead of guessing.
    experience_years: Optional[float] = None

    def normalised_priorities(self) -> dict[str, float]:
        """Weights rescaled to sum to 1. Missing keys count as 0."""
        raw = {k: max(0.0, float(self.priorities.get(k, 0.0))) for k in PRIORITY_KEYS}
        total = sum(raw.values())
        if total == 0:
            return {k: 1.0 / len(PRIORITY_KEYS) for k in PRIORITY_KEYS}
        return {k: v / total for k, v in raw.items()}

    def is_blocked(self, company: str) -> bool:
        c = (company or "").strip().lower()
        return any(b.strip().lower() == c for b in self.blocked_companies if b.strip())


def validate(data: dict[str, Any], base_dir: Path) -> list[str]:
    """Every problem at once, in plain words, rather than failing on the first."""
    errors: list[str] = []
    for key in ("name", "resume_path", "keywords", "cities"):
        if not data.get(key):
            errors.append(f"'{key}' is missing or empty")
    if data.get("keywords") and not all(isinstance(k, str) and k.strip() for k in data["keywords"]):
        errors.append("'keywords' must be a list of non-empty strings")
    if data.get("cities") and not all(isinstance(c, str) and c.strip() for c in data["cities"]):
        errors.append("'cities' must be a list of non-empty strings")
    for jt in data.get("job_types", []):
        if jt not in JOB_TYPES:
            errors.append(f"job type {jt!r} must be one of {JOB_TYPES}")
    lo, hi = data.get("salary_min", 0) or 0, data.get("salary_max", 0) or 0
    if lo < 0 or hi < 0:
        errors.append("salary_min and salary_max must not be negative")
    if hi and lo > hi:
        errors.append("salary_min is larger than salary_max")
    if data.get("salary_period", "month") not in ("year", "month", "hour"):
        errors.append("salary_period must be 'year', 'month' or 'hour'")
    for k, v in (data.get("priorities") or {}).items():
        if k not in PRIORITY_KEYS:
            errors.append(f"unknown priority {k!r}; use {PRIORITY_KEYS}")
        elif not isinstance(v, (int, float)) or v < 0:
            errors.append(f"priority {k!r} must be a number >= 0")
    ey = data.get("experience_years")
    if ey is not None and (not isinstance(ey, (int, float)) or ey < 0):
        errors.append("experience_years must be a number >= 0 (0 for a student)")
    rp = data.get("resume_path")
    if rp and not (base_dir / rp).exists() and not Path(rp).exists():
        errors.append(f"resume file not found: {rp}")
    return errors


def load_profile(path: str | Path) -> Profile:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/profile.example.json to config/profile.json "
            "and fill it in."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    base_dir = path.parent.parent  # paths in the profile are relative to the project root
    errors = validate(data, base_dir)
    if errors:
        raise ValueError("Profile problems:\n- " + "\n- ".join(errors))
    known = Profile.__dataclass_fields__.keys()
    return Profile(**{k: v for k, v in data.items() if k in known})


def read_text_any(path: Path) -> str:
    """Read a text file saved by any common Windows editor.

    Notepad may save as UTF-8, UTF-8 with a BOM, or the old "ANSI" code page
    (cp1252), where an en dash is byte 0x96 and UTF-8 decoding fails. Try them
    in that order; cp1252 is last because it accepts almost any byte, so it
    would happily misread real UTF-8 text if tried first.
    """
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")   # last resort: keep going, mark bad bytes


def read_resume_text(profile: Profile, project_root: str | Path) -> str:
    """Resume as plain text.

    .txt works with no packages. .pdf needs `pypdf`, imported only here and only
    when needed, so the rest of the project still runs if pip is blocked: export
    the resume as .txt and point resume_path at it.
    """
    p = Path(profile.resume_path)
    if not p.is_absolute():
        p = Path(project_root) / p
    if p.suffix.lower() == ".txt":
        return read_text_any(p)
    if p.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # optional dependency
        except ImportError as exc:
            raise RuntimeError(
                "Reading a PDF resume needs the 'pypdf' package. Either install it, or "
                "save your resume as a .txt file and set resume_path to that file."
            ) from exc
        reader = PdfReader(str(p))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    raise ValueError(f"Unsupported resume format {p.suffix!r}: use .txt or .pdf")