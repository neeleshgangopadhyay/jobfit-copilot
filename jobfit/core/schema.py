"""The one shape every job takes, whichever portal it came from.

Why one schema: every later stage (dedup, scam detector, fit model, ranker,
dashboard) reads jobs from the database. If each source kept its own fields,
every one of those stages would need a branch per portal. Normalising once,
at the edge, keeps the ML code portal-agnostic.

Standard library only (dataclasses), so it runs on a machine where pip is blocked.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# Allowed values, kept small on purpose. "unknown" is a real value, not a
# missing one: guessing "full_time" when a portal says nothing would feed a
# wrong label into the ranker.
JOB_TYPES = ("internship", "full_time", "part_time", "contract", "unknown")
SALARY_PERIODS = ("year", "month", "hour", "unknown")


def utc_now_iso() -> str:
    """One clock format everywhere: UTC, ISO 8601, seconds precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def make_job_id(source: str, source_id: str) -> str:
    """Stable id for (portal, the portal's own id).

    Stable means the same posting fetched again tomorrow gets the same id, so the
    database updates it instead of inserting a duplicate. The *cross-portal*
    duplicate (one job on Naukri and on Indeed) is a different problem, solved by
    the dedup model later; this id only removes re-fetches of the same posting.
    """
    raw = f"{source.strip().lower()}::{str(source_id).strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class Job:
    source: str                     # "adzuna", "greenhouse:stripe", ...
    source_id: str                  # the portal's own id for the posting
    title: str
    company: str
    url: str                        # the official page the user applies on
    description: str = ""           # plain text (HTML already stripped)
    location: str = ""
    is_remote: bool = False
    job_type: str = "unknown"
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: str = ""
    salary_period: str = "unknown"
    # True when the *portal* guessed the salary (Adzuna does this). Kept so the
    # dashboard never shows an estimate as if the employer had published it.
    salary_is_estimate: bool = False
    posted_at: Optional[str] = None  # ISO date or datetime, as the portal gave it
    fetched_at: str = field(default_factory=utc_now_iso)
    raw: dict[str, Any] = field(default_factory=dict)  # original payload, for debugging
    id: str = ""

    def __post_init__(self) -> None:
        # Validate at construction so a bad adapter fails loudly at the edge,
        # not three stages later inside the ranker.
        for name in ("source", "source_id", "title", "url"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"Job.{name} must not be empty")
        if self.job_type not in JOB_TYPES:
            raise ValueError(f"job_type {self.job_type!r} not in {JOB_TYPES}")
        if self.salary_period not in SALARY_PERIODS:
            raise ValueError(f"salary_period {self.salary_period!r} not in {SALARY_PERIODS}")
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            # Some portals swap the two; fixing it here beats a negative range later.
            self.salary_min, self.salary_max = self.salary_max, self.salary_min
        if not self.id:
            self.id = make_job_id(self.source, self.source_id)

    def to_row(self) -> dict[str, Any]:
        """Flat dict for SQLite: booleans as 0/1, raw payload as JSON text."""
        row = asdict(self)
        row["is_remote"] = int(self.is_remote)
        row["salary_is_estimate"] = int(self.salary_is_estimate)
        row["raw"] = json.dumps(self.raw, ensure_ascii=False, default=str)
        return row