"""Skill-gap radar: what do your best matches ask for that you don't list?

"docker appears in 34% of your top 50 matches; your resume does not mention it"
is a concrete thing to learn or to add (if you have it but forgot to write it).
Uses the same ~190-skill vocabulary as the fit model (fit/skills.py).
"""
from __future__ import annotations

from collections import Counter

from ..fit.score import job_text
from ..fit.skills import extract_skills


# soft skills every posting lists: true, but not something to "learn this week"
SOFT = {"communication", "leadership", "operations", "writing", "teamwork", "management",
        "customer service", "business development", "recruitment", "hr", "sales", "marketing",
        "problem solving", "research"}


def skill_gaps(resume: str, jobs: list[dict], top: int = 10) -> list[dict]:
    have = extract_skills(resume)
    counts, examples = Counter(), {}
    for job in jobs:
        for skill in extract_skills(job_text(job)) - have - SOFT:
            counts[skill] += 1
            examples.setdefault(skill, []).append(job.get("company") or "")
    n = max(len(jobs), 1)
    return [{"skill": s, "share": round(c / n, 3), "jobs": c,
             "companies": sorted(set(examples[s]))[:3]}
            for s, c in counts.most_common(top)]