"""Dedup v1: find the same job posted on several portals, with fuzzy matching.

The same internship often appears on Naukri, Indeed and the company's own
board, with slightly different titles ("ML Intern" vs "Machine Learning
Intern - 2026") and locations ("Bengaluru" vs "Bangalore, Karnataka, India").
Showing it three times wastes your attention and skews the ranker.

How it decides (each step is cheap and explainable, which matters because
Day 4's embedding version is compared against this one on hand-labelled pairs):

  0. CROSS-PORTAL ONLY: two jobs from the same source (e.g. both from
     OpenAI's own board) are separate openings unless their normalised title
     AND place are identical (a re-post). Fuzzy matching inside one board
     merged "Software Engineer, Cloud Infrastructure" with "..., IP
     Infrastructure" on the third real run; a company's own board does not
     list one job twice under two names.
  1. BLOCK by normalised company: only jobs at the same company are compared.
     This turns an all-pairs comparison (n^2 over thousands of jobs) into many
     small ones, and a job at a different company is never the same job.
  2. TITLE: two RapidFuzz scores on normalised titles, BOTH >= 88:
     - token_set_ratio ignores word order and shared extra words;
     - token_sort_ratio ignores word order but PENALISES extra words.
     token_set alone scores 100 whenever one title's words are a subset of the
     other's ("Software Engineer" vs "Software Engineer, Infrastructure"), which
     on the first real run (2,411 jobs) wrongly grouped 964 of them. Requiring
     token_sort too keeps "Intern, Machine Learning" = "Machine Learning Intern
     (2026)" (same words, year removed) but rejects added words like "Senior".
  3. SENIORITY: the seniority words (senior, lead, manager, intern, ...) must be
     the same: "Manager, Forward Deployed Engineer - Tokyo" scores 88 against
     "Forward Deployed Engineer - Tokyo" but is a different job.
  4. LOCATION: the place is the first named part after dropping remote/hybrid
     words, with aliases (Bangalore -> bengaluru). Same if one place appears in
     the other location or the two names score >= 90. Only a posting naming no
     place at all (or just "India") is a wildcard; the remote flag is ignored.
  5. Matches are joined with union-find, so A~B and B~C put A, B, C in one
     group even if A and C alone score just under the threshold.
  6. A job naming no place (blank, "Remote", "India") matches every city, so it
     could chain a Pune job and a Bengaluru job into one group. Such jobs are
     attached in a second pass, and only when every job they match is already
     in ONE group; if they match two different groups, they stay on their own.

The group id is the smallest job id in the group: deterministic, so groups do
not change name between runs.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from rapidfuzz import fuzz

TITLE_THRESHOLD = 88
TITLE_SORT_THRESHOLD = 88
LOCATION_THRESHOLD = 90

_COMPANY_SUFFIXES = re.compile(
    r"\b(private|pvt|limited|ltd|inc|llc|llp|corp|corporation|co|company|"
    r"technologies|technology|tech|solutions|services|india|global|group)\b\.?"
)
_CITY_ALIASES = {
    "bangalore": "bengaluru", "bombay": "mumbai", "calcutta": "kolkata",
    "madras": "chennai", "gurgaon": "gurugram", "new delhi": "delhi",
    "poona": "pune", "trivandrum": "thiruvananthapuram",
}
_TITLE_NOISE = re.compile(r"\b(20\d\d|hiring|urgent|immediate joiner|wfh|remote)\b")


def norm_company(name: str) -> str:
    n = (name or "").lower()
    n = _COMPANY_SUFFIXES.sub(" ", n)
    return re.sub(r"[^a-z0-9]+", " ", n).strip()


def norm_title(title: str) -> str:
    t = _TITLE_NOISE.sub(" ", (title or "").lower())
    return re.sub(r"[^a-z0-9+#]+", " ", t).strip()


def norm_location(loc: str) -> str:
    l = (loc or "").lower()
    for old, new in _CITY_ALIASES.items():
        l = re.sub(rf"\b{old}\b", new, l)
    return re.sub(r"[^a-z]+", " ", l).strip()


_NOWHERE = {"remote", "hybrid", "anywhere", "worldwide", "work from home", "wfh"}
# Listed as just "India": counts as no specific place for this user's search.
_ANYWHERE_FOR_USER = {"india"}


def _places(loc: str) -> list[str]:
    """'Remote, Bangalore, Karnataka' -> ['bengaluru', 'karnataka'];
    'US - Remote' -> ['us']. Remote/hybrid words are dropped, places kept."""
    out = []
    for part in (loc or "").split(","):
        words = [w for w in norm_location(part).split() if w not in _NOWHERE]
        if words:
            out.append(" ".join(words))
    return out


def is_wildcard(job: dict[str, Any]) -> bool:
    """True only when the posting names no place at all (or just "India").

    The remote flag is NOT used: OpenAI lists jobs such as "Applied AI
    Architect, Singapore" as remote-eligible, and treating every remote job
    as "anywhere" grouped Singapore, Seoul and Delhi postings together on the
    first real run. A named city or country always counts."""
    places = _places(job.get("location", ""))
    return not places or all(p in _ANYWHERE_FOR_USER for p in places)


def same_location(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same place? The place is the first named part ("Remote, Spain" -> spain).
    Whole names are compared, never single words: "San Francisco" is not
    "San Jose", and "New York" is not "Newark"."""
    if is_wildcard(a) or is_wildcard(b):
        return True
    pa, pb = _places(a.get("location", "")), _places(b.get("location", ""))
    if pa[0] in pb or pb[0] in pa:
        return True
    return fuzz.ratio(pa[0], pb[0]) >= LOCATION_THRESHOLD   # small spelling differences


_SENIORITY = re.compile(r"\b(senior|sr|junior|jr|lead|principal|staff|manager|head|director|"
                        r"vp|chief|associate|intern|internship|trainee|apprentice|"
                        r"new grad|graduate|fresher)\b")


def _seniority(title: str) -> frozenset[str]:
    return frozenset(_SENIORITY.findall(title))


def is_duplicate(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if norm_company(a.get("company", "")) != norm_company(b.get("company", "")):
        return False
    ta, tb = norm_title(a["title"]), norm_title(b["title"])
    if a.get("source") and a.get("source") == b.get("source"):
        # same portal/board: only an exact re-post counts
        return ta == tb and _places(a.get("location", ""))[:1] == _places(b.get("location", ""))[:1]
    if fuzz.token_set_ratio(ta, tb) < TITLE_THRESHOLD:
        return False
    if fuzz.token_sort_ratio(ta, tb) < TITLE_SORT_THRESHOLD:
        return False
    if _seniority(ta) != _seniority(tb):
        return False   # "Manager, X" or "Senior X" is a different job from "X"
    return same_location(a, b)


def group_duplicates(jobs: list[dict[str, Any]]) -> dict[str, str]:
    """jobs: dicts with id, title, company, location, is_remote, source.
    Returns job_id -> group_id for every job (singletons map to themselves)."""
    parent = {j["id"]: j["id"] for j in jobs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path halving keeps trees flat
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)   # smaller id becomes the root

    blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for j in jobs:
        key = norm_company(j.get("company", ""))
        if key:                      # no company name -> cannot safely match
            blocks[key].append(j)
    for block in blocks.values():
        fixed = [j for j in block if not is_wildcard(j)]
        loose = [j for j in block if is_wildcard(j)]
        # pass 1: jobs with a real city
        for i in range(len(fixed)):
            for k in range(i + 1, len(fixed)):
                if is_duplicate(fixed[i], fixed[k]):
                    union(fixed[i]["id"], fixed[k]["id"])
        # pass 2: remote/blank jobs join a group only if the choice is unambiguous
        for w in loose:
            roots = {find(j["id"]) for j in fixed if is_duplicate(w, j)}
            if len(roots) == 1:
                union(w["id"], roots.pop())
        # remote/blank copies of the same job still merge with each other
        for i in range(len(loose)):
            for k in range(i + 1, len(loose)):
                a, b = loose[i], loose[k]
                if is_duplicate(a, b) and _attached(a, fixed, find) == _attached(b, fixed, find):
                    union(a["id"], b["id"])
    return {jid: find(jid) for jid in parent}


def _attached(job, fixed, find) -> str:
    """Root of the city group a remote/blank job joined, or "" if none."""
    root = find(job["id"])
    return root if any(find(j["id"]) == root for j in fixed) else ""