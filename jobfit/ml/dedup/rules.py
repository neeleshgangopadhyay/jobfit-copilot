"""Dedup v1: find the same job posted on several portals, with fuzzy matching.

The same internship often appears on Naukri, Indeed and the company's own
board, with slightly different titles ("ML Intern" vs "Machine Learning
Intern - 2026") and locations ("Bengaluru" vs "Bangalore, Karnataka, India").
Showing it three times wastes your attention and skews the ranker.

How it decides (each step is cheap and explainable, which matters because
Day 4's embedding version is compared against this one on hand-labelled pairs):

  1. BLOCK by normalised company: only jobs at the same company are compared.
     This turns an all-pairs comparison (n^2 over thousands of jobs) into many
     small ones, and a job at a different company is never the same job.
  2. TITLE: RapidFuzz token_set_ratio >= 88 on normalised titles. token_set
     ignores word order and extra words, so "Intern, Machine Learning" matches
     "Machine Learning Intern (2026)".
  3. LOCATION: compatible if either side is empty or remote, or they share a
     city after alias mapping (Bangalore -> bengaluru), or score >= 80.
  4. Matches are joined with union-find, so A~B and B~C put A, B, C in one
     group even if A and C alone score just under the threshold.
  5. A job with no city (remote or blank location) matches every city, so it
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
LOCATION_THRESHOLD = 80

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


def is_wildcard(job: dict[str, Any]) -> bool:
    """No usable city: remote, or blank location."""
    loc = norm_location(job.get("location", ""))
    return bool(job.get("is_remote")) or not loc or loc in ("remote", "india", "anywhere")


def same_location(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if is_wildcard(a) or is_wildcard(b):
        return True
    la, lb = norm_location(a.get("location", "")), norm_location(b.get("location", ""))
    first_a, first_b = la.split()[0], lb.split()[0]  # the city usually comes first
    if first_a == first_b or first_a in lb or first_b in la:
        return True
    return fuzz.token_set_ratio(la, lb) >= LOCATION_THRESHOLD


def is_duplicate(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if norm_company(a.get("company", "")) != norm_company(b.get("company", "")):
        return False
    if fuzz.token_set_ratio(norm_title(a["title"]), norm_title(b["title"])) < TITLE_THRESHOLD:
        return False
    return same_location(a, b)


def group_duplicates(jobs: list[dict[str, Any]]) -> dict[str, str]:
    """jobs: dicts with id, title, company, location, is_remote.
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