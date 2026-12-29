"""Training data for the fit scorer: download, load, label, and split it honestly.

Dataset: cnamuangtoun/resume-job-description-fit on Hugging Face (CSV files
train.csv and test.csv; columns resume_text, job_description_text, label;
labels "No Fit", "Potential Fit", "Good Fit").

Two decisions worth defending in an interview:

1. Binary target. Published 3-class models barely separate "Good" from
   "Potential" fit, and for a job radar the real question is "is this worth my
   time?". So Fit = Good or Potential, No Fit = No Fit (configurable).

2. Group split by resume. The official split puts the same resume in train and
   test, so a model can memorise a person instead of learning to match. We merge
   both files and split by resume (every pair of one resume lands on one side).
   `leak_report` measures how much the official split leaks, and train.py shows
   how much that leak inflates the scores.
"""
from __future__ import annotations

import csv
import hashlib
import random
import sys
from pathlib import Path
from typing import Iterable

from ...config import DATA_DIR
from ...sources.http import FetchError, fetch_bytes

DATASET_DIR = DATA_DIR / "datasets" / "resume_jd_fit"
BASE_URL = "https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/resolve/main/"
FILES = ("train.csv", "test.csv")

LABELS = ("no fit", "potential fit", "good fit")

# Resumes are long; Python's csv module refuses fields over 128 KB by default.
# 2**31 - 1 rather than sys.maxsize: on Windows a C long is 32-bit, so
# sys.maxsize would raise OverflowError there.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# ----------------------------------------------------------------- download
def download(dest: Path = DATASET_DIR, progress=print) -> list[Path]:
    """Fetch the two CSV files once; later runs reuse them (no network)."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES:
        path = dest / name
        if path.exists() and path.stat().st_size > 0:
            progress(f"   {name}: already downloaded")
        else:
            progress(f"   {name}: downloading...")
            try:
                body = fetch_bytes(BASE_URL + name, accept="text/csv,*/*",
                                   timeout=120, max_bytes=200_000_000)
            except FetchError as exc:
                # plan B needs no code: the browser can fetch the same file
                raise RuntimeError(
                    f"{exc}\nDownload it in your browser instead: {BASE_URL}{name}\n"
                    f"and save it as {path}") from exc
            path.write_bytes(body)
            progress(f"   {name}: {len(body) / 1e6:.1f} MB")
        paths.append(path)
    return paths


# --------------------------------------------------------------------- load
def label_to_y(label: str, potential_as: str = "fit") -> int | None:
    """'No Fit' -> 0, 'Good Fit' -> 1, 'Potential Fit' -> 1 / 0 / None (dropped)."""
    lab = " ".join(label.lower().split())
    if lab == "no fit":
        return 0
    if lab == "good fit":
        return 1
    if lab == "potential fit":
        return {"fit": 1, "nofit": 0, "drop": None}[potential_as]
    raise ValueError(f"unknown label {label!r}; expected one of {LABELS}")


def resume_key(text: str) -> str:
    """Same resume -> same key, even with different spacing or capitals."""
    norm = " ".join(text.lower().split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def read_pairs(path: Path, split: str, potential_as: str = "fit") -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            y = label_to_y(r["label"], potential_as)
            if y is None:
                continue
            rows.append({
                "resume": r["resume_text"] or "",
                "jd": r["job_description_text"] or "",
                "label": r["label"].strip(),
                "y": y,
                "group": resume_key(r["resume_text"] or ""),
                "split": split,            # official split, kept for the leak comparison
            })
    return rows


def load_dataset(dest: Path = DATASET_DIR, potential_as: str = "fit") -> list[dict]:
    rows = []
    for name in FILES:
        rows += read_pairs(dest / name, name.removesuffix(".csv"), potential_as)
    return rows


# -------------------------------------------------------------------- split
def group_split(rows: list[dict], test_size: float = 0.2, seed: int = 42
                ) -> tuple[list[dict], list[dict]]:
    """Split by resume group: no resume is on both sides.

    Groups are shuffled with a fixed seed (same split every run, so results are
    comparable across days), then taken until about `test_size` of the rows.
    Plain Python rather than sklearn's GroupShuffleSplit, which sizes the split
    by number of groups, not rows.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = test_size * len(rows)
    test, train, n_test = [], [], 0
    for k in keys:
        if n_test < target:
            test += groups[k]
            n_test += len(groups[k])
        else:
            train += groups[k]
    return train, test


def leak_report(rows: list[dict]) -> dict:
    """How much the official split leaks: share of test rows whose resume
    (or job description) also appears in train."""
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    train_resumes = {r["group"] for r in train}
    train_jds = {resume_key(r["jd"]) for r in train}
    n = max(len(test), 1)
    return {
        "official_train": len(train),
        "official_test": len(test),
        "test_rows_resume_in_train": sum(r["group"] in train_resumes for r in test) / n,
        "test_rows_jd_in_train": sum(resume_key(r["jd"]) in train_jds for r in test) / n,
        "unique_resumes": len({r["group"] for r in rows}),
    }


def label_counts(rows: Iterable[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r["label"]] = out.get(r["label"], 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------- synthetic data
# For tests and an offline smoke run only (`train --synthetic`). Never reported
# as a result: it is generated so that fit depends on skill overlap.
_ROLES = {
    "data scientist": ["python", "machine learning", "pandas", "sql", "statistics", "scikit-learn", "deep learning"],
    "web developer": ["javascript", "react", "html", "css", "node.js", "typescript", "rest api"],
    "accountant": ["accounting", "excel", "tally", "gst", "financial reporting", "auditing", "taxation"],
    "sales associate": ["sales", "customer service", "crm", "negotiation", "retail", "communication", "lead generation"],
    "devops engineer": ["docker", "kubernetes", "aws", "linux", "ci/cd", "terraform", "jenkins"],
}
_FILLER = ("team player with strong work ethic", "worked on many projects",
           "excellent written and verbal communication", "fast learner")


def synthetic_pairs(n_resumes: int = 120, jds_per_resume: int = 6, seed: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    roles = list(_ROLES)
    rows = []
    for i in range(n_resumes):
        role = rnd.choice(roles)
        skills = rnd.sample(_ROLES[role], 5)
        years = rnd.randint(0, 8)
        resume = (f"{role.title()} {i}. {rnd.choice(_FILLER)}. Skills: {', '.join(skills)}. "
                  f"Experience {2023 - years}-2023. Bachelor of Technology.")
        for _ in range(jds_per_resume):
            jd_role = role if rnd.random() < 0.5 else rnd.choice(roles)
            need = rnd.sample(_ROLES[jd_role], 4)
            req = rnd.randint(0, 5)
            jd = (f"We are hiring a {jd_role}. Requirements: {', '.join(need)}. "
                  f"Minimum {req}+ years of experience. {rnd.choice(_FILLER)}.")
            overlap = len(set(need) & set(skills)) / 4
            score = overlap - 0.1 * max(0, req - years) + rnd.gauss(0, 0.1)
            label = "Good Fit" if score > 0.6 else "Potential Fit" if score > 0.35 else "No Fit"
            rows.append({"resume": resume, "jd": jd, "label": label,
                         "y": label_to_y(label), "group": resume_key(resume),
                         "split": "train" if rnd.random() < 0.78 else "test"})
    return rows