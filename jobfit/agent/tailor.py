"""Tailored resume lines for one job, every claim checked against your resume.

    python -m jobfit.agent.tailor "wayfair machine learning"        # pick the job by words
    python -m jobfit.agent.tailor --job-id 3f2a9c1b7d4e5f60 --llm   # also ask the LLM to rephrase

Two steps, the first needs no AI at all:

  1. PICK (always): your own resume lines ranked by how well they fit this
     job (TF-IDF cosine with the job text, plus the job's skills each line
     shows). They are your words, unchanged, so they are true by definition.
     With them: the job's skills you have, and the ones you do NOT have
     ("do not claim these").
  2. REPHRASE (optional, --llm): a language model (Groq, key GROQ_API_KEY in
     .env, model GROQ_MODEL, default openai/gpt-oss-20b) rewrites the picked
     lines in the job's vocabulary. Every line it returns goes through the
     grounding check (ground_check.py); lines that add a number, a skill or a
     claim your resume does not have are dropped and listed with the reason.

Privacy and safety:
  - only the picked resume lines, the job title and the job's skill list are
    sent to the model, never your whole resume or contact details;
  - job text is scraped from the web, so it is treated as data: it is not
    put into the model's instructions, and the model's answer is only ever
    shown to you, checked, never sent anywhere;
  - nothing is submitted to any employer: you copy what you want yourself.
The result is saved to data/tailored/<company>-<title>.md (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from .. import config
from ..core.db import Database
from ..core.profile import load_profile, read_resume_text
from ..ml.fit.skills import extract_skills
from ..sources.http import FetchError
from .ground_check import Grounder, is_list_line, units, words

OUT_DIR = config.DATA_DIR / "tailored"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"       # a Groq production model (checked Jan 2027); GROQ_MODEL overrides


# ------------------------------------------------------------------- pick
def _cos(a: Counter, b: Counter, idf: dict[str, float]) -> float:
    va = {w: (1 + math.log(c)) * idf.get(w, 1.0) for w, c in a.items()}
    vb = {w: (1 + math.log(c)) * idf.get(w, 1.0) for w, c in b.items()}
    dot = sum(x * vb.get(w, 0.0) for w, x in va.items())
    na = math.sqrt(sum(x * x for x in va.values())) or 1.0
    nb = math.sqrt(sum(x * x for x in vb.values())) or 1.0
    return dot / (na * nb)


# not claims worth putting under a job: an objective, or a bare degree line
_NOT_A_CLAIM = re.compile(r"^(seeking|looking for|aspiring|objective|career objective|to obtain)\b", re.I)
_ACTION = re.compile(r"^(built|designed|developed|fine-?tuned|trained|implemented|created|led|deployed|improved|"
                     r"reduced|increased|automated|analy[sz]ed|collected|evaluated|optimi[sz]ed|wrote|published|"
                     r"engineered|scraped|benchmarked|mentored|won|achieved)\b", re.I)


MIN_WORDS = 8          # "Indian Institute of Information Technology, Bhopal" is a name, not a claim


def claims(resume: str) -> list[str]:
    """Resume pieces that say what you did: not lists, headings, objectives,
    or short name and degree lines (fewer than 40 characters or MIN_WORDS words)."""
    return [u for u in units(resume)
            if not is_list_line(u) and not _NOT_A_CLAIM.match(u) and len(u) >= 40
            and len(u.split()) >= MIN_WORDS]


def pick(resume: str, job_text: str, k: int = 6) -> list[dict]:
    """Your resume lines that fit this job best, unchanged. Lines that say what
    you did (start with an action verb such as "Built" or "Fine-tuned", or
    hold a number) come first, best-fitting first; summary lines ("student at
    ... with experience in ...") only fill the remaining places."""
    lines = claims(resume)
    if not lines:
        return []
    docs = [Counter(words(u)) for u in lines]
    df = Counter(w for d in docs for w in d)
    idf = {w: math.log((1 + len(docs)) / (1 + c)) + 1 for w, c in df.items()}
    job = Counter(words(job_text))
    job_skills = extract_skills(job_text)
    scored = []
    for line, d in zip(lines, docs):
        shared = sorted(extract_skills(line) & job_skills)
        done = bool(_ACTION.match(line)) or bool(re.search(r"\d", line))
        scored.append({"line": line, "score": round(_cos(d, job, idf) + 0.06 * len(shared), 3),
                       "skills": shared, "achievement": done})
    scored.sort(key=lambda s: (not s["achievement"], -s["score"]))
    return [s for s in scored[:k] if s["score"] > 0]


# ---------------------------------------------------------------- rephrase
SYSTEM = ("You edit resume bullet points for one target role. For each bullet you are given, write a new "
          "version that starts with an action verb, puts first what matters most for the target role, and "
          "uses the role's own words where the bullet's facts support them. Change the wording: do not "
          "return a bullet unchanged. Use ONLY facts stated in that bullet: never add a tool, skill, number, "
          "employer, title, duration or result it does not state, and keep every number exactly as written. "
          "Keep the tools and technologies the bullet names. If the bullet describes ongoing work (it starts "
          "with a verb ending in -ing, such as 'Building'), keep it ongoing. "
          "Return one bullet per line, each starting with '- ', and nothing else.")


def build_prompt(picked: list[dict], title: str, job_skills: list[str]) -> list[dict]:
    """The job's scraped text never enters the instructions: only its title and
    skill names go in, as data, next to your own lines."""
    user = {"target_role": title[:120], "skills_the_role_asks_for": job_skills[:20],
            "bullets": [p["line"] for p in picked]}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


MAX_TOKENS = 4000


def request_body(messages: list[dict], model: str) -> dict:
    """gpt-oss models think before they answer, and the thinking is paid out
    of the same token budget as the answer: with 900 tokens and six long
    bullets the budget ran out before any bullet was written (2 Jan 2027,
    "0 kept, 0 dropped"). So: a larger budget, low reasoning effort, and the
    reasoning left out of the reply (Groq: reasoning_effort, include_reasoning)."""
    body = {"model": model, "messages": messages, "temperature": 0.2, "max_completion_tokens": MAX_TOKENS}
    if model.startswith("openai/gpt-oss"):
        body.update(reasoning_effort="low", include_reasoning=False)
    return body


def groq(messages: list[dict], api_key: str, model: str, timeout: float = 90.0) -> str:
    """One chat completion from Groq's OpenAI-compatible API. The key is only
    ever sent in the Authorization header and never appears in errors."""
    body = json.dumps(request_body(messages, model)).encode()
    req = urllib.request.Request(GROQ_URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
        "User-Agent": "JobFitCopilot/0.8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise FetchError(f"Groq answered HTTP {exc.code} (check GROQ_MODEL and your key in .env)", exc.code) from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise FetchError(f"Groq could not be reached: {getattr(exc, 'reason', exc)}") from None
    choice = data["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    if not content.strip():
        raise FetchError(f"Groq returned no text (finish_reason={choice.get('finish_reason')}); "
                         f"if it says 'length', raise MAX_TOKENS in tailor.py")
    return content


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


_MARK = re.compile(r"^\s*(?:[-*•●▪–—]|\(?\d+[.)])\s+(.*\S)")


def bullets(text: str) -> list[str]:
    """The model's lines: "- x", "* x", "• x", "– x", "1. x", "(2) x", with
    **bold** removed. If it used no marks at all, every line of 20+ characters
    that is not an introduction ("Here are the bullets:") counts."""
    marked, plain = [], []
    for line in text.splitlines():
        m = _MARK.match(line)
        if m:
            marked.append(m.group(1))
        elif len(line.strip()) >= 20 and not line.rstrip().endswith(":"):
            plain.append(line.strip())
    # non-breaking and Unicode hyphens (U+2010, U+2011) look like "-" but break
    # copy-paste into resume editors and job-portal forms, so they become "-"
    return [re.sub(r"\*\*|__", "", x).replace("\u2011", "-").replace("\u2010", "-").strip()
            for x in (marked or plain)]


def tailor(resume: str, job: dict, k: int = 6, llm: Optional[Callable[[list[dict]], str]] = None) -> dict:
    """Pick (always), then rephrase and check (when llm is given)."""
    job_text = f"{job.get('title', '')}\n{job.get('description') or ''}"
    job_skills = sorted(extract_skills(job_text))
    have = extract_skills(resume)
    picked = pick(resume, job_text, k)
    out = {"job": {k2: job.get(k2) for k2 in ("id", "title", "company", "location", "url")},
           "picked": picked, "skills_you_have": [s for s in job_skills if s in have],
           "skills_missing": [s for s in job_skills if s not in have], "kept": [], "dropped": [], "llm": None,
           "raw": ""}
    if llm is not None and picked:
        g = Grounder(resume)
        answer = llm(build_prompt(picked, job.get("title") or "", job_skills))
        out["raw"] = answer
        originals = {_norm(p["line"]) for p in picked}
        for claim in bullets(answer):
            res = g.check(claim)
            res["unchanged"] = _norm(claim) in originals       # the model copied the line back
            (out["kept"] if res["ok"] else out["dropped"]).append(res)
        out["llm"] = "used"
    return out


def markdown(res: dict) -> str:
    j = res["job"]
    lines = [f"# {j['title']} · {j['company']}", "", f"{j.get('location') or ''}  ", f"Posting: {j.get('url') or ''}", "",
             "## Your resume lines that fit this job (unchanged, so true)", ""]
    lines += [f"- {p['line']}" + (f"  _(shows: {', '.join(p['skills'])})_" if p["skills"] else "") for p in res["picked"]]
    lines += ["", "## Skills the job asks for", "",
              "You have: " + (", ".join(res["skills_you_have"]) or "none found"), "",
              "**Not on your resume, do not claim these:** " + (", ".join(res["skills_missing"]) or "none"), ""]
    if res["llm"]:
        lines += ["## Rephrased for this job (each line checked against your resume)", ""]
        empty = "- (the model returned no lines)" if not res["dropped"] else "- (no rephrased line passed the check)"
        lines += [f"- {c['claim']}" + ("  _(unchanged)_" if c.get("unchanged") else "")
                  for c in res["kept"]] or [empty]
        if res["dropped"]:
            lines += ["", "### Dropped by the grounding check", ""]
            lines += [f"- ~~{c['claim']}~~ — " + "; ".join(c["reasons"]) for c in res["dropped"]]
    lines += ["", "_Nothing here was sent to any employer. Copy what you want into your own resume._"]
    return "\n".join(lines) + "\n"


def find_jobs(db: Database, words_: str, limit: int = 10) -> list[dict]:
    ws = words_.lower().split()
    return [j for j in db.list_jobs(limit=1_000_000)
            if all(w in f"{j['title']} {j['company']} {j.get('location') or ''}".lower() for w in ws)][:limit]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "job"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Resume lines tailored to one job, checked against your resume.")
    ap.add_argument("words", nargs="?", default="", help="words from the job's title, company or city")
    ap.add_argument("--job-id", help="the job's id (from the dashboard's Details or a previous run)")
    ap.add_argument("--k", type=int, default=6, help="how many resume lines to pick")
    ap.add_argument("--llm", action="store_true", help="also rephrase with Groq (needs GROQ_API_KEY in .env)")
    ap.add_argument("--show-lines", action="store_true",
                    help="print how your resume was split into claims (to check the PDF was read right)")
    args = ap.parse_args(argv)

    profile = load_profile(config.CONFIG_DIR / "profile.json")
    resume = read_resume_text(profile, config.PROJECT_ROOT)
    if args.show_lines:
        kept = set(claims(resume))
        for u in units(resume):
            print(("CLAIM  " if u in kept else "skip   ") + u)
        return
    db = Database(config.DB_PATH)
    try:
        if args.job_id:
            jobs = [j for j in db.list_jobs(limit=1_000_000) if j["id"] == args.job_id]
        elif args.words.strip():
            jobs = find_jobs(db, args.words)
        else:
            raise SystemExit('Say which job: python -m jobfit.agent.tailor "wayfair machine learning"')
    finally:
        db.close()
    if not jobs:
        raise SystemExit("No stored job matches. Try fewer words, or copy the id from the dashboard.")
    if len(jobs) > 1:
        print("Several jobs match; using the first. Others (re-run with --job-id):")
        for j in jobs[1:]:
            print(f"  {j['id']}  {j['title'][:60]} | {j['company'][:30]}")
    job = jobs[0]
    llm = None
    if args.llm:
        config.load_env()
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise SystemExit("GROQ_API_KEY is not in .env. Create a free key at console.groq.com yourself, "
                             "add GROQ_API_KEY=... to .env with Notepad, never paste it in a chat.")
        model = os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
        llm = lambda messages: groq(messages, key, model)       # noqa: E731
    res = tailor(resume, job, args.k, llm)
    text = markdown(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{_slug(job['company'])}-{_slug(job['title'])}.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    if res["llm"] and not res["kept"] and not res["dropped"]:
        print("The model's answer had no lines to check. What it returned:\n" + (res["raw"][:800] or "(nothing)"))
    if res["llm"]:
        same = sum(bool(c.get("unchanged")) for c in res["kept"])
        print(f"Grounding check: {len(res['kept'])} lines kept ({same} returned unchanged by the model), "
              f"{len(res['dropped'])} dropped.")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()