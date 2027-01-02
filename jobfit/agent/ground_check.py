"""The grounding check: every tailored claim must be backed by your resume.

A language model asked to "tailor my resume" will happily add a tool you
never used, round 0.679 up to "70%", or invent a second internship. On a
resume that is not a style problem, it is a false statement you would have to
defend in an interview. So nothing the model writes is shown as usable until
it passes three checks against the resume text (the same idea as the
LLM-Modulo checker in the Timetable Scheduler: the model proposes, a plain
program verifies):

  1. numbers   every number in the claim (0.679, 4,477, 30%, 2027) appears in
               the resume; "30%" also matches "30 %" and "30 percent"
  2. skills    every skill the claim names (from the ~190-skill vocabulary,
               e.g. docker, pytorch, rag) is a skill the resume names
  3. support   the claim is close to at least one resume line: TF-IDF
               cosine >= MIN_SUPPORT over the resume's own lines, so a
               claim about a project that is not on the resume fails

A claim that fails is dropped, with the reasons, so you can see what the
model tried to add. The check is deliberately strict: losing a good
rephrasing costs little, keeping an invented claim costs a lot.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from ..ml.fit.skills import extract_skills

MIN_SUPPORT = 0.35
_STOP = set("""a an and are as at be by for from has have in into is it its of on or our that the their this
to was were will with we you your i me my using used use via across over per than then also""".split())
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(%|percent)?", re.I)


_BULLET = re.compile(r"^\s*[-*•●▪◦·➢►✓]+\s*")
WRAP = 60               # a PDF line at least this long that does not end a sentence was wrapped
# a short Title Case heading such as "Professional Summary" or "Work Experience"
_TITLE_HEADING = re.compile(r"^[A-Z][a-z]+(?:\s+(?:&|[A-Z][a-z]+)){1,3}$")


def lines(resume: str) -> list[str]:
    """Physical lines joined back into the bullets and sentences they were.
    Text taken out of a PDF keeps its line breaks, so one bullet comes out as
    "... hands-on experience in Machine Learning, Deep" + "Learning and NLP."
    (seen on the real resume, 2 Jan 2027). A line is joined to the one before
    it when that one was long (>= WRAP characters) and did not end a
    sentence, unless the new line starts a bullet or is a heading (ALL CAPS,
    or two to four Title Case words such as "Professional Summary")."""
    out: list[str] = []
    prev_len, prev_end = 0, True
    for raw in resume.splitlines():
        line = raw.strip()
        if not line:
            prev_len, prev_end = 0, True
            continue
        bullet = bool(_BULLET.match(line))
        text = _BULLET.sub("", line).strip()
        heading = (text.isupper() and len(text) < 40) or bool(_TITLE_HEADING.match(text))
        if out and not bullet and not heading and not prev_end and prev_len >= WRAP:
            out[-1] = f"{out[-1]} {text}"
        else:
            out.append(text)
        prev_len, prev_end = len(line), line.rstrip().endswith((".", ";", ":", "!", "?"))
    return out


def units(resume: str) -> list[str]:
    """The resume as claim-sized pieces: whole bullets and sentences, 20-600 characters."""
    out = []
    for line in lines(resume):
        for part in re.split(r"(?<=[.;])\s+(?=[A-Z])", line):
            part = part.strip()
            if 20 <= len(part) <= 600:
                out.append(part)
    return out


def stem(w: str) -> str:
    """A light stemmer, so "ranked", "ranking" and "ranks" meet as "rank"."""
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
            return w[: -len(suffix)]
    return w


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9+#]+(?:\.[0-9]+)?", text.lower())
            if w not in _STOP and len(w) > 1]


# "Data Analysis & Visualization: ..." -- every word of the label capitalised, so a
# sentence like "Built a resume-job fit model: fine-tuned ..." is not taken for one
_CAT_WORD = r"(?:[A-Z][\w/+\-().]*|&|and|of)"
_CATEGORY = re.compile(rf"^{_CAT_WORD}(?:\s+{_CAT_WORD}){{0,6}}:\s")


def is_list_line(line: str) -> bool:
    """Not a claim to rank: a skills list ("Skills: Python, PyTorch"), a
    category line ("Data Analysis & Visualization: Pandas, NumPy"), a contact
    line, or a comma list."""
    return bool(re.match(r"^\s*(skills?|technical skills|tools|languages|contact|email|phone)\b", line, re.I)) \
        or bool(_CATEGORY.match(line)) \
        or line.count(",") >= max(4, len(line.split()) // 2) or line.count("|") >= 2


def numbers(text: str) -> set[str]:
    """'0.679', '4,477' -> '4477', '30%' -> '30%'. Single digits are kept too."""
    out = set()
    for value, pct in _NUM.findall(text):
        v = value.replace(",", "").rstrip(".")
        out.add(v + ("%" if pct else ""))
    return out


def ongoing_made_done(source: str, claim: str) -> bool:
    """Work the resume describes as ongoing ("Building a four-emotion EEG
    system ...", the thesis) must not turn into finished work ("Developed a
    four-emotion EEG system ..."): the model did exactly that on 2 Jan 2027,
    and the number, skill and support checks cannot see it."""
    s, c = source.split()[:1], claim.split()[:1]
    return bool(s and c) and s[0].lower().endswith("ing") and c[0].lower().endswith("ed")


class Grounder:
    """Built once per resume; check() any number of claims against it."""

    def __init__(self, resume: str) -> None:
        self.resume = resume
        self.units = units(resume)
        self.skills = extract_skills(resume)
        nums = numbers(resume)
        self.numbers = nums | {n.rstrip("%") for n in nums}      # "30%" on the resume allows "30"
        docs = [Counter(words(u)) for u in self.units]
        df = Counter(w for d in docs for w in d)
        n = max(1, len(docs))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {w: (1 + math.log(c)) * self.idf.get(w, math.log(1 + len(self.units)) + 1) for w, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def support(self, claim: str) -> tuple[float, str]:
        """Best cosine between the claim and one resume line, and that line."""
        q = self._vec(Counter(words(claim)))
        best, line = 0.0, ""
        for u, v in zip(self.units, self.vecs):
            s = sum(x * v.get(w, 0.0) for w, x in q.items())
            if s > best:
                best, line = s, u
        return best, line

    def check(self, claim: str) -> dict:
        bad_numbers = sorted(n for n in numbers(claim) if n not in self.numbers and n.rstrip("%") not in self.numbers)
        bad_skills = sorted(extract_skills(claim) - self.skills)
        score, line = self.support(claim)
        reasons = []
        if bad_numbers:
            reasons.append("numbers not on your resume: " + ", ".join(bad_numbers))
        if bad_skills:
            reasons.append("skills not on your resume: " + ", ".join(bad_skills))
        if score < MIN_SUPPORT:
            reasons.append(f"no resume line says this (closest match {score:.2f} < {MIN_SUPPORT})")
        elif ongoing_made_done(line, claim):
            reasons.append(f'your resume says this is ongoing ("{line.split()[0]}"), the claim says it is done '
                           f'("{claim.split()[0]}")')
        return {"claim": claim, "ok": not reasons, "support": round(score, 3), "source": line,
                "reasons": reasons}