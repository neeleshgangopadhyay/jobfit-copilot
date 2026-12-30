"""The notice classes, the rules baseline, and a keyboard labelling tool.

    python -m jobfit.ml.notices.labels            # label notices not yet labelled
    python -m jobfit.ml.notices.labels --suggest  # show the rules' guess too (faster, but biased)
    python -m jobfit.ml.notices.labels --export data/labels/to_label.csv   # all notices as a CSV

Labels are saved to data/labels/notice_labels.csv after EVERY answer, so you
can stop with q (or Ctrl+C) and continue later. Each row keeps the title and
context, not only the notice id: the watcher deletes notices that leave their
page, and the training data must survive that.

Why labelling is blind by default: if you see the rules' guess, you tend to
press Enter on it, and the rules then look better than they are when we
measure them against your labels (anchoring bias). --suggest trades that for
speed.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import webbrowser
from pathlib import Path

from ... import config
from ...core.db import Database

LABEL_FILE = config.DATA_DIR / "labels" / "notice_labels.csv"

# (name, what it means). Order = the number key you press.
CLASSES: list[tuple[str, str]] = [
    ("internship", "student internship, apprenticeship, summer training"),
    ("research_post", "JRF / SRF / research associate / project staff (fixed-term research post)"),
    ("entry_job", "a job a fresh graduate or post-graduate can apply to (scientist B, engineer, YP)"),
    ("senior_or_retired", "posts for retired officers, consultants, deputation, faculty, senior experience"),
    ("result_update", "results, shortlists, selected lists, corrigenda, date changes, interview schedules"),
    ("other", "anything else: tenders, menus, general information"),
]
NAMES = [c for c, _ in CLASSES]
FOR_STUDENTS = ("internship", "research_post", "entry_job")      # what classify.py lists

# ----------------------------------------------------------------- rules
# Rung 0. Written BEFORE labelling and never tuned on the labels, so they are
# an honest baseline. First matching rule wins, so the order matters: "list
# of selected candidates for paid internship" is a result, not an internship.
_RULES: list[tuple[str, str]] = [
    ("result_update",
     r"\b(results?|short-?list(ed|ing)?|selected|wait-?list(ed)?|admit cards?|merit list|"
     r"corrigend(um|a)|addend(um|a)|extension|extended|postpone(d|ment)?|cancell?(ed|ation)|"
     r"answer keys?|schedule of (interview|test|exam)|date of (interview|test)|list of (eligible|candidates))\b"),
    ("senior_or_retired",
     r"\b(retired|retd\.?|ex-?servicem[ae]n|consultants?|deputation|re-?employment|"
     r"faculty|professors?|director|dean|registrar|principal|superintendent|chief|head of)\b"),
    ("internship",
     r"\b(intern|interns|internships?|apprentices?|apprenticeship|summer (training|research|fellowship)|"
     r"vocational training|student (trainee|research))\b"),
    ("research_post",
     r"\b(jrf|srf|junior research fellows?(hip)?|senior research fellows?(hip)?|research associates?|"
     r"research fellows?|post-?doc(toral)?|project (associate|assistant|scientist|engineer|staff|"
     r"fellow|technician|manager|officer)s?|ra-?i{1,3})\b"),
    ("entry_job",
     r"\b(scientists?|engineers?|young professionals?|graduate (engineer )?trainees?|trainees?|"
     r"recruitment|technicians?|officers?|assistants?|walk-?in)\b"),
]
_COMPILED = [(name, re.compile(rx, re.I)) for name, rx in _RULES]


def rule_label(text: str) -> str:
    for name, rx in _COMPILED:
        if rx.search(text or ""):
            return name
    return "other"


# ------------------------------------------------------------ label store
FIELDS = ["notice_id", "page_name", "title", "context", "pdf_start", "label", "labelled_at"]


def load_labels(path: Path = LABEL_FILE) -> list[dict]:
    if not path.exists():
        return []
    # utf-8-sig: also reads a file saved by Excel (which adds a BOM)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("label") or "").strip() in NAMES]
    for r in rows:
        r["label"] = r["label"].strip()
    # a notice labelled twice (after "b"ack or a relabel): the last answer wins
    latest = {r["notice_id"]: r for r in rows}
    return list(latest.values())


def save_labels(rows: list[dict], path: Path = LABEL_FILE) -> None:
    """Write the whole file through a temporary file, so a crash mid-write
    never leaves half a CSV behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(path)


# --------------------------------------------------------- labelling tool
MENU = ("  ".join(f"{i} {n}" for i, n in enumerate(NAMES, 1))
        + "\n  o open the link in your browser  s skip  b back  q quit")


def _latin(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) > 0.5


def pdf_start(n: dict, chars: int = 400) -> str:
    """The first words of the downloaded PDF, if the watcher fetched it. Many
    pages link "vacancy29.pdf" or "advt_no_06-2026_eng_0.pdf": the title says
    nothing, the PDF's first lines say everything.

    Bilingual notices often start in Hindi, and the PDF reader breaks
    Devanagari ligatures into unreadable text, so only Latin-script words are
    kept: the English half of the notice comes through."""
    words = (n.get("pdf_text") or n.get("pdf_start") or "").split()
    return " ".join(w for w in words if _latin(w))[:chars]


def label_session(notices: list[dict], labels: list[dict], suggest: bool = False,
                  ask=input, show=print, path: Path = LABEL_FILE,
                  open_url=webbrowser.open) -> list[dict]:
    """Ask for a label for every notice not labelled yet; save after each answer."""
    done = {r["notice_id"] for r in labels}
    todo = [n for n in notices if n["id"] not in done]
    show(f"{len(labels)} labelled already, {len(todo)} to go. Classes:")
    for i, (name, desc) in enumerate(CLASSES, 1):
        show(f"  {i} {name:<18} {desc}")
    i = 0
    history: list[int] = []                    # positions answered, for "b"
    while i < len(todo):
        n = todo[i]
        show(f"\n[{i + 1}/{len(todo)}]  {n['page_name']}")
        show(f"  title  : {n['title'][:160]}")
        ctx = " ".join((n.get("context") or "").split())[:220]
        if ctx:
            show(f"  context: {ctx}")
        pdf = pdf_start(n, 300)
        if pdf:
            show(f"  pdf    : {pdf}")
        if n.get("url"):
            show(f"  link   : {n['url'][:150]}")
        guess = rule_label(f"{n['title']} {n.get('context', '')} {pdf}") if suggest else None
        if guess:
            show(f"  rules say: {guess}  (Enter to accept)")
        show(MENU)
        answer = ask("> ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            i += 1
            continue
        if answer == "o":
            if n.get("url"):
                open_url(n["url"])             # look at it, then answer for the same notice
            continue
        if answer == "b":
            if history:
                i = history.pop()
                labels = [r for r in labels if r["notice_id"] != todo[i]["id"]]
                save_labels(labels, path)
            continue
        if answer == "" and guess:
            label = guess
        elif answer.isdigit() and 1 <= int(answer) <= len(NAMES):
            label = NAMES[int(answer) - 1]
        else:
            show("  type a number 1-6, o, s, b or q")
            continue
        labels.append({"notice_id": n["id"], "page_name": n["page_name"], "title": n["title"],
                       "context": n.get("context", ""), "pdf_start": pdf_start(n), "label": label,
                       "labelled_at": time.strftime("%Y-%m-%d %H:%M")})
        save_labels(labels, path)
        history.append(i)
        i += 1
    counts = {c: sum(r["label"] == c for r in labels) for c in NAMES}
    show(f"\nSaved {len(labels)} labels to {path}")
    show("  " + ", ".join(f"{c} {k}" for c, k in counts.items()))
    return labels


EXPORT_FIELDS = FIELDS + ["url"]


def export_for_labelling(notices: list[dict], labels: list[dict], path: Path) -> int:
    """Write every notice to a CSV with an empty (or your existing) label, for
    labelling outside the keyboard tool. The file has the same columns as the
    labels file plus the link, so once its label column is filled it can be
    saved as data/labels/notice_labels.csv as it is."""
    mine = {r["notice_id"]: r for r in labels}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:      # -sig: Excel reads UTF-8
        w = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        for n in notices:
            old = mine.get(n["id"], {})
            w.writerow({"notice_id": n["id"], "page_name": n["page_name"], "title": n["title"],
                        "context": " ".join((n.get("context") or "").split())[:300],
                        "pdf_start": pdf_start(n), "label": old.get("label", ""),
                        "labelled_at": old.get("labelled_at", ""), "url": n.get("url", "")})
    return len(notices)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Label recruitment notices with the keyboard.")
    ap.add_argument("--suggest", action="store_true", help="show the rules' guess (Enter accepts it)")
    ap.add_argument("--export", metavar="CSV", help="write all notices to this CSV instead of asking")
    args = ap.parse_args(argv)
    db = Database(config.DB_PATH)
    # group the same page together: similar notices in a row are faster to label
    notices = sorted(db.list_notices(limit=100_000), key=lambda n: (n["page_name"], n["title"]))
    db.close()
    if args.export:
        k = export_for_labelling(notices, load_labels(), Path(args.export))
        print(f"Wrote {k} notices to {args.export}")
        return
    try:
        label_session(notices, load_labels(), suggest=args.suggest)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Everything answered so far is saved.")


if __name__ == "__main__":
    main()