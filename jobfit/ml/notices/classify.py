"""Label every stored notice and list the open ones you can apply to.

    python -m jobfit.ml.notices.classify               # rules or TF-IDF, whichever won in train.py
    python -m jobfit.ml.notices.classify --all         # every class, not only student-relevant
    python -m jobfit.ml.notices.classify --model rung2_minilm_softmax   # Ubuntu/WSL only

Your own labels always win over a model's guess. Results go to the
`notice_classes` table for the dashboard (Day 7).
"""
from __future__ import annotations

import argparse
import pickle
from datetime import date
from pathlib import Path

import numpy as np

from ... import config
from ...core.db import Database
from ...core.schema import utc_now_iso
from ...sources.notices import _DATE, _DATE_DMY_WORD, _DATE_MDY_WORD, _MONTHS, _iso, notice_fields
from . import labels as L
from .model import EmbeddingClassifier, RuleClassifier, TfidfClassifier, notice_text
from .train import BUNDLE

NOTICE_CLASSES_SQL = """
CREATE TABLE IF NOT EXISTS notice_classes (
    notice_id  TEXT PRIMARY KEY REFERENCES notices (id),
    label      TEXT NOT NULL,
    prob       REAL NOT NULL,      -- 1.0 for your own labels and for rules
    source     TEXT NOT NULL,      -- "you" or the model name
    end_date   TEXT,               -- ISO closing date if one was found
    scored_at  TEXT NOT NULL
);
"""


def load_bundle(path: Path = BUNDLE) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python -m jobfit.ml.notices.train")
    with open(path, "rb") as f:          # our own pickle (train.py)
        return pickle.load(f)


def all_dates(text: str) -> list[str]:
    """Every date in `text` as ISO (same formats as the watcher's find_date)."""
    out = []
    for rx, order in ((_DATE, "dmy"), (_DATE_DMY_WORD, "dWy"), (_DATE_MDY_WORD, "Wdy")):
        for m in rx.finditer(text or ""):
            g = m.groups()
            if order == "dmy":
                d, mo, y = g[0], g[1], g[2]
            elif order == "dWy":
                d, mo, y = g[0], str(_MONTHS[g[1][:3].lower()]), g[2]
            else:
                mo, d, y = str(_MONTHS[g[0][:3].lower()]), g[1], g[2]
            iso = _iso(d, mo, y)
            if iso:
                out.append(iso)
    return out


def closing_date(n: dict) -> str | None:
    """'End Date' field first (DRDO layout); else the LATEST date in the
    context. The first version took the first date, but a notice usually
    gives the publication or opening date before the closing date: IIT
    Delhi's "Live from 23.12.2026 ... to 22.01.2027" was read as closed."""
    ctx = n.get("context") or ""
    return notice_fields(ctx)["end_date"] or max(all_dates(ctx), default=None)


def classify(notices: list[dict], labels: list[dict], model, model_name: str) -> list[dict]:
    texts = [notice_text(n["title"], n.get("context", ""), L.pdf_start(n)) for n in notices]
    P = model.predict_proba(texts) if notices else np.zeros((0, len(L.NAMES)))
    mine = {r["notice_id"]: r["label"] for r in labels}
    out = []
    for n, p in zip(notices, P):
        if n["id"] in mine:
            label, prob, source = mine[n["id"]], 1.0, "you"
        else:
            k = int(p.argmax())
            label, prob, source = L.NAMES[k], float(p[k]), model_name
        out.append({"notice": n, "label": label, "prob": prob, "source": source,
                    "end_date": closing_date(n)})
    return out


def save(db: Database, done: list[dict]) -> None:
    db.conn.executescript(NOTICE_CLASSES_SQL)
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute("DELETE FROM notice_classes")          # notices pruned from pages go too
        conn.executemany(
            "INSERT INTO notice_classes (notice_id, label, prob, source, end_date, scored_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(d["notice"]["id"], d["label"], d["prob"], d["source"], d["end_date"], now) for d in done])


def pick_model(name: str | None, bundle: dict, labels: list[dict]):
    name = name or bundle["deployed"]
    if name == RuleClassifier.name:
        return RuleClassifier(), name
    if name == TfidfClassifier.name:
        return bundle["model"], name
    if name == EmbeddingClassifier.name:
        from .embed import MiniLM                           # PyTorch: Ubuntu/WSL only
        texts = [notice_text(r["title"], r.get("context", ""), r.get("pdf_start", "")) for r in labels]
        y = np.array([L.NAMES.index(r["label"]) for r in labels])
        return EmbeddingClassifier(MiniLM()).fit(texts, y), name
    raise SystemExit(f"unknown model {name!r}; use {RuleClassifier.name}, "
                     f"{TfidfClassifier.name} or {EmbeddingClassifier.name}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Classify stored notices; list open ones.")
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true", help="show every class")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args(argv)

    labels = L.load_labels()
    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None           # a clear message, not a traceback
    if bundle.get("synthetic"):
        print("WARNING: trained on SYNTHETIC notices. Run python -m jobfit.ml.notices.train first.\n")
    model, name = pick_model(args.model, bundle, labels)
    db = Database(config.DB_PATH)
    notices = db.list_notices(limit=100_000)
    done = classify(notices, labels, model, name)
    save(db, done)
    db.close()

    counts = {c: sum(d["label"] == c for d in done) for c in L.NAMES}
    mine = sum(d["source"] == "you" for d in done)
    print(f"Classified {len(done)} notices with {name} ({mine} by your own labels):")
    print("   " + ", ".join(f"{c} {k}" for c, k in counts.items()))

    wanted = L.NAMES if args.all else L.FOR_STUDENTS
    today = date.today()
    shown = [d for d in done if d["label"] in wanted]
    open_ = sorted((d for d in shown if d["end_date"] and date.fromisoformat(d["end_date"]) >= today),
                   key=lambda d: d["end_date"])
    undated = sorted((d for d in shown if not d["end_date"]),
                     key=lambda d: d["notice"]["first_seen"], reverse=True)
    print(f"\nOPEN, closing date ahead ({len(open_)}):")
    for d in open_[:args.top]:
        n, left = d["notice"], (date.fromisoformat(d["end_date"]) - today).days
        guess = "" if d["source"] == "you" else f" ({d['prob']:.0%})"
        print(f"  {left:>3} days  {d['label']:<14}{guess:<7} [{n['page_name'][:16]}] {n['title'][:80]}")
        print(f"            closes {d['end_date']}   {n['url'][:100]}")
    print(f"\nNO DATE FOUND, newest first ({len(undated)}; open the link to check):")
    for d in undated[:args.top]:
        n = d["notice"]
        guess = "" if d["source"] == "you" else f" ({d['prob']:.0%})"
        print(f"  {d['label']:<14}{guess:<7} [{n['page_name'][:16]}] {n['title'][:80]}")
        print(f"            {n['url'][:100]}")


if __name__ == "__main__":
    main()