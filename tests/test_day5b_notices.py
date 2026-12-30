"""Day 5b tests: notice classifier (plain numpy; run on Windows too)."""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jobfit import config
from jobfit.core.db import Database
from jobfit.ml.notices import classify as C
from jobfit.ml.notices import labels as L
from jobfit.ml.notices import train as T
from jobfit.ml.notices.model import (SoftmaxReg, TfidfClassifier, confusion, cross_validate,
                                     group_key, macro_f1, notice_text, per_class,
                                     stratified_group_folds)

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ rules
@pytest.mark.parametrize("title, label", [
    ("Paid Internship Scheme at GTRE, Bengaluru", "internship"),
    ("Apprenticeship training for graduate engineers 2027", "internship"),
    ("Walk-in interview for selection of JRF at ISSA", "research_post"),
    ("Advertisement for the post of Project Associate-I in project RP04567", "research_post"),
    ("Engagement of Junior Research Fellow (JRF) at DEBEL", "research_post"),
    ("Recruitment of Scientist 'B' through GATE score", "entry_job"),
    ("Young Professional posts at NITI", "entry_job"),
    ("Engagement of Retired Officers as Consultant on contract basis", "senior_or_retired"),
    ("Recruitment of Assistant Professor (Grade I)", "senior_or_retired"),
    # a result about an internship is a result: the order of the rules matters
    ("List of Selected and waitlisted candidate for paid internship at IRDE, Dehradun", "result_update"),
    ("Extension of last date for JRF advertisement", "result_update"),
    ("Corrigendum to Advt. No. 12/2026", "result_update"),
    ("Tender for supply of laboratory equipment", "other"),
])
def test_rules(title, label):
    assert L.rule_label(title) == label


def test_classes_are_consistent():
    assert len(L.NAMES) == len(set(L.NAMES)) == 6
    assert set(L.FOR_STUDENTS) <= set(L.NAMES)
    assert {name for name, _ in L._RULES} <= set(L.NAMES)


# -------------------------------------------------------------- text/groups
def test_notice_text_puts_title_first_and_caps_context():
    t = notice_text("JRF at CAIR", "Advt No 5   End Date 31/01/2027 " + "x" * 1000)
    assert t.startswith("JRF at CAIR || Advt No 5 End Date") and len(t) < 330
    assert notice_text("JRF at CAIR") == "JRF at CAIR"


def test_file_name_titles_borrow_the_start_of_the_pdf():
    t = notice_text("vacancy29.pdf", "to Apply Online 12-Jan-2027", "Recruitment of Scientific Officers  (C)")
    assert t == "vacancy29.pdf || Recruitment of Scientific Officers (C) || to Apply Online 12-Jan-2027"
    # a real title does not need the PDF
    assert "Officers" not in notice_text("JRF at CAIR", "", "Recruitment of Scientific Officers")


def test_group_key_ignores_numbers_and_punctuation():
    assert group_key("Advt. for Project Associate-I (2026/12)") == group_key("ADVT for project associate I 2026-11")
    assert group_key("JRF at CAIR") != group_key("JRF at GTRE")


# ------------------------------------------------------------- label store
def test_labels_round_trip_last_answer_wins_and_bad_rows_dropped(tmp_path):
    p = tmp_path / "labels.csv"
    L.save_labels([{"notice_id": "a", "page_name": "DRDO", "title": "T1", "context": "", "label": "internship"},
                   {"notice_id": "b", "page_name": "DRDO", "title": "T2, with comma", "context": "x", "label": "other"},
                   {"notice_id": "a", "page_name": "DRDO", "title": "T1", "context": "", "label": "result_update"},
                   {"notice_id": "c", "page_name": "DRDO", "title": "T3", "context": "", "label": "nonsense"}], p)
    got = {r["notice_id"]: r for r in L.load_labels(p)}
    assert set(got) == {"a", "b"}
    assert got["a"]["label"] == "result_update" and got["b"]["title"] == "T2, with comma"
    assert not (tmp_path / "labels.tmp").exists()
    assert L.load_labels(tmp_path / "missing.csv") == []


def _notices():
    return [{"id": f"n{i}", "page_name": "DRDO", "title": t, "context": ""}
            for i, t in enumerate(["Paid internship at CAIR", "JRF at GTRE", "Result of test"])]


def test_label_session_keys_skip_back_quit(tmp_path):
    p = tmp_path / "labels.csv"
    answers = iter(["1", "x", "s", "b", "2", "q"])
    # 1: n0 internship | x: invalid, asked again | s: skip n1 | b: back to n0 (label removed)
    # 2: n0 research_post | q: quit
    out = L.label_session(_notices(), [], ask=lambda _: next(answers), show=lambda *_: None, path=p)
    assert [(r["notice_id"], r["label"]) for r in out] == [("n0", "research_post")]
    assert [(r["notice_id"], r["label"]) for r in L.load_labels(p)] == [("n0", "research_post")]


def test_label_session_shows_link_and_pdf_and_o_opens_the_link(tmp_path):
    p = tmp_path / "labels.csv"
    n = [{"id": "v", "page_name": "BARC", "title": "vacancy29.pdf", "context": "",
          "url": "https://barc/vacancy29.pdf", "pdf_text": "Recruitment of  Scientific Officers 2027"}]
    answers, opened, seen = iter(["o", "3"]), [], []
    out = L.label_session(n, [], ask=lambda _: next(answers), show=lambda *a: seen.append(" ".join(map(str, a))),
                          path=p, open_url=opened.append)
    assert opened == ["https://barc/vacancy29.pdf"]                     # o opened, then asked again
    assert out[0]["label"] == "entry_job" and out[0]["pdf_start"] == "Recruitment of Scientific Officers 2027"
    assert any("pdf    : Recruitment of Scientific Officers" in s for s in seen)
    assert any("link   : https://barc/vacancy29.pdf" in s for s in seen)
    assert L.load_labels(p)[0]["pdf_start"].startswith("Recruitment")


def test_pdf_start_keeps_the_english_half_of_a_bilingual_notice():
    # first real run: BARC's vacancy29.pdf starts with broken Hindi text
    n = {"pdf_text": "भाारत सरकाार Government of India भााभाा परमााणुु Bhabha Atomic Research Centre "
                     "डीी.डीी.एफ.एस DDFS-2027 fellowship"}
    assert L.pdf_start(n) == "Government of India Bhabha Atomic Research Centre DDFS-2027 fellowship"
    assert L.pdf_start({"pdf_text": None}) == ""


def test_export_writes_every_notice_and_keeps_your_labels(tmp_path):
    p = tmp_path / "to_label.csv"
    notices = [dict(n, url=f"https://x/{n['id']}") for n in _notices()]
    k = L.export_for_labelling(notices, [{"notice_id": "n1", "label": "research_post",
                                          "labelled_at": "2026-12-30 00:40"}], p)
    assert k == 3 and p.read_bytes().startswith(b"\xef\xbb\xbf")            # BOM for Excel
    import csv as _csv
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(_csv.DictReader(f))
    assert [r["label"] for r in rows] == ["", "research_post", ""] and rows[2]["url"] == "https://x/n2"
    # filled in elsewhere (spaces around a label are fine) and saved back: loads as labels
    rows[0]["label"], rows[2]["label"] = " internship ", "result_update"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=L.EXPORT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert {r["notice_id"]: r["label"] for r in L.load_labels(p)} == {
        "n0": "internship", "n1": "research_post", "n2": "result_update"}


def test_label_session_resumes_and_enter_accepts_the_suggestion(tmp_path):
    p = tmp_path / "labels.csv"
    first = L.label_session(_notices(), [], ask=lambda _: "q", show=lambda *_: None, path=p)
    assert first == []
    seen = []
    out = L.label_session(_notices(), [{"notice_id": "n0", "page_name": "DRDO", "title": "x",
                                        "context": "", "label": "internship"}],
                          suggest=True, ask=lambda _: "", show=lambda *a: seen.append(" ".join(map(str, a))), path=p)
    assert {r["notice_id"]: r["label"] for r in out} == {"n0": "internship", "n1": "research_post",
                                                          "n2": "result_update"}
    assert any("rules say: research_post" in s for s in seen)
    assert not any("Paid internship at CAIR" in s for s in seen)        # n0 was not asked again


# ------------------------------------------------------------------ model
def test_softmax_regression_learns_three_classes():
    rng = np.random.default_rng(0)
    centers = np.eye(3) * 4
    X = np.vstack([rng.normal(c, 1, size=(40, 3)) for c in centers])
    y = np.repeat([0, 1, 2], 40)
    m = SoftmaxReg(epochs=300).fit(X, y, 6)
    P = m.predict_proba(X)
    assert np.allclose(P.sum(1), 1) and (P.argmax(1) == y).mean() > 0.95


def test_tfidf_classifier_and_top_words():
    rows = T.synthetic_labels(120)
    texts = [r["title"] for r in rows]
    y = np.array([L.NAMES.index(r["label"]) for r in rows])
    m = TfidfClassifier().fit(texts, y)
    k = L.NAMES.index("research_post")
    assert m.predict_proba(["Walk-in interview for JRF at CAIR"]).argmax() == k
    assert "jrf" in m.top_words("Walk-in interview for JRF at CAIR", k)


def test_folds_keep_groups_together_and_cover_classes():
    rows = T.synthetic_labels(240)
    y = [L.NAMES.index(r["label"]) for r in rows]
    groups = [group_key(r["title"]) for r in rows]
    folds = stratified_group_folds(y, groups, k=5)
    for g in set(groups):
        assert len({f for f, gg in zip(folds, groups) if gg == g}) == 1
    for f in range(5):
        assert {y[i] for i in range(len(y)) if folds[i] == f} == set(range(6))


def test_metrics_by_hand():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    # class 0: tp1 fp1 fn1 -> 0.5; class 1: tp2 fp1 fn0 -> 0.8; class 2: tp0 fn1 -> 0
    assert macro_f1(y, p) == pytest.approx((0.5 + 0.8 + 0) / 3)
    pc = per_class(y, p)
    assert pc["internship"] == {"n": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert confusion(y, p)[0].tolist() == [1, 1, 0, 0, 0, 0]


def test_cross_validation_on_synthetic_notices():
    rows = T.synthetic_labels(240)
    texts = [r["title"] for r in rows]
    y = [L.NAMES.index(r["label"]) for r in rows]
    res = cross_validate(TfidfClassifier, texts, y, [group_key(t) for t in texts])
    assert res["folds"] == 15 and res["macro_f1"] > 0.6 and len(res["oof"]) == len(rows)
    assert sum(map(sum, res["confusion"])) == len(rows)


# --------------------------------------------------------------- training
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("notices")
    T.main(["--synthetic", "--out", str(out)])
    return out


def test_training_writes_bundle_and_results(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {"rung0_rules", "rung1_tfidf_softmax"}
    assert res["deployed"] in res["results"] and res["n_labels"] == 240
    bundle = C.load_bundle(trained / "notice_bundle.pkl")
    assert bundle["classes"] == L.NAMES and bundle["synthetic"] is True


def test_too_few_labels_stops_with_a_clear_message(tmp_path):
    p = tmp_path / "labels.csv"
    L.save_labels(T.synthetic_labels(10), p)
    with pytest.raises(SystemExit, match="Label at least"):
        T.main(["--labels", str(p), "--out", str(tmp_path / "out")])


def test_real_labels_file_trains(tmp_path):
    p = tmp_path / "labels.csv"
    L.save_labels(T.synthetic_labels(90, seed=3), p)
    T.main(["--labels", str(p), "--out", str(tmp_path / "out")])
    res = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert res["synthetic"] is False and res["n_labels"] == 90


def test_bundle_pickle_loads_when_trained_as_a_script(tmp_path):
    done = subprocess.run([sys.executable, "-m", "jobfit.ml.notices.train", "--synthetic",
                           "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    bundle = C.load_bundle(tmp_path / "notice_bundle.pkl")
    assert type(bundle["model"]).__module__ == "jobfit.ml.notices.model"


# --------------------------------------------------------------- classify
def _store(db):
    db.upsert_notices([
        {"id": "a", "page_name": "DRDO", "page_url": "https://drdo/x", "url": "https://drdo/a.pdf",
         "title": "Walk-in interview for JRF at ISSA", "context": "End Date 05/01/2099", "is_pdf": True},
        {"id": "b", "page_name": "DRDO", "page_url": "https://drdo/x", "url": "https://drdo/b.pdf",
         "title": "Engagement of retired officers as consultants", "context": "End Date 10/01/2099"},
        {"id": "c", "page_name": "IISc", "page_url": "https://iisc/x", "url": "https://iisc/c",
         "title": "Summer internship for students", "context": ""},
    ])


def test_classify_uses_your_label_over_the_model(trained):
    bundle = C.load_bundle(trained / "notice_bundle.pkl")
    db = Database(":memory:")
    _store(db)
    mine = [{"notice_id": "b", "label": "other"}]
    done = {d["notice"]["id"]: d for d in C.classify(db.list_notices(), mine, bundle["model"], "tfidf")}
    assert done["b"]["label"] == "other" and done["b"]["source"] == "you" and done["b"]["prob"] == 1.0
    assert done["a"]["label"] == "research_post" and done["a"]["end_date"] == "2099-01-05"
    assert done["c"]["end_date"] is None
    C.save(db, list(done.values()))
    C.save(db, list(done.values()))                    # running twice replaces, no duplicates
    assert db.conn.execute("SELECT COUNT(*) FROM notice_classes").fetchone()[0] == 3
    db.close()


def test_closing_date_is_the_last_date_in_the_context():
    # first real run: "Live from 23.12.2026 ... to 22.01.2027" was read as closed on 23.12
    n = {"context": "Online Application Portal Live from 23.12.2026 (10:00 Hrs) to 22.01.2027 (Till 23:55 Hrs)."}
    assert C.closing_date(n) == "2027-01-22"
    assert C.closing_date({"context": "[Last Date: 12/01/2027] 02/2026 12-01-2027"}) == "2027-01-12"
    assert C.closing_date({"context": "Published 1 March 2026, apply by March 31, 2026"}) == "2026-03-31"
    assert C.closing_date({"context": "Advertisement No 5 End Date 05/01/2027 Published 14/12/2026"}) == "2027-01-05"
    assert C.closing_date({"context": "no dates here"}) is None and C.closing_date({}) is None


def test_classify_without_training_says_what_to_do(tmp_path, monkeypatch):
    # found on the first real run: a missing model printed a traceback
    real = C.load_bundle
    monkeypatch.setattr(C, "load_bundle", lambda: real(tmp_path / "nothing.pkl"))
    monkeypatch.setattr(L, "load_labels", lambda: [])
    with pytest.raises(SystemExit, match="Train first"):
        C.main([])


def test_classify_main_lists_open_student_notices(trained, tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "j.sqlite3"
    db = Database(db_path)
    _store(db)
    db.close()
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setattr(C, "load_bundle", lambda: pickle.loads((trained / "notice_bundle.pkl").read_bytes()))
    monkeypatch.setattr(L, "load_labels", lambda: [])
    C.main([])
    out = capsys.readouterr().out
    assert "Classified 3 notices" in out
    assert "Walk-in interview for JRF at ISSA" in out              # open research post
    assert "retired officers" not in out                            # not for students
    assert "Summer internship for students" in out                  # undated, still listed