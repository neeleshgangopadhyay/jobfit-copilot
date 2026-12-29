"""Day 4 tests: transformer fit models (bi-encoder, cross-encoder).

They need PyTorch + transformers, so they run in Ubuntu/WSL and are skipped on
Windows. No downloads: a tiny randomly-initialised BERT (2 layers, 32 wide)
with a vocabulary built from the synthetic data stands in for MiniLM, so the
whole train -> save -> load -> score path is exercised in seconds on a CPU.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

# exc_type=ImportError: skip both when the package is missing and when it is
# installed but cannot load (on Windows, Application Control blocks its DLLs)
torch = pytest.importorskip("torch", exc_type=ImportError)
transformers = pytest.importorskip("transformers", exc_type=ImportError)

from jobfit.ml.fit import data as fitdata          # noqa: E402
from jobfit.ml.fit import deep                     # noqa: E402
from jobfit.ml.fit import score as fitscore        # noqa: E402


@pytest.fixture(scope="module")
def tiny_bases(tmp_path_factory):
    """Two local 'pretrained' models: an encoder (bi) and a classifier (cross)."""
    root = tmp_path_factory.mktemp("tiny")
    rows = fitdata.synthetic_pairs()
    words = set()
    for r in rows:
        words.update(re.findall(r"[a-z0-9]+|[^\sa-z0-9]", (r["resume"] + " " + r["jd"]).lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    # transformers 5 takes the vocabulary as a dict; a `vocab_file=` argument is
    # silently ignored, and every word would become [UNK] (found the hard way)
    tok = transformers.BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)},
                                         do_lower_case=True)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64,
                                  max_position_embeddings=512)
    torch.manual_seed(0)
    bi, cross = root / "bi", root / "cross"
    transformers.BertModel(cfg).save_pretrained(bi)
    tok.save_pretrained(bi)
    cfg.num_labels = 1
    transformers.BertForSequenceClassification(cfg).save_pretrained(cross)
    tok.save_pretrained(cross)
    return {"bi": str(bi), "cross": str(cross)}


def test_tiny_tokenizer_knows_its_words(tiny_bases):
    tok = transformers.AutoTokenizer.from_pretrained(tiny_bases["cross"])
    ids = tok("python sql")["input_ids"]
    assert tok.unk_token_id not in ids                     # guards the fixture itself


@pytest.fixture(scope="module")
def trained(tiny_bases, tmp_path_factory):
    out = tmp_path_factory.mktemp("deep")
    deep.main(["--synthetic", "--epochs", "2", "--batch", "16", "--lr", "1e-3",
               "--bi-base", tiny_bases["bi"], "--cross-base", tiny_bases["cross"],
               "--out", str(out)])
    return out


def test_training_writes_models_and_results(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {"rung3_bi_encoder", "rung4_cross_encoder"}
    for name, r in res["results"].items():
        assert 0 <= r["roc_auc"] <= 1 and 0 <= r["brier"] <= 1 and 0 <= r["jd_swap_drop"] <= 1
        assert len(res["history"][name]) == 2                     # one entry per epoch
    for kind in ("bi", "cross"):
        meta = json.loads((trained / kind / "meta.json").read_text(encoding="utf-8"))
        assert meta["synthetic"] is True and 0 < meta["threshold"] < 1
        assert (trained / kind / "head.json").exists()
    assert "rung4_cross_encoder" in (trained / "results.md").read_text(encoding="utf-8")
    assert (trained / "runs.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_bi_encoder_learns_on_synthetic_data(trained):
    # synthetic fit depends on skill overlap, which mean-pooled word vectors capture
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert res["results"]["rung3_bi_encoder"]["roc_auc"] > 0.75


@pytest.mark.parametrize("kind", ["bi", "cross"])
def test_training_loop_can_overfit_a_small_batch(tiny_bases, kind):
    # The standard sanity check for a training loop: memorise 32 examples.
    # (A randomly initialised tiny cross-encoder needs far more data than a test
    # can afford to GENERALISE; the real one starts from ms-marco and does not.)
    small = fitdata.synthetic_pairs()[:32]
    _, hist = deep.train_one(kind, tiny_bases[kind], small, small, torch.device("cpu"),
                             epochs=60, batch=8, lr=1e-3, progress=lambda s: None)
    assert hist[-1]["train_loss"] < 0.6 * hist[0]["train_loss"]
    assert max(h["val_auc"] for h in hist) > 0.95


@pytest.mark.parametrize("kind", ["bi", "cross"])
def test_scorer_matches_training_predictions(trained, kind):
    # the fast scoring path (bi: resume encoded once) must give the same numbers
    # as the evaluation path that encodes every pair
    scorer = deep.DeepScorer(kind, trained / kind)
    resume = "Data Scientist. Skills: python, pandas, sql, machine learning."
    jobs = ["We are hiring a data scientist. Requirements: python, sql.",
            "We are hiring a accountant. Requirements: tally, gst, excel."]
    fast = scorer.score(resume, jobs)
    slow = deep.predict(scorer.model, [resume] * 2, jobs, scorer.dev)
    assert fast.shape == (2,) and np.all((fast >= 0) & (fast <= 1))
    assert np.allclose(fast, slow, atol=1e-4)


def test_saved_bi_head_survives_reload(trained):
    m = deep.BiEncoder.load(trained / "bi")
    head = json.loads((trained / "bi" / "head.json").read_text(encoding="utf-8"))
    assert m.a.item() == pytest.approx(head["a"]) and m.b.item() == pytest.approx(head["b"])
    assert head["a"] != 10.0 or head["b"] != -5.0                     # the head was trained


def test_score_jobs_deep_output_like_classical(trained):
    scorer = deep.DeepScorer("cross", trained / "cross")
    jobs = [{"id": "1", "title": "Data Scientist Intern", "company": "Acme", "location": "Bengaluru",
             "description": "python, sql and machine learning", "url": "https://a/1"}]
    out = fitscore.score_jobs_deep(scorer, "Python, SQL, machine learning, pandas", jobs)
    assert out[0]["model"] == "rung4_cross_encoder" and 0 <= out[0]["score"] <= 1
    assert "python" in out[0]["matched"] and out[0]["reasons"] == []


def test_retraining_one_model_keeps_the_other_in_results(trained, tiny_bases):
    # found on the first real run: `--models cross` rewrote results.json without the bi row
    deep.main(["--synthetic", "--models", "cross", "--epochs", "1", "--lr", "1e-3",
               "--cross-base", tiny_bases["cross"], "--out", str(trained)])
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {"rung3_bi_encoder", "rung4_cross_encoder"}
    assert len(res["history"]["rung4_cross_encoder"]) == 1          # the new cross run
    assert "rung3_bi_encoder" in (trained / "results.md").read_text(encoding="utf-8")


def test_missing_model_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        deep.DeepScorer("bi", tmp_path / "nothing")


def test_unknown_kind_rejected():
    with pytest.raises(SystemExit):
        deep.main(["--models", "gpt", "--synthetic"])