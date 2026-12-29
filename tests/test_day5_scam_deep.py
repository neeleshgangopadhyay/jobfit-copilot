"""Day 5 tests: DistilBERT scam detector. Need PyTorch + transformers (Ubuntu/WSL);
skipped on Windows. A tiny random DistilBERT (2 layers, 32 wide) with a
vocabulary built from the synthetic ads stands in for the real one: no download.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
transformers = pytest.importorskip("transformers", exc_type=ImportError)

from jobfit.ml.scam import data as scamdata     # noqa: E402
from jobfit.ml.scam import deep                 # noqa: E402
from jobfit.ml.scam import train as scamtrain   # noqa: E402


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_distilbert")
    words = set()
    for r in scamdata.synthetic_postings():
        words.update(re.findall(r"[a-z0-9]+|[^\sa-z0-9]", scamdata.posting_text(r).lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    # vocab as a dict: transformers 5 ignores vocab_file= (lesson from Day 4)
    tok = transformers.DistilBertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)},
                                               do_lower_case=True)
    cfg = transformers.DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64, n_layers=2,
                                        n_heads=2, max_position_embeddings=512, num_labels=1)
    torch.manual_seed(0)
    transformers.DistilBertForSequenceClassification(cfg).save_pretrained(root)
    tok.save_pretrained(root)
    return str(root)


def test_tiny_tokenizer_knows_its_words_and_skips_token_types(tiny_base):
    tok = transformers.AutoTokenizer.from_pretrained(tiny_base)
    enc = tok("earn data entry from home")
    assert tok.unk_token_id not in enc["input_ids"]
    assert "token_type_ids" not in enc            # DistilBERT's forward() does not take them


@pytest.fixture(scope="module")
def trained(tiny_base, tmp_path_factory):
    classical = tmp_path_factory.mktemp("scam_classical")
    scamtrain.main(["--synthetic", "--no-leak-check", "--out", str(classical)])
    out = tmp_path_factory.mktemp("scam_deep")
    deep.main(["--synthetic", "--epochs", "2", "--batch", "16", "--lr", "1e-3", "--max-len", "64",
               "--base", tiny_base, "--classical", str(classical), "--out", str(out)])
    return out


def test_training_writes_model_and_results(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {deep.NAME, deep.ENSEMBLE}
    assert len(res["history"]) == 2
    for r in res["results"].values():
        assert 0 <= r["pr_auc"] <= 1 and 0 <= r["recall_at_p90"] <= 1
    meta = json.loads((trained / "distilbert" / "meta.json").read_text(encoding="utf-8"))
    assert meta["synthetic"] is True and 0 <= meta["threshold_p90"] <= 1
    table = (trained / "results.md").read_text(encoding="utf-8")
    assert "rung1_tfidf_logreg" in table and deep.NAME in table      # classical rows included


def test_distilbert_learns_on_synthetic_ads(trained):
    res = json.loads((trained / "results.json").read_text(encoding="utf-8"))
    assert res["results"][deep.NAME]["pr_auc"] > 0.5                  # chance is ~0.17


def test_predict_keeps_input_order(trained):
    # predict() sorts texts by length for speed; results must come back in input order
    scorer = deep.DeepScamScorer(trained / "distilbert")
    rows = scamdata.synthetic_postings(12, seed=3)
    together = scorer.score(rows)
    one_by_one = np.concatenate([scorer.score([r]) for r in rows])
    assert np.allclose(together, one_by_one, atol=1e-3)


def test_without_classical_bundle_there_is_no_ensemble_row(tiny_base, tmp_path):
    deep.main(["--synthetic", "--epochs", "1", "--max-len", "32", "--base", tiny_base,
               "--classical", str(tmp_path / "none"), "--out", str(tmp_path / "out")])
    res = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {deep.NAME}


def test_missing_model_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        deep.DeepScamScorer(tmp_path / "nothing")