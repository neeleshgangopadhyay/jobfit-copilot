"""Day 5b tests: frozen-MiniLM notice classifier. Need PyTorch (Ubuntu/WSL);
skipped on Windows. A tiny random BERT stands in for MiniLM: no download."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)
transformers = pytest.importorskip("transformers", exc_type=ImportError)

from jobfit.ml.notices import train as T            # noqa: E402
from jobfit.ml.notices.embed import MiniLM          # noqa: E402


@pytest.fixture(scope="module")
def tiny_encoder(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_minilm")
    words = set()
    for r in T.synthetic_labels():
        words.update(re.findall(r"[a-z0-9]+|[^\sa-z0-9]", r["title"].lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words)
    tok = transformers.BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64)
    torch.manual_seed(0)
    transformers.BertModel(cfg).save_pretrained(root)
    tok.save_pretrained(root)
    return str(root)


def test_embeddings_are_unit_length_cached_and_in_order(tiny_encoder):
    enc = MiniLM(tiny_encoder)
    texts = ["JRF at CAIR", "Result of test", "JRF at CAIR"]
    E = enc(texts)
    assert E.shape == (3, 32) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)
    assert np.allclose(E[0], E[2]) and len(enc._cache) == 2
    assert np.allclose(enc(["Result of test"])[0], E[1], atol=1e-6)
    assert enc([]).shape == (0, 32)


def test_training_with_minilm_adds_rung2(tiny_encoder, tmp_path):
    T.main(["--synthetic", "--minilm", "--minilm-base", tiny_encoder, "--out", str(tmp_path)])
    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert set(res["results"]) == {"rung0_rules", "rung1_tfidf_softmax", "rung2_minilm_softmax"}
    assert res["results"]["rung2_minilm_softmax"]["folds"] == 15
    assert res["deployed"] in ("rung0_rules", "rung1_tfidf_softmax")    # Windows can run it