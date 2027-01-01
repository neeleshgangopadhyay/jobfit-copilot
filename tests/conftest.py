"""Shared test setup: no test may read the user's real files in data/.

Found on 1 Jan 2027: once `relevance --learn` deployed data/models/ranker/
blend.json on the laptop, the Day 6/7 ranker tests started ranking their
made-up jobs with the user's learned blend and failed (the sandbox, with no
blend.json, passed). Every test now sees an empty blend location unless it
sets its own (the relevance tests do).
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_real_learned_blend(tmp_path, monkeypatch):
    from jobfit.ml.ranker import blend as B
    monkeypatch.setattr(B, "BLEND_FILE", tmp_path / "no_blend" / "blend.json")