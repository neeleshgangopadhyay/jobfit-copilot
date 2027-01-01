"""Day 8: the dashboard says when "Best for me" is learned from your grades
(and that the priority sliders are then not used). Needs Streamlit (WSL)."""
from __future__ import annotations

import numpy as np

from jobfit.ml.ranker import blend as B

from .test_day7_app import app, project  # noqa: F401  (fixtures)


def _deploy():
    m = B.Blend(nonneg=B.NONNEG_IDX).fit(np.random.default_rng(5).random((40, len(B.INPUTS))),
                                          np.r_[np.ones(20), np.zeros(20)])
    B.save(m, {"n": 75, "cv_auc": 0.82})                 # conftest: BLEND_FILE is a temporary place


def test_feed_and_setup_say_the_ranking_is_learned(app):
    at = app.run()
    assert not any("learned from your" in c.value for c in at.caption)   # no blend yet: nothing said
    _deploy()
    at = app.run()
    assert not at.exception
    assert any("learned from your 75 graded jobs" in c.value and "0.82" in c.value for c in at.caption)
    at.sidebar.radio[0].set_value("Setup").run()
    assert any("sliders are not used" in c.value for c in at.caption)