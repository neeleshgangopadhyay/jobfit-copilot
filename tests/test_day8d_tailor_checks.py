"""Day 8: what the first real Groq rewrite (2 Jan 2027, gpt-oss-20b) showed:
ongoing work written up as finished, tool names dropped, and non-breaking
hyphens that break copy-paste."""
from __future__ import annotations

from jobfit.agent import tailor as T
from jobfit.agent.ground_check import Grounder, ongoing_made_done

RESUME = """Building a four-emotion EEG recognition system on the DEAP dataset (32 participants) using one-vs-rest Improved ShallowConvNet detectors whose outputs are fused into a single prediction.
Raised retrieval hit-rate@5 from 71.8% to 87.2% on 40 evaluation questions by fusing dense and BM25 retrieval.
"""


def test_ongoing_work_may_not_become_finished():
    g = Grounder(RESUME)
    done = g.check("Developed a four-emotion EEG recognition system on the DEAP dataset (32 participants) "
                   "using one-vs-rest Improved ShallowConvNet detectors.")
    assert not done["ok"] and any("ongoing" in r for r in done["reasons"])
    still = g.check("Building a four-emotion EEG recognition system on the DEAP dataset (32 participants) "
                    "with one-vs-rest Improved ShallowConvNet detectors fused into one prediction.")
    assert still["ok"], still["reasons"]
    finished = g.check("Improved retrieval hit-rate@5 from 71.8% to 87.2% on 40 evaluation questions "
                       "by fusing dense and BM25 retrieval.")
    assert finished["ok"], finished["reasons"]                   # past work may stay past


def test_the_rule_itself():
    assert ongoing_made_done("Building a system", "Developed a system")
    assert not ongoing_made_done("Building a system", "Building a system")
    assert not ongoing_made_done("Raised hit-rate", "Improved hit-rate")
    assert not ongoing_made_done("", "Developed")


def test_prompt_keeps_tools_and_tense():
    assert "Keep the tools and technologies" in T.SYSTEM and "keep it ongoing" in T.SYSTEM


def test_non_breaking_hyphens_become_plain():
    out = T.bullets("- Validated LLM\u2011parsed requests with a rule\u2010based layer")
    assert out == ["Validated LLM-parsed requests with a rule-based layer"]