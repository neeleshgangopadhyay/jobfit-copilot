"""Day 8: tailored resume lines and the grounding check (no network: the
language model is a fake that returns what a careless model would)."""
from __future__ import annotations

import json

import pytest

from jobfit.agent import tailor as T
from jobfit.agent.ground_check import Grounder, is_list_line, lines, numbers, units

RESUME = """Neelesh Gangopadhyay
M.Tech Data Science, IIT Bhopal (2025-2027), CGPA 8.6
Skills: Python, PyTorch, scikit-learn, SQL, Docker, NLP, LLM, RAG
- Fine-tuned a MiniLM bi-encoder for resume-job fit; macro-F1 rose from 0.586 to 0.679 and AUC from 0.628 to 0.767.
- Built a scam-posting detector on 17,880 job ads with DistilBERT; PR-AUC 0.740 against 0.136 for rules.
- Collected 4,477 jobs from 12 sources into SQLite and ranked them with a learned blend.
- Built a RAG question-answering bot over lecture notes with LangChain and FAISS.
"""

JOB = {"id": "j1", "title": "Machine Learning Intern", "company": "Wayfair", "location": "Bengaluru",
       "url": "https://x/j1",
       "description": "You will fine-tune NLP models in Python and PyTorch for ranking and recommendations, "
                      "build data pipelines over job and product data, deploy with Docker and Kubernetes on AWS, "
                      "and run A/B testing. Experience with transformers, retrieval and RAG is a plus."}


def test_units_and_numbers():
    u = units(RESUME)
    assert any(line.startswith("Fine-tuned a MiniLM") for line in u) and all(20 <= len(x) <= 600 for x in u)
    assert {"0.679", "4477", "17880", "12"} <= numbers(RESUME)
    assert numbers("improved accuracy by 30% in 2 weeks") == {"30%", "2"}


def test_grounder_keeps_true_claims_and_drops_invented_ones():
    g = Grounder(RESUME)
    true = g.check("Fine-tuned a MiniLM bi-encoder for resume-job matching, raising macro-F1 from 0.586 to 0.679.")
    assert true["ok"], true["reasons"]
    assert "MiniLM" in true["source"]
    inflated = g.check("Fine-tuned a MiniLM bi-encoder, raising macro-F1 to 0.75.")
    assert not inflated["ok"] and "0.75" in inflated["reasons"][0]
    new_skill = g.check("Deployed the fit model on Kubernetes and AWS with Docker.")
    assert not new_skill["ok"] and any("kubernetes" in r or "aws" in r for r in new_skill["reasons"])
    made_up = g.check("Led a team of interns building a fraud dashboard for a bank.")
    assert not made_up["ok"] and any("no resume line" in r for r in made_up["reasons"])


def test_pick_ranks_the_lines_that_fit_the_job():
    picked = T.pick(RESUME, JOB["title"] + " " + JOB["description"], k=3)
    assert len(picked) == 3
    assert all(p["line"] in RESUME for p in picked)                       # unchanged resume lines
    assert not any(p["line"].startswith("Skills:") for p in picked)      # the skills list is not a claim
    assert any("RAG" in p["line"] or "MiniLM" in p["line"] for p in picked)


def test_tailor_without_llm_is_extractive_and_honest_about_missing_skills():
    res = T.tailor(RESUME, JOB, k=4)
    assert res["llm"] is None and res["kept"] == [] and len(res["picked"]) == 4
    assert "pytorch" in res["skills_you_have"] and "docker" in res["skills_you_have"]
    assert "kubernetes" in res["skills_missing"] and "aws" in res["skills_missing"]
    md = T.markdown(res)
    assert "do not claim these" in md and "kubernetes" in md


def test_tailor_with_a_careless_llm_drops_what_it_invents():
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return ("Here you go:\n"
                "- Fine-tuned a MiniLM bi-encoder for resume-job fit, lifting macro-F1 from 0.586 to 0.679.\n"
                "- Built a DistilBERT scam-posting detector on 17,880 job ads (PR-AUC 0.740).\n"
                "- Deployed models on Kubernetes and AWS, cutting latency by 40%.\n"
                "- Improved ranking NDCG by 0.95 with transformers.\n")

    res = T.tailor(RESUME, JOB, k=4, llm=fake_llm)
    kept = [c["claim"] for c in res["kept"]]
    dropped = {c["claim"]: c["reasons"] for c in res["dropped"]}
    assert len(kept) == 2 and len(dropped) == 2
    assert any("Kubernetes" in c for c in dropped) and any("0.95" in " ".join(r) for r in dropped.values())
    # what was sent: the instructions, then ONLY picked resume lines, title and skill names (no raw job text)
    system, user = seen["messages"]
    payload = json.loads(user["content"])
    assert system["role"] == "system" and "ONLY facts" in system["content"]
    assert set(payload) == {"target_role", "skills_the_role_asks_for", "bullets"}
    assert "A/B testing" not in user["content"] and "Neelesh" not in user["content"]
    md = T.markdown(res)
    assert "Dropped by the grounding check" in md and "~~Deployed models on Kubernetes" in md


def test_bullets_parser():
    assert T.bullets("intro\n- one\n* two\n3. three\nnot a bullet") == ["one", "two", "three"]


def test_groq_errors_never_show_the_key(monkeypatch):
    import urllib.error

    def boom(req, timeout):
        assert req.headers["Authorization"] == "Bearer SECRET-KEY"
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(T.urllib.request, "urlopen", boom)
    with pytest.raises(T.FetchError) as exc:
        T.groq([{"role": "user", "content": "x"}], "SECRET-KEY", "openai/gpt-oss-20b")
    assert "SECRET" not in str(exc.value) and "401" in str(exc.value)


# ------------------------------------------------ the real resume, 2 Jan 2027
# PDF text keeps the page's line breaks: bullets were cut mid-sentence
# ("... Machine Learning, Deep"), and the picks were a skills-category line, an
# objective and a bare degree line instead of what was done.
WRAPPED = """PROFILE
M.Tech Data Science student at IIIT Bhopal and GATE-qualified engineer with hands-on experience in Machine Learning, Deep
Learning and NLP.
Seeking AI/ML Engineer internships to build reliable, production-ready AI systems.
SKILLS
Machine Learning & Deep Learning: Supervised & Unsupervised Learning (Regression, Classification, Clustering), Feature
Engineering, Model Evaluation
Data Analysis & Visualization: Pandas, NumPy, Matplotlib, Seaborn
PROJECTS
• Built a resume-job fit model: fine-tuned a MiniLM bi-encoder in PyTorch; macro-F1 rose from 0.586 to
0.679 on a leakage-free group split.
• Trained a DistilBERT scam-posting detector on 17,880 ads (PR-AUC 0.740).
EDUCATION
M.Tech in Data Science;
"""


def test_wrapped_pdf_lines_are_joined_back():
    ls = lines(WRAPPED)
    assert "M.Tech Data Science student at IIIT Bhopal and GATE-qualified engineer with hands-on experience in " \
           "Machine Learning, Deep Learning and NLP." in ls
    assert any(x.startswith("Built a resume-job fit model") and x.endswith("leakage-free group split.") for x in ls)
    assert "PROJECTS" in ls and "SKILLS" in ls                             # headings stay on their own


def test_claims_skip_category_lines_objectives_and_stubs():
    assert is_list_line("Data Analysis & Visualization: Pandas, NumPy, Matplotlib, Seaborn")
    assert is_list_line("Machine Learning & Deep Learning: Supervised & Unsupervised Learning (Regression)")
    assert not is_list_line("Built a resume-job fit model: fine-tuned a MiniLM bi-encoder in PyTorch.")
    c = T.claims(WRAPPED)
    assert not any(x.startswith(("Seeking", "Data Analysis", "Machine Learning & Deep", "M.Tech in")) for x in c)
    picked = T.pick(WRAPPED, JOB["title"] + " " + JOB["description"], k=3)
    assert picked[0]["line"].startswith("Built a resume-job fit model")   # what you did comes first
    assert picked[0]["achievement"] and not picked[-1]["achievement"]     # the summary only fills in


def test_a_line_the_model_copies_back_is_marked_unchanged():
    def echo(messages):
        return "\n".join(f"- {b}" for b in json.loads(messages[1]["content"])["bullets"])

    res = T.tailor(RESUME, JOB, k=2, llm=echo)
    assert res["kept"] and all(c["unchanged"] for c in res["kept"])
    assert "_(unchanged)_" in T.markdown(res)
    assert "do not return a bullet unchanged" in T.SYSTEM


# ------------------------------------------- second real run, 2 Jan 2027 14:05
def test_title_case_heading_is_not_glued_to_the_contact_line():
    text = ("Bhopal, India | +91 00000 00000 | me@example.com | linkedin.com/in/someone | github.com/someone\n"
            "Professional Summary\n"
            "M.Tech Data Science student with hands-on experience in Machine Learning and NLP.\n")
    assert "Professional Summary" in lines(text)


def test_names_and_degree_lines_are_not_claims():
    text = ("Indian Institute of Information Technology, Bhopal\n"
            "B.E. in Computer Science and Engineering;\n"
            "Evaluate programming assignments and exams for correctness, efficiency, and code quality.\n")
    assert T.claims(text) == ["Evaluate programming assignments and exams for correctness, efficiency, and code quality."]


def test_gpt_oss_gets_room_to_answer():
    # the 900-token budget was spent on reasoning and no bullet came back
    body = T.request_body([{"role": "user", "content": "x"}], "openai/gpt-oss-20b")
    assert body["max_completion_tokens"] >= 3000 and "max_tokens" not in body
    assert body["reasoning_effort"] == "low" and body["include_reasoning"] is False
    other = T.request_body([{"role": "user", "content": "x"}], "llama-3.3-70b-versatile")
    assert "reasoning_effort" not in other and "include_reasoning" not in other


def test_an_empty_answer_is_an_error_not_zero_lines(monkeypatch):
    import io

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout):
        return Resp(json.dumps({"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}).encode())

    monkeypatch.setattr(T.urllib.request, "urlopen", fake)
    with pytest.raises(T.FetchError) as exc:
        T.groq([{"role": "user", "content": "x"}], "KEY", "openai/gpt-oss-20b")
    assert "length" in str(exc.value) and "KEY" not in str(exc.value)


def test_bullets_in_other_shapes():
    assert T.bullets("Here are the bullets:\n• **Built** a thing that works well\n– Second one here\n(3) Third") == \
        ["Built a thing that works well", "Second one here", "Third"]
    assert T.bullets("Here you go:\nBuilt a fit model in PyTorch for job matching\nTrained a detector on ads") == \
        ["Built a fit model in PyTorch for job matching", "Trained a detector on ads"]


def test_no_lines_back_is_said_plainly():
    res = T.tailor(RESUME, JOB, k=2, llm=lambda m: "Sorry, I cannot.")
    assert res["kept"] == [] and res["dropped"] == [] and res["raw"] == "Sorry, I cannot."
    assert "the model returned no lines" in T.markdown(res)