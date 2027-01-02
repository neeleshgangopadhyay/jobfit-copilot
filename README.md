# JobFit Copilot

[![CI](https://github.com/neeleshgangopadhyay/jobfit-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/neeleshgangopadhyay/jobfit-copilot/actions/workflows/ci.yml)

A local, personal job radar for an Indian ML/AI student. It collects internships
and entry-level jobs from company career boards, job portals, off-campus news
sites and government recruitment notices. Then it:
- removes duplicates and flags likely scams;
- scores every job against your resume with classical and deep-learning models;
- ranks the jobs with a method chosen by evaluation on jobs you graded yourself.

**It never applies for you.** You review the feed, open the official posting, and
apply yourself. Everything runs on your own machine.

## What it does

| Step | How |
|---|---|
| **Collect** | Greenhouse, Lever, Ashby, Workday and SmartRecruiters public boards; Naukri, Indeed and Glassdoor through `python-jobspy`; Google Jobs through the licensed SerpApi (opt-in); off-campus drive posts from Freshershunt and Jobcode; 13 official recruitment pages (DRDO, ISRO, BARC, IISc, IIT Delhi, CSIR, …). 4,477 jobs stored on the last full run. |
| **Clean** | Cross-portal duplicates: RapidFuzz rules with union-find. Likely scams: a classifier trained on EMSCAD plus 9 action-based red-flag rules. Closed drives: detected from the post text. |
| **Score** | Resume-to-job fit with five models, from TF-IDF cosine to a fine-tuned MiniLM bi-encoder and cross-encoder. Matched and missing skills come from a vocabulary of about 190 skills. |
| **Rank** | "Best for me" = the method that won on 75 open jobs graded blind (see [real-job evaluation](#4-ranking-real-jobs-graded-blind)). Falls back to priority sliders when nothing is deployed. |
| **Notices** | Government notices are classified (internship, research post, entry job, senior/retired, result, other), with closing dates and an .ics calendar export. |
| **Tailor** | Picks your resume lines that fit one job. Optionally, an LLM rephrases them, and a **grounding check** drops any line that adds a number, skill or claim your resume does not have. |
| **Use** | Streamlit dashboard, command line, and a local FastAPI service (also as a Docker image). |

## Results

Every number below comes from a run of the code in this repository. Test sets
are touched once; models and thresholds are chosen on validation data only.

### 1. Resume-to-job fit (public dataset)

Dataset: [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit), 8,000 pairs, 643 distinct resumes. "Good" and "Potential" fit count as Fit.

**Leakage:** in the official split, 100% of test rows reuse a training resume. All results here use a **group split by resume** (80/20, with 15% of train held out for validation).

**JD-swap drop:** how often the model scores a resume lower after its real job is swapped for a random one. A model that only learned "this resume looks strong" scores near 0.5.

| Model | Macro-F1 | ROC-AUC | Brier ↓ | JD-swap drop |
|---|---|---|---|---|
| Rung 0: TF-IDF cosine | 0.586 | 0.628 | 0.241 | 0.653 |
| Rung 1: logistic regression (hand-made features + shared words) | 0.593 | 0.635 | 0.239 | 0.668 |
| Rung 2: gradient-boosted trees (own numpy implementation) | 0.616 | 0.674 | 0.228 | 0.704 |
| **Rung 3: MiniLM bi-encoder, fine-tuned** | **0.679** | **0.767** | **0.210** | **0.820** |
| Rung 4: MiniLM cross-encoder, fine-tuned (5 epochs) | 0.668 | 0.740 | 0.231 | 0.789 |

Transformers were fine-tuned on an RTX 5050 laptop GPU, at about 30 s per epoch. A repeat run of the bi-encoder gave macro-F1 0.675 with the same AUC (GPU non-determinism).

### 2. Scam-posting detector (public dataset)

Dataset: EMSCAD ("Real or Fake Job Postings"): 17,880 ads, 4.8% fraudulent. The test set has 175 scams. The split groups duplicate ads together, and only fields that real portals also have are used.

| Model | PR-AUC (chance 0.048) |
|---|---|
| Red-flag rules only (logistic regression on 9 rules) | 0.136 |
| TF-IDF + logistic regression | 0.702 |
| TF-IDF + gradient-boosted trees (deployed on Windows; precision 0.90, recall 0.43 at the alert threshold) | 0.710 |
| DistilBERT, fine-tuned | 0.723 |
| **DistilBERT + TF-IDF average** (recall 0.53 at the same threshold) | **0.740** |

**Leakage check:** the same TF-IDF model scores 0.869 on a *random* split. 21% of test ads, and 33% of test scams, have a duplicate in train. Random-split numbers on this dataset are inflated.

### 3. Government-notice classifier (own labels)

170 notice titles, 6 classes. 3×5 repeated stratified group cross-validation:

| Model | Macro-F1 |
|---|---|
| Hand-written rules (written before labelling) | 0.551 |
| **TF-IDF softmax regression (deployed: runs on Windows)** | **0.759 ± 0.130** |
| Frozen MiniLM embeddings + softmax | 0.760 ± 0.096 |

Label provenance: 40 labels by the user, 11 corrected after review, and 130 filled in by an AI assistant and reviewed by the user. The two models tie, so the simpler one is deployed.

### 4. Ranking real jobs (graded blind)

The public fit dataset is mostly sales, HR and finance resumes. The question that matters is whether the ranking works on *my* resume and *real* Indian postings.

**Method:**
- A pool of 100 jobs: the top 15 of each method, filled up with random jobs, then shuffled.
- Each job was graded blind: 2 = would apply, 1 = maybe, 0 = not for me.
- Metrics are computed on the 75 jobs still open (27 apply, 18 maybe, 30 no).
- The learned blends are scored with 5-fold cross-validation repeated 10 times.

| Method | Precision@10 | NDCG@10 | AUC |
|---|---|---|---|
| **TF-IDF cosine alone (deployed as "Best for me")** | **1.00** | **1.00** | **0.81** |
| Learned blend, free weights | 1.00 | 1.00 | 0.82 (95% CI 0.71–0.90) |
| Learned blend, preferences ≥ 0 | 0.80 | 0.78 | 0.76 |
| Average of the fit models | 1.00 | 0.87 | 0.76 |
| MiniLM bi-encoder | 1.00 | 0.73 | 0.70 |
| MiniLM cross-encoder | 0.90 | 0.63 | 0.69 |
| Hand-set priority sliders (the original "Best for me") | 0.60 | 0.45 | 0.55 |
| Gradient-boosted trees | 0.60 | 0.21 | 0.63 |
| Newest first | 0.30 | 0.21 | 0.38 |
| Random | 0.60 | 0.44 | 0.50 |

**What this showed:**
- The hand-set priority blend (salary, location, company type, freshness) was no better than random. It buried the fit signal.
- The free learned blend matched TF-IDF only by giving salary, location, company and freshness *negative* weights. With 75 grades, that reflects which jobs happened to be graded, not a real dislike of pay or of the user's own cities. With those weights held at zero or above, it did worse than TF-IDF.
- So "Best for me" is chosen by the evidence, with ties going to the simpler method: **plain TF-IDF cosine**.
- The transformers that won on the public dataset did *not* win on real jobs for this resume: a domain-shift result worth knowing.

### 5. Tailoring with a grounding check

The tailoring step picks resume lines that fit a job: your own words, so true by definition. With `--llm`, a Groq model rephrases them (`openai/gpt-oss-20b` by default). Each rephrased line must then pass four checks against the resume:
- every **number** in it appears on the resume;
- every **skill** it names is on the resume;
- it is **supported**: TF-IDF cosine ≥ 0.35 with a resume line;
- work the resume calls **ongoing** ("Building …") is not turned into finished work ("Developed …").

Lines that fail are dropped and listed with the reason. Problems found on real runs and fixed:
- PDF line wraps cut bullets mid-sentence.
- Skills-category lines and the objective were picked as claims.
- The reasoning model spent its whole token budget on reasoning and returned no text.
- A thesis in progress was rewritten as finished.
- Non-breaking hyphens broke copy-paste.

## Quick start

Tested on Windows 11 (cmd, Python 3.14), plus WSL2 Ubuntu for the GPU, dashboard and API parts. On the author's laptop, Windows Application Control blocks newly installed compiled packages (scikit-learn, xgboost, torch, streamlit, pydantic-core). So:
- **The Windows side is plain numpy**: the classical models here are numpy implementations.
- **Deep learning, the dashboard and the API run in Ubuntu (WSL)**, on the same project folder.

```
cd C:\Projects\jobfit-copilot
pip install -r requirements.txt
copy config\profile.example.json config\profile.json
copy config\sources.example.json config\sources.json
copy .env.example .env
python -m pytest -q
```

Fill in `config\profile.json` (or use the dashboard's Setup page) and put your resume in `data\` (`.pdf` or `.txt`). Any keys go in `.env` with a text editor. **Never put a key on a command line.**

### Daily use

| What | Command | Where |
|---|---|---|
| Collect new jobs and notices (once a day) | `python -m jobfit.collect` | Windows |
| What's in the database | `python -m jobfit.report` | Windows |
| Train the classical fit models | `python -m jobfit.ml.fit.train` | Windows |
| Fine-tune the transformers | `python -m jobfit.ml.fit.deep` | Ubuntu (GPU) |
| Score all jobs against your resume | `python -m jobfit.ml.fit.score --model rung3_bi_encoder` | Ubuntu |
| Scam scores | `python -m jobfit.ml.scam.score` | Windows |
| Classify notices | `python -m jobfit.ml.notices.classify` | Windows |
| Ranked feed in the terminal | `python -m jobfit.ml.ranker.rank --tech-only` | Windows |
| Grade jobs blind / evaluate / learn "Best for me" | `python -m jobfit.ml.ranker.relevance` / `--eval` / `--learn` | Windows |
| Resume lines for one job | `python -m jobfit.agent.tailor "company words" [--llm]` | Windows |
| Dashboard | `python -m streamlit run jobfit/app/streamlit_app.py` | Ubuntu |
| API | `python -m jobfit.api.server` → http://127.0.0.1:8000/docs | Ubuntu |

Ubuntu setup: `pip install -r requirements.txt -r requirements-gpu.txt` in a virtual environment.

### API

| Endpoint | What it returns |
|---|---|
| `GET /health` | jobs stored, how the feed is ranked |
| `GET /rank?top=20&search=ml` | the ranked feed, the same one the dashboard shows |
| `POST /score` `{"title", "description"}` | fit of a pasted job ad against your resume; nothing is stored |
| `POST /tailor` `{"job_id", "k", "llm"}` | resume lines for one stored job, grounding-checked |

It listens on 127.0.0.1 only and sends no CORS headers.

### Docker

The image holds the code only. Your data, models, profile and keys are mounted when the container starts.

```
docker build -t jobfit-api .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/app/data" -v "$PWD/config:/app/config:ro" jobfit-api
```

- For tailoring with Groq, add `--env-file .env`.
- The container runs as a non-root user.
- CI builds the image and checks `/health` on every push.

## Privacy, safety and source rules

- **Local only.** `.env`, `config/profile.json` and `data/` (database, resume, grades, models, tailored output) are git-ignored, and none of them go into the Docker image. The dashboard and API bind to 127.0.0.1.
- **Never applies anywhere.** Nothing is submitted to any employer.
- **LLM calls** send only the picked resume lines, the job title and the job's skill names: never the whole resume, contact details or the scraped job text. The model's output is shown to you, checked, and never sent on.
- **Scraped text is data, not code**: it is HTML-escaped in the dashboard and kept out of the LLM's instructions.
- **Source rules:**
  - robots.txt is read and obeyed;
  - one collection run a day;
  - LinkedIn is off unless you opt in, and never with a login;
  - no proxies, no stealth, no CAPTCHA solving. A block is respected: Unstop answered HTTP 403, so it is disabled, and Naukri's reCAPTCHA stops that site's searches for the run;
  - Google Jobs is read only through the licensed SerpApi;
  - TLS verification is never turned off;
  - news-site drives are labelled as third-party posts, with the company's own page linked when the post gives one.

## Known limits

- **Small evaluation set.** The real-job grades are 100 jobs (75 open) graded by one person. Confidence intervals are wide, and the "Best for me" choice should be re-checked as more grades come in.
- **Dedup and entry-level filters are rules.** Duplicate-pair precision was not measured. Some senior roles still leak into the feed (e.g. "Specialist 3", "2–3 yrs" in the text), and "Business Analyst" passes the technical-role filter.
- **Thin descriptions.** Many portal listings arrive with short or no descriptions, so fit is partly judged on titles. Naukri rate-limits after a few runs.
- **Notices.** 7 of the 13 official pages give no links: JavaScript pages, moved pages, or a 404. Notice labels are partly AI-assisted (see above).
- **News drives.** Some posts on third-party sites give no company link, and some "Apply Now" titles carry little information.
- **Tailoring** is conservative: if your bullets are already strong, the rewrites stay close to them. The grounding check catches added facts and tense inflation, but not every change in meaning, so read the lines before using them.
- **Public-dataset fit scores** are relative ("better than most jobs for you"), not a probability of getting hired.

## Tests

```
python -m pytest -q
```

No test reads your real `data/` files, profile or `.env`: each one builds a temporary project. Packages the machine cannot load (torch, streamlit, FastAPI) make their tests skip, not fail. CI runs the suite twice on GitHub: once with the Windows-like package set, once with FastAPI. It also builds the Docker image.