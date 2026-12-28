# JobFit Copilot

A local, personal job radar: it collects postings and government recruitment
notices from many portals, removes duplicates and likely scams, scores each
job against your resume with ML / deep learning models, and ranks them by your
own priorities. **It never applies for you**: you review, then apply on the
official page.

> Status: Day 1 of 9 — storage, profile, and the first two sources (Adzuna, Greenhouse).

## Quick start (Windows, cmd)

```
cd C:\Projects\jobfit-copilot
copy config\profile.example.json config\profile.json
copy config\sources.example.json config\sources.json
copy .env.example .env
```

1. Edit `config\profile.json` (keywords, cities, salary, priorities).
2. Save your resume as `data\resume.txt` (or `.pdf` if `pypdf` is installed).
3. Put your free Adzuna keys in `.env` (from https://developer.adzuna.com/).

```
python -m pytest -q
python -m jobfit.collect
```

## Privacy

Everything stays on your machine: `.env`, `config/profile.json` and `data/`
(database, cache, resume) are git-ignored.

## Sources and their terms

Day 1 uses only official public APIs (Adzuna; Greenhouse job boards, read-only).
Portal scrapers added later are opt-in, run at most daily, never log in, and
keep their data local.