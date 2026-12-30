"""Personal ranker (Day 6): one feed from every score we have.

  features.py  per-job features in [0, 1]: fit, salary, location, company,
               freshness, scam; entry-level and near-duplicate filters
  model.py     priority-weighted score (works from day one), a model that
               learns from your Save / Skip / Applied marks, NDCG@10
  feedback.py  mark jobs from the last ranking:  python -m jobfit.ml.ranker.feedback save 3 7
  skillgap.py  skills your best matches ask for that your resume lacks
  rank.py      the ranked feed:  python -m jobfit.ml.ranker.rank

Cold start: with no feedback the ranking is your priority sliders
(profile.json "priorities") times the features. As marks come in, a
logistic regression learns how YOU trade fit against salary or location, and
its share of the final score grows with the number of marks.
"""