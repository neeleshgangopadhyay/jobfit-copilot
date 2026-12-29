"""Fit scorer: how well does a resume match a job description?

Day 3 builds the classical ladder (each rung must beat the one below it):
  rung 0  TF-IDF cosine + a threshold        (no learning: the baseline)
  rung 1  logistic regression on shared-word weights + hand-made features
  rung 2  gradient-boosted trees on hand-made features, explained with
          Shapley values
All in plain numpy (npml.py): Windows Application Control on this laptop
blocks newly installed compiled packages (xgboost, scikit-learn, scipy).
Day 4 adds the deep-learning rungs (bi-encoder, cross-encoder).
"""