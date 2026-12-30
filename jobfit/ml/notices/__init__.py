"""Notice classifier (Day 5b): what kind of recruitment notice is this?

DRDO, IIT, IISc, CSIR and ISRO pages mix real openings with results,
corrigenda and posts for retired officers. The watcher (sources/notices.py)
keeps every link; this package sorts them so the dashboard can show only
what a student can apply to, by deadline.

  labels.py    the 6 classes, the hand-written rules (rung 0) and the
               keyboard labelling tool:  python -m jobfit.ml.notices.labels
  model.py     text, TF-IDF + softmax regression in numpy, cross-validation
  train.py     compare rules vs TF-IDF (vs frozen MiniLM in Ubuntu):
               python -m jobfit.ml.notices.train
  embed.py     MiniLM sentence embeddings (PyTorch; Ubuntu/WSL only)
  classify.py  label every stored notice, list the open ones for you:
               python -m jobfit.ml.notices.classify

Only ~200 labelled titles exist, so the deep model is a FROZEN sentence
encoder + a linear layer, not a fine-tuned transformer: fine-tuning 22M
weights on 200 examples mostly memorises them.
"""