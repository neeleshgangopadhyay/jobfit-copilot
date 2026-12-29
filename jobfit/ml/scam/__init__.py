"""Scam / fake-job detector: is this posting likely fraudulent?

Day 5. Trained on EMSCAD (17,880 real job ads from 2012-2014, 866 fraudulent,
about 4.8%), so the headline metric is PR-AUC, not accuracy: a model that
says "real" every time is 95% accurate and useless.

  redflags.py  readable rules (fee asked, WhatsApp contact, "earn per day"...):
               features for the models AND the reasons shown to you
  data.py      download, clean, duplicate-aware split
  sparse.py    sparse TF-IDF matrix + logistic regression in numpy, PR metrics
  train.py     classical ladder (rules -> TF-IDF LogReg -> GBDT stack)
  deep.py      fine-tuned DistilBERT (Ubuntu/WSL, GPU)
  score.py     flag suspicious postings in your database

Only fields that our own jobs also have are used by the deployed models
(title, location, description, salary, remote): EMSCAD's "has company logo"
or "has screening questions" columns do not exist for a Naukri or Lever job.
"""