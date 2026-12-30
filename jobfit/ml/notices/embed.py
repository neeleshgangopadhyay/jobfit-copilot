"""Frozen MiniLM sentence embeddings for the notice classifier (rung 2).
Needs PyTorch + transformers, so Ubuntu/WSL only.

all-MiniLM-L6-v2 was trained to place sentences with similar meaning close
together, so "Engagement of JRF" and "Junior Research Fellowship" land near
each other even though they share no word: exactly what TF-IDF cannot do
with 200 examples. The encoder is NOT trained here; only the softmax layer
on top is (see model.py for why).
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLM:
    def __init__(self, base: str = BASE, max_len: int = 128) -> None:
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(base)
        self.enc = AutoModel.from_pretrained(base).to(self.dev).eval()
        self.max_len = max_len
        self._cache: dict[str, np.ndarray] = {}     # cross-validation embeds the same texts 15 times

    @torch.no_grad()
    def __call__(self, texts: list[str], batch: int = 64) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            enc = self.tok(part, truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt").to(self.dev)
            hidden = self.enc(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)      # mean pooling
            vec = torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy()
            self._cache.update(zip(part, vec))
        dim = self.enc.config.hidden_size
        return np.array([self._cache[t] for t in texts]).reshape(len(texts), dim)