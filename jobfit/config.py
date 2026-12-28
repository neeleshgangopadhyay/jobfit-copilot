"""Paths and settings in one place, plus a tiny .env reader.

The .env reader exists so nothing needs `python-dotenv` (pip may be blocked).
Format: KEY=value per line; blank lines and lines starting with # are ignored.
Values already set in the real environment win over the file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"          # git-ignored: database, cache, downloads
CONFIG_DIR = PROJECT_ROOT / "config"
DB_PATH = DATA_DIR / "jobfit.sqlite3"
CACHE_DIR = DATA_DIR / "cache"


def load_env(path: Path = PROJECT_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_sources(path: Path = CONFIG_DIR / "sources.json") -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/sources.example.json to config/sources.json."
        )
    return json.loads(path.read_text(encoding="utf-8"))