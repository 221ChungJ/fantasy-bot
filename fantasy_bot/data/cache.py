"""Timestamped on-disk cache.

The plan is explicit: "Persist raw pulls — don't re-fetch and re-derive every
run; cache with timestamps." Frames are stored as parquet; arbitrary JSON blobs
(Sleeper payloads) as json. A sidecar ``_meta.json`` tracks fetch timestamps so
callers can honour a max-age.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

DEFAULT_CACHE_DIR = Path(os.environ.get("FANTASY_BOT_CACHE", Path.cwd() / "data_cache"))


class Cache:
    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.root / "_meta.json"
        self._meta = self._load_meta()

    def _load_meta(self) -> dict:
        if self._meta_path.exists():
            try:
                return json.loads(self._meta_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_meta(self) -> None:
        self._meta_path.write_text(json.dumps(self._meta, indent=2, default=str))

    def age_seconds(self, key: str) -> Optional[float]:
        ts = self._meta.get(key, {}).get("fetched_at")
        return None if ts is None else time.time() - ts

    def _fresh(self, key: str, max_age: Optional[float]) -> bool:
        age = self.age_seconds(key)
        if age is None:
            return False
        return max_age is None or age <= max_age

    # ---- DataFrame cache ----------------------------------------------
    def frame(self, key: str, loader: Callable[[], pd.DataFrame],
              max_age: Optional[float] = 24 * 3600) -> pd.DataFrame:
        path = self.root / f"{key}.parquet"
        if path.exists() and self._fresh(key, max_age):
            return pd.read_parquet(path)
        df = loader()
        df.to_parquet(path, index=False)
        self._meta[key] = {"fetched_at": time.time(), "rows": len(df), "kind": "frame"}
        self._save_meta()
        return df

    # ---- JSON cache ----------------------------------------------------
    def json(self, key: str, loader: Callable[[], dict | list],
             max_age: Optional[float] = 3600) -> dict | list:
        path = self.root / f"{key}.json"
        if path.exists() and self._fresh(key, max_age):
            return json.loads(path.read_text())
        obj = loader()
        path.write_text(json.dumps(obj))
        self._meta[key] = {"fetched_at": time.time(), "kind": "json"}
        self._save_meta()
        return obj
