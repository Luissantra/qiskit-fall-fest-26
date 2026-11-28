"""Tiny content-addressed result cache (JSON lines, append-only, git-friendly)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CACHE_VERSION = 1


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def make_key(**spec) -> str:
    blob = json.dumps({"v": CACHE_VERSION, **spec}, sort_keys=True, default=_default)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


class ResultCache:
    """Append-only store: one JSON object per line, ``{"key": ..., "spec": ..., "result": ...}``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._mem[rec["key"]] = rec

    def get(self, key: str):
        rec = self._mem.get(key)
        return None if rec is None else rec["result"]

    def put(self, key: str, spec: dict, result: dict) -> None:
        rec = {"key": key, "spec": spec, "result": result}
        self._mem[key] = rec
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=_default) + "\n")

    def records(self):
        return list(self._mem.values())
