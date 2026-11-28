"""Small JSON helpers for the cached results in data/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def _clean(x, digits: int):
    if isinstance(x, dict):
        return {str(k): _clean(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist(), digits)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else (float(f"{v:.{digits}g}") if digits else v)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save(name: str, obj, digits: int = 5) -> Path:
    DATA.mkdir(exist_ok=True)
    p = DATA / name
    p.write_text(json.dumps(_clean(obj, digits), separators=(",", ":")))
    print("wrote", p, f"{p.stat().st_size / 1e3:.0f} kB")
    return p


def load(name: str):
    return json.loads((DATA / name).read_text())
