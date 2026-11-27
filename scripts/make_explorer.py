"""Helpers for the BeH2 surface data (used by build_site.py).

from_shards() assembles whatever cache shards exist, so the site can be previewed
while the surface is still being computed (build_site.py --partial).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [  # dark-mode categorical steps, fixed order; FCI is the reference
    {"key": "fci", "name": "FCI (exact)", "color": "#338ced"},
    {"key": "vqe_uccsd", "name": "VQE-UCCSD", "color": "#e76624"},
    {"key": "ccsd_t", "name": "CCSD(T)", "color": "#00a888"},
    {"key": "ccsd", "name": "CCSD", "color": "#d28e05"},
    {"key": "hf", "name": "Hartree-Fock", "color": "#9c9c9c"},
]


def from_shards() -> dict:
    rows = []
    for f in sorted((ROOT / "data" / "beh2_surface").glob("*.jsonl")):
        rows += [json.loads(line)["result"] for line in f.read_text().splitlines() if line.strip()]
    R = sorted({row["params"]["r"] for row in rows})
    A = sorted({row["params"]["angle"] for row in rows})
    grid = {m["key"]: np.full((len(A), len(R)), np.nan) for m in METHODS}
    for row in rows:
        i, j = A.index(row["params"]["angle"]), R.index(row["params"]["r"])
        for k in grid:
            grid[k][i, j] = row.get(k, np.nan)
    return {"r": R, "angle": A, "energies": {k: v.tolist() for k, v in grid.items()}}
