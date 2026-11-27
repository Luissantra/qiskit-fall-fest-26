"""Level 2: BeH2 2D potential energy surface E(r, angle), symmetric stretch x bend.

STO-3G, frozen Be 1s (4 electrons in 6 orbitals, 12 qubits with JW). Layers:
HF, CCSD, CCSD(T), VQE-UCCSD (noiseless) and FCI.

The UCCSD energy landscape has local minima: a plain warm-started scan got stuck
on a branch up to 18 mHa too high at stretched geometries. Each VQE point is
therefore optimised from the HF point, the neighbour's optimum and 4 random
starts, and the lowest energy is kept. Because VQE is variational, lower is
always closer to the true ground state, so no exact reference is consulted. Angles run in parallel
processes; each process writes its own cache shard under data/beh2_surface/.

Usage: python scripts/run_beh2_surface.py [--quick]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from qpes.cache import ResultCache  # noqa: E402
from qpes.hamiltonian import ActiveSpace  # noqa: E402
from qpes.scan import scan_1d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHARDS = ROOT / "data" / "beh2_surface"
QUICK = "--quick" in sys.argv
R = np.round(np.linspace(0.95, 3.4, 12 if QUICK else 36), 4)
ANGLES = np.round(np.linspace(70.0, 180.0, 6 if QUICK else 23), 3)
ACTIVE = ActiveSpace(4, 6)
METHODS = ("hf", "fci", "vqe_uccsd", "ccsd")
RESTARTS = 4


def run_angle(angle: float) -> list[dict]:
    cache = ResultCache(SHARDS / f"angle_{angle:07.3f}.jsonl")
    return scan_1d("BeH2", "r", R, "sto-3g", fixed={"angle": float(angle)}, active=ACTIVE,
                   methods=METHODS, cache=cache, vqe_restarts=RESTARTS)


def main():
    SHARDS.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("NPROC", os.cpu_count() or 1))) as pool:
        per_angle = pool.map(run_angle, ANGLES)
    grid = {m: np.full((len(ANGLES), len(R)), np.nan) for m in ("hf", "fci", "vqe_uccsd", "ccsd", "ccsd_t")}
    for i, rows in enumerate(per_angle):
        for j, row in enumerate(rows):
            for m in grid:
                grid[m][i, j] = row.get(m, np.nan)
    out = {"molecule": "BeH2", "basis": "sto-3g", "active": [4, 6], "r": R.tolist(),
           "angle": ANGLES.tolist(), "energies": {m: v.tolist() for m, v in grid.items()}}
    name = "beh2_surface_quick.json" if QUICK else "beh2_surface.json"
    (ROOT / "data" / name).write_text(json.dumps(out))
    err = np.abs(grid["vqe_uccsd"] - grid["fci"])
    print(f"wrote {name}: {grid['fci'].size} points, max |VQE-FCI| = {np.nanmax(err) * 1e3:.2f} mHa")


if __name__ == "__main__":
    main()
