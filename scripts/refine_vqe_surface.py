"""Escape local minima of VQE across the surface by propagating parameters along grid lines.

The UCCSD energy landscape has several local minima, so a single warm-started
scan along r can get stuck on a worse branch (seen as abrupt jumps between
neighbouring angles). We sweep every grid line (fixed r, varying angle; then
fixed angle, varying r) forward and backward, Gauss-Seidel style: each point is
re-optimised from its predecessor's current optimum, and the lower energy wins.
Lines are processed in parallel. Because VQE is variational, a lower energy is
always closer to the true ground state, so no exact reference is consulted.
Rounds repeat until nothing improves by more than 1e-7 Ha.

Usage: python scripts/refine_vqe_surface.py  (updates data/beh2_surface.json)
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from qpes.hamiltonian import ActiveSpace, build_setup  # noqa: E402
from qpes.molecules import build_geometry  # noqa: E402
from qpes.solvers import EvolvedOperatorEmulator, _reference_vector, build_uccsd, vqe_uccsd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ActiveSpace(4, 6)


def load_params():
    params = {}
    for f in (ROOT / "data" / "beh2_surface").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            res = json.loads(line)["result"]
            params[(res["params"]["angle"], res["params"]["r"])] = (res["vqe_uccsd"], np.array(res["vqe_params"]))
    return params


def _emulator(setup):
    ansatz, qop, hf, _ = build_uccsd(setup)
    return EvolvedOperatorEmulator(ansatz.operators, qop, _reference_vector(hf))


def sweep_line(task):
    """Forward + backward Gauss-Seidel sweep along one line of the grid."""
    keys, current = task  # keys: [(angle, r), ...] in line order; current: {key: (E, params)}
    setups = {k: build_setup(build_geometry("BeH2", r=k[1], angle=k[0]), "sto-3g", ACTIVE) for k in keys}
    improved = {}
    for order in (keys, keys[::-1]):
        for prev, key in zip(order[:-1], order[1:]):
            e_own, _ = improved.get(key, current[key])
            x0 = improved.get(prev, current[prev])[1]
            s = setups[key]
            # cheap screen: optimise only if the neighbour's optimum, unrelaxed, is already lower
            if _emulator(s).energy(x0) + s.e_core >= e_own:
                continue
            res = vqe_uccsd(s, initial_point=x0)
            if res.energy < e_own - 1e-7:
                improved[key] = (res.energy, res.parameters)
    return improved


def main():
    data = json.loads((ROOT / "data" / "beh2_surface.json").read_text())
    A, R = data["angle"], data["r"]
    state = load_params()
    refined_path = ROOT / "data" / "beh2_vqe_refined.json"
    if refined_path.exists():  # resume
        for k, (e, p) in json.loads(refined_path.read_text()).items():
            a, r = map(float, k.split("|"))
            state[(a, r)] = (e, np.array(p))
    lines = [[(a, r) for a in A] for r in R] + [[(a, r) for r in R] for a in A]
    with Pool(int(os.environ.get("NPROC", os.cpu_count() or 1))) as pool:
        for rnd in range(1, 9):
            n_improved = 0
            for half in (lines[:len(R)], lines[len(R):]):  # angle lines, then r lines
                tasks = [(line, {k: state[k] for k in line}) for line in half]
                for upd in pool.imap_unordered(sweep_line, tasks):
                    for k, v in upd.items():
                        if v[0] < state[k][0] - 1e-7:
                            state[k] = v
                            n_improved += 1
            refined_path.write_text(json.dumps({f"{a}|{r}": (e, p.tolist()) for (a, r), (e, p) in state.items()}))
            print(f"round {rnd}: {n_improved} points improved", flush=True)
            if n_improved == 0:
                break
    grid = [[state[(a, r)][0] for r in R] for a in A]
    data["energies"]["vqe_uccsd_scan"] = data["energies"]["vqe_uccsd"]
    data["energies"]["vqe_uccsd"] = grid
    (ROOT / "data" / "beh2_surface.json").write_text(json.dumps(data))
    fci = np.array(data["energies"]["fci"])
    err = (np.array(grid) - fci) * 627.5094740631
    print(f"refined: max error {err.max():.2f} kcal/mol, {np.mean(err <= 1) * 100:.0f}% within 1 kcal/mol")


if __name__ == "__main__":
    main()
