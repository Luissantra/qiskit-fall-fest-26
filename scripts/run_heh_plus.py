"""Level 1: HeH+ potential energy curve.

HF, VQE-UCCSD (noiseless, exact gradients) and FCI along the He-H distance, in
increasingly large basis sets, plus an FCI/aug-cc-pVQZ curve as the
near-exact (non-relativistic, Born-Oppenheimer) reference.

Usage:  python scripts/run_heh_plus.py   (results cached in data/heh_plus.jsonl)
"""

import json
from pathlib import Path

import numpy as np

from qpes.analysis import curve_summary
from qpes.cache import ResultCache
from qpes.hamiltonian import ActiveSpace
from qpes.scan import scan_1d

ROOT = Path(__file__).resolve().parents[1]
R_GRID = np.round(np.concatenate([
    np.arange(0.45, 1.20, 0.025), np.arange(1.20, 3.0, 0.1), [3.0, 3.5, 4.0, 5.0, 6.0, 8.0],
]), 4)
R_INF = 50.0  # He + H+ limit, same basis, no BSSE issue at this distance

VQE = ("hf", "fci", "vqe_uccsd")
REF = ("hf", "fci")
STUDIES = {  # label -> (basis, active space, methods)
    "sto-3g": ("sto-3g", None, VQE),
    "6-31g": ("6-31g", None, VQE),
    # 2 electrons in the 6 lowest RHF orbitals of cc-pVDZ: 12 qubits instead of 20
    "cc-pvdz/cas(2,6)": ("cc-pvdz", ActiveSpace(2, 6), VQE),
    "cc-pvdz": ("cc-pvdz", None, REF),
    "cc-pvtz": ("cc-pvtz", None, REF),
    "aug-cc-pvqz": ("aug-cc-pvqz", None, REF),
}


def main():
    cache = ResultCache(ROOT / "data" / "heh_plus.jsonl")
    out = {"molecule": "HeH+", "coordinate": "r (Angstrom)", "r_inf": R_INF, "curves": {}}
    for label, (basis, active, methods) in STUDIES.items():
        kw = dict(active=active, methods=methods, cache=cache)
        rows = scan_1d("HeH+", "r", R_GRID, basis, progress=True, **kw)
        inf = scan_1d("HeH+", "r", [R_INF], basis, **kw)[0]
        curve = {"basis": basis, "active": None if active is None else [active.n_electrons, active.n_orbitals],
                 "r": [row["params"]["r"] for row in rows],
                 "n_qubits_jw": rows[0]["n_qubits_jw"], "limit": {m: inf[m] for m in methods}}
        for m in methods:
            curve[m] = [row[m] for row in rows]
            curve.setdefault("summary", {})[m] = curve_summary(curve["r"], curve[m], inf[m])
        if "vqe_uccsd" in methods:
            err = np.abs(np.array(curve["vqe_uccsd"]) - np.array(curve["fci"]))
            curve["vqe_max_abs_error"] = float(err.max())
            curve["vqe_n_parameters"] = rows[0]["vqe_n_parameters"]
        out["curves"][label] = curve
        s = curve["summary"]["fci"]
        print(f"[{label}] FCI r_e={s['r_e']:.4f} A  D_e={s['D_e_eV']:.4f} eV  "
              f"w_e={s['omega_e_cm']:.0f} cm-1", flush=True)
    path = ROOT / "data" / "heh_plus_pes.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
