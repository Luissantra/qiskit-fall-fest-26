"""Level 3: SQD on the H10 chain (20 qubits), ideal and with Heron-like noise.

For each spacing with a trained LUCJ circuit (scripts/train_lucj_h10.py), the
circuit is sampled with an increasing number of shots, and the Hamiltonian is
diagonalised in the subspace spanned by the samples (configuration recovery,
qiskit-addon-sqd). This gives the 'beyond a single ansatz' comparison: the
LUCJ variational energy is what the ansatz alone reaches, while SQD uses the
same circuit only as a sampler.

Noise: an effective model calibrated on FakeKingston. The routed circuit's
error budget gives a fidelity F. Each shot is an ideal sample with probability
F, otherwise a uniformly random bitstring, and every bit then has a 1 %
readout flip. A full noisy simulation of a 20-qubit, ~1,000-gate circuit is out
of reach on this machine, so this calibrated model takes its place.

Usage: python scripts/run_sqd_h10.py  -> data/sqd_h10.json
"""

import json
from pathlib import Path

import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeKingston

from qpes import build_geometry, build_setup
from qpes.solvers import ccsd_energies
from qpes.sqd import device_fidelity, lucj_circuit, run_sqd_expanded, sample_lucj
import ffsim

ROOT = Path(__file__).resolve().parents[1]
SHOTS = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
READOUT = 0.01


def main():
    backend = FakeKingston()
    out = {"molecule": "H10", "basis": "sto-3g", "n_qubits": 20, "shots": SHOTS, "readout_error": READOUT, "points": []}
    for f in sorted((ROOT / "data" / "lucj").glob("h10_r*.json")):
        d = json.loads(f.read_text())
        s = build_setup(build_geometry("Hchain", n=10, r=d["r"]), "sto-3g")
        norb = s.n_orbitals
        pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(norb)])
        op = ffsim.UCJOpSpinBalanced.from_parameters(np.array(d["params"]), norb=norb, n_reps=d["n_reps"],
                                                     interaction_pairs=pairs, with_final_orbital_rotation=True)
        fid, n2q = device_fidelity(lucj_circuit(s, op), backend)
        cc_ = ccsd_energies(s)
        pt = {"r": d["r"], "fci": d["fci"], "hf": d["hf"], "lucj_vqe": d["energy"], **cc_,
              "fidelity": fid, "n_2q_device": n2q, "ideal": [], "noisy": []}
        for shots in SHOTS:
            for kind, fidel in (("ideal", None), ("noisy", fid)):
                bits = sample_lucj(s, op, shots, seed=shots, fidelity=fidel, readout_error=READOUT if fidel else 0.0)
                res = run_sqd_expanded(s, bits, samples_per_batch=min(shots, 5000), num_batches=3,
                                       max_iterations=8, expand=False, seed=1)
                pt[kind].append({"shots": shots, "energy": res.energy, "dim": res.subspace_dim,
                                 "fci_dim": res.fci_dim, "right_sector": res.frac_right_sector})
                print(f"r={d['r']} {kind:5s} shots={shots:6d} err={1e3 * (res.energy - d['fci']):8.3f} mHa "
                      f"dim={100 * res.subspace_dim / res.fci_dim:5.1f}%", flush=True)
        out["points"].append(pt)
    (ROOT / "data" / "sqd_h10.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
