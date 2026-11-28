"""Hardware-like runs on a noisy simulator of an IBM Heron device (no real hardware).

Error-mitigation ablation: every point is measured raw, with TREX, and with
TREX + ZNE (noise scales 1, 3, 5). Bootstrap error bars come from the shot noise.

* HeH+ / STO-3G, 4 qubits (JW): the potential energy curve at 8 geometries.
* LiH / STO-3G, 6 qubits (frozen core, parity, Z2 tapering, ADAPT-VQE): equilibrium.

The circuit parameters are the noiseless VQE optimum, so these runs isolate the
effect of hardware noise on energy estimation from that of noisy optimisation.

Usage: python scripts/run_noisy.py  -> data/noisy.json
"""

import json
from pathlib import Path

import numpy as np
from qiskit_ibm_runtime.fake_provider import FakeKingston

from qpes import ActiveSpace, build_geometry, build_setup
from qpes.mapping import get_mapper
from qpes.noisy import NoisyEnergyEstimator
from qpes.solvers import adapt_vqe, build_uccsd, fci_energy, vqe_uccsd

ROOT = Path(__file__).resolve().parents[1]
SHOTS = 8000
MODES = {"raw": dict(trex=False, zne_scales=(1,)),
         "trex": dict(trex=True, zne_scales=(1,)),
         "trex_zne": dict(trex=True, zne_scales=(1, 3, 5))}


def run_point(est, setup, circuit, qop, e_ideal):
    out = {"fci": fci_energy(setup), "ideal": e_ideal}
    for name, kw in MODES.items():
        r = est.estimate(circuit, qop, shots=SHOTS, **kw)
        out[name] = {"energy": r.energy + setup.e_core, "stderr": r.stderr,
                     "per_scale": {k: [v[0] + setup.e_core, v[1]] for k, v in r.per_scale.items()},
                     "n_2q": r.n_2q_gates, "shots": r.shots_total}
    return out


def main():
    est = NoisyEnergyEstimator(FakeKingston(), seed=2026)
    out = {"backend": "fake_kingston", "shots_per_group": SHOTS, "heh_plus": [], "lih": None}
    for r in (0.6, 0.75, 0.9, 1.1, 1.4, 1.8, 2.5, 3.5):
        s = build_setup(build_geometry("HeH+", r=r), "sto-3g")
        v = vqe_uccsd(s, "jw")
        ansatz, qop, _, _ = build_uccsd(s, "jw")
        row = run_point(est, s, ansatz.assign_parameters(v.parameters), qop, v.energy)
        row["r"] = r
        out["heh_plus"].append(row)
        print("HeH+", r, {k: round((row[k]["energy"] - row["fci"]) * 1e3, 1) for k in MODES}, flush=True)
    s = build_setup(build_geometry("LiH", r=1.6), "sto-3g", ActiveSpace(2, 5))
    a = adapt_vqe(s, "parity_tapered", grad_tol=1e-2)
    qop = get_mapper(s, "parity_tapered").map(s.fermionic_op())
    row = run_point(est, s, a.extra["circuit"].assign_parameters(a.parameters), qop, a.energy)
    out["lih"] = {"r": 1.6, **row}
    print("LiH", {k: round((row[k]["energy"] - row["fci"]) * 1e3, 1) for k in MODES}, flush=True)
    (ROOT / "data" / "noisy.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
