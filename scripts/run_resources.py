"""Level 2: how far can the quantum resources be cut at fixed (chemical) accuracy?

For LiH and BeH2 (STO-3G, equilibrium) we stack the reductions one by one:
frozen core -> parity mapping with 2-qubit reduction -> Z2 symmetry tapering ->
ADAPT-VQE instead of full UCCSD. Each row reports qubits, parameters, CX count and
depth (all-to-all, after transpilation), Pauli terms, qubit-wise-commuting
measurement groups, the shots needed for a 1.6 mHa standard error, and the error
against the full-space FCI.

Usage: python scripts/run_resources.py  -> data/resources.json
"""

import json
from pathlib import Path

from qiskit.circuit.library import EvolvedOperatorAnsatz
from qiskit_ibm_runtime.fake_provider import FakeKingston

from qpes import CHEMICAL_ACCURACY, ActiveSpace, build_geometry, build_setup
from qpes.mapping import get_mapper
from qpes.resources import circuit_resources, shots_for_accuracy
from qpes.solvers import adapt_vqe, fci_energy, vqe_uccsd

ROOT = Path(__file__).resolve().parents[1]

SYSTEMS = {
    "LiH": dict(params=dict(r=1.6), frozen=ActiveSpace(2, 5)),
    "BeH2": dict(params=dict(r=1.33, angle=180.0), frozen=ActiveSpace(4, 6)),
}
STEPS = [  # label, frozen core?, mapping, ansatz
    ("Full space, JW, UCCSD", False, "jw", "uccsd"),
    ("+ frozen core", True, "jw", "uccsd"),
    ("+ parity, 2-qubit reduction", True, "parity_2q", "uccsd"),
    ("+ Z2 symmetry tapering", True, "parity_tapered", "uccsd"),
    ("Z2 tapering with JW instead of parity", True, "jw_tapered", "uccsd"),
    ("+ ADAPT-VQE ansatz (gradient < 0.01)", True, "parity_tapered", "adapt"),
]
BACKEND = FakeKingston()  # Heron r2, heavy-hex: stand-in for the device topology


def main():
    out = {}
    for name, cfg in SYSTEMS.items():
        geom = build_geometry(name, **cfg["params"])
        full = build_setup(geom, "sto-3g")
        fc = build_setup(geom, "sto-3g", cfg["frozen"])
        e_exact = fci_energy(full)
        rows = []
        for label, frozen, mapping, ansatz in STEPS:
            s = fc if frozen else full
            res = vqe_uccsd(s, mapping) if ansatz == "uccsd" else adapt_vqe(s, mapping, grad_tol=1e-2)
            mapper = get_mapper(s, mapping)
            qop = mapper.map(s.fermionic_op())
            rc = circuit_resources(res.extra["circuit"], qop, backend=BACKEND)
            shots = shots_for_accuracy(qop, res.extra["state"], CHEMICAL_ACCURACY)
            row = {"step": label, **rc, **shots, "energy": res.energy,
                   "error_vs_active_fci": res.energy - fci_energy(s),
                   "error_vs_full_fci": res.energy - e_exact}
            rows.append(row)
            print(f"{name:5s} {label:30s} q={rc['n_qubits']:2d} p={rc['n_parameters']:3d} "
                  f"cx={rc['cx']:5d} dev2q={rc['device_2q']:5d} groups={rc['n_measurement_groups']:4d} "
                  f"shots={shots['shots_optimal']:.2e} err={row['error_vs_full_fci'] * 1e3:+.3f} mHa",
                  flush=True)
        if name == "BeH2":  # error vs. circuit size along the ADAPT growth (Pareto curve)
            qop = get_mapper(fc, "parity_tapered").map(fc.fermionic_op())
            ad = adapt_vqe(fc, "parity_tapered", grad_tol=1e-5)
            curve = []
            for k, h in enumerate(ad.extra["history"], start=1):
                circ = EvolvedOperatorAnsatz([ad.extra["pool_ops"][i] for i in ad.extra["operators"][:k]],
                                             initial_state=ad.extra["hf"])
                n2q = circuit_resources(circ, qop)["cx"]
                curve.append({"n_ops": k, "cx": n2q, "error_vs_full_fci": h["energy"] - e_exact})
            out_curve = curve
        out[name] = {"params": cfg["params"], "fci_full": e_exact, "hf": full.e_hf, "rows": rows,
                     **({"adapt_curve": out_curve} if name == "BeH2" else {})}
    (ROOT / "data" / "resources.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
