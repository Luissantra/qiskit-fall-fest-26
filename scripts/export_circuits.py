"""Export the quantum circuits we actually use as layered gate lists for the site.

* HeH+ / STO-3G (level 1): the Qiskit Nature UCCSD ansatz with its Hartree-Fock
  state, at the equilibrium geometry with the optimised angles, as excitation
  blocks and at gate level (CX + single-qubit rotations).
* H10 / STO-3G (level 3): the trained LUCJ sampling circuit (ffsim), at gate
  level: Givens rotations (orbital rotations) and controlled phases
  (diagonal Coulomb evolution), grouped into its blocks.

Usage: python scripts/export_circuits.py  -> data/circuits.json
"""

import json
from pathlib import Path

import ffsim
import numpy as np
from qiskit import transpile

from qpes import build_geometry, build_setup
from qpes.solvers import build_uccsd, vqe_uccsd
from qpes.sqd import lucj_circuit

ROOT = Path(__file__).resolve().parents[1]


def layer(gates: list[dict], n_qubits: int) -> list[dict]:
    """Assign each gate a column (ASAP). A multi-qubit gate blocks every wire it spans;
    a gate never moves before an earlier block boundary."""
    free = [0] * n_qubits
    block_start, cur = 0, None
    for g in gates:
        if g["b"] != cur:
            block_start, cur = max(free), g["b"]
        lo, hi = min(g["q"]), max(g["q"])
        col = max([block_start] + free[lo:hi + 1])
        g["c"] = col
        for q in range(lo, hi + 1):
            free[q] = col + 1
    return gates


def heh_plus() -> dict:
    s = build_setup(build_geometry("HeH+", r=0.7747), "sto-3g")
    ansatz, qop, hf, _ = build_uccsd(s)
    res = vqe_uccsd(s)
    theta = [float(x) for x in res.parameters]
    names = {((0,), (1,)): "single α: σ₀ → σ*₁", ((2,), (3,)): "single β: σ₀ → σ*₁", ((0, 2), (1, 3)): "double: (σ₀)² → (σ*₁)²"}
    # excitation view
    blocks = [{"name": "Hartree-Fock", "desc": "X on the two occupied spin orbitals: |0101⟩, both electrons in σ₀"}]
    gates = [{"n": "x", "q": [0], "b": 0}, {"n": "x", "q": [2], "b": 0}]
    for k, (exc, inst) in enumerate(zip(ansatz.excitation_list, ansatz.decompose().data[2:])):
        support = sorted({i for lbl in inst.operation.operator.paulis.to_labels() for i, c in enumerate(reversed(lbl)) if c != "I"}) \
            if hasattr(inst.operation, "operator") else list(range(4))
        blocks.append({"name": f"θ{k + 1}", "desc": f"exp(−iθ{k + 1}G{k + 1}), {names.get(exc, str(exc))}, θ{k + 1} = {theta[k]:+.4f}"})
        gates.append({"n": "exp", "q": [min(support), max(support)], "b": k + 1, "p": f"θ{k + 1}", "v": theta[k]})
    abstract = {"n_qubits": 4, "wires": ["σ₀ α", "σ*₁ α", "σ₀ β", "σ*₁ β"], "blocks": blocks, "gates": layer(gates, 4)}
    # gate-level view
    bound = ansatz.assign_parameters(theta)
    t = transpile(bound, basis_gates=["cx", "ry", "rz", "h", "x"], optimization_level=1, seed_transpiler=3)
    tg, b = [], 0
    for inst in t.data:
        q = [t.find_bit(x).index for x in inst.qubits]
        g = {"n": inst.operation.name, "q": q, "b": 0}
        if inst.operation.params:
            g["v"] = float(inst.operation.params[0])
        tg.append(g)
    ops = dict(t.count_ops())
    gate_level = {"n_qubits": 4, "wires": abstract["wires"], "blocks": [{"name": "UCCSD, compiled", "desc": ""}],
                  "gates": layer(tg, 4), "counts": {k: int(v) for k, v in ops.items()}, "depth": t.depth()}
    return {"molecule": "HeH+", "basis": "sto-3g", "r": 0.7747, "energy": res.energy, "theta": theta,
            "abstract": abstract, "gate_level": gate_level}


def h10_lucj() -> dict:
    d = json.loads((ROOT / "data" / "lucj" / "h10_r1.00.json").read_text())
    s = build_setup(build_geometry("Hchain", n=10, r=d["r"]), "sto-3g")
    norb = s.n_orbitals
    pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(norb)])
    op = ffsim.UCJOpSpinBalanced.from_parameters(np.array(d["params"]), norb=norb, n_reps=d["n_reps"],
                                                 interaction_pairs=pairs, with_final_orbital_rotation=True)
    qc = lucj_circuit(s, op).decompose()
    label = {"slater_jw": ("HF", "Hartree-Fock state: X on the 5 lowest α and 5 lowest β orbitals"),
             "orb_rot_jw": ("K", "orbital rotation: a network of Givens rotations within each spin"),
             "diag_coulomb_jw": ("J", "diagonal Coulomb evolution: controlled phases between neighbouring orbitals "
                                      "(same spin) and the same orbital (opposite spin)")}
    blocks, gates = [], []
    for inst in qc.data:
        name = inst.operation.name
        if name not in label:
            continue
        b = len(blocks)
        short, desc = label[name]
        blocks.append({"name": short, "desc": desc})
        sub = inst.operation.definition
        for si in sub.data:
            if si.operation.name in ("global_phase", "barrier"):
                continue
            gates.append({"n": si.operation.name, "q": [sub.find_bit(x).index for x in si.qubits], "b": b})
    from collections import Counter
    return {"molecule": "H10", "basis": "sto-3g", "r": d["r"], "n_qubits": 2 * norb,
            "wires": [f"α{i}" for i in range(norb)] + [f"β{i}" for i in range(norb)],
            "blocks": blocks, "gates": layer(gates, 2 * norb), "counts": dict(Counter(g["n"] for g in gates))}


def main():
    out = {"heh_plus": heh_plus(), "h10_lucj": h10_lucj()}
    (ROOT / "data" / "circuits.json").write_text(json.dumps(out, separators=(",", ":")))
    h, l = out["heh_plus"], out["h10_lucj"]
    print("HeH+ gate level:", h["gate_level"]["counts"], "depth", h["gate_level"]["depth"], "columns", 1 + max(g["c"] for g in h["gate_level"]["gates"]))
    print("H10 LUCJ:", l["counts"], "columns", 1 + max(g["c"] for g in l["gates"]), [b["name"] for b in l["blocks"]])


if __name__ == "__main__":
    main()
