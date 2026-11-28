"""Independent classical checks for the 127-qubit kicked Ising references.

* MPS (Aer matrix_product_state) at increasing bond dimension against exact Pauli propagation (5 steps)
* Clifford point theta_h = pi/2: stabilizer simulation of the full circuit
* light cone: exact statevector of the qubits that can influence Z_62 after 1 and 2 steps

python scripts/run_checks.py     (~30 min, dominated by the largest bond dimension)
"""

import time
import warnings

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, StabilizerState, Statevector
from qiskit_aer import AerSimulator

from tfim import noisy as nz
from tfim.io import save
from tfim.kicked import backward_lightcone, device_lattice, kicked_circuit, magnetization, trajectory, z_observable
from tfim.models import Lattice

warnings.filterwarnings("ignore")
Q = 62


def zop(n, q):
    return SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], n)


def clifford_circuit(lat, steps):
    """theta_h = pi/2, theta_J = -pi/2 with Clifford gates: RX(pi/2) ~ H S H, RZZ(-pi/2) ~ CX Sdg CX."""
    qc = QuantumCircuit(lat.n)
    for _ in range(steps):
        for q in range(lat.n):
            qc.h(q); qc.s(q); qc.h(q)
        for layer in lat.layers:
            for a, b in layer:
                qc.cx(a, b); qc.sdg(b); qc.cx(a, b)
    return qc


def main():
    b = nz.load_backend("FakeKyiv")
    lat = device_lattice(b)
    out = {"mps": [], "clifford": [], "lightcone": []}
    # Clifford point
    for steps in (1, 5, 20):
        st = StabilizerState(clifford_circuit(lat, steps))
        zs = [st.expectation_value(zop(lat.n, q)).real for q in range(lat.n)]
        pp = trajectory(z_observable(lat.n, [Q]), lat, np.pi / 2, steps, eps=0)["value"][-1]
        ppm = trajectory(magnetization(lat.n), lat, np.pi / 2, steps, eps=0)["value"][-1]
        out["clifford"].append({"steps": steps, "z62_stabilizer": zs[Q], "z62_pauliprop": pp,
                                "mz_stabilizer": float(np.mean(zs)), "mz_pauliprop": ppm})
        print("clifford", out["clifford"][-1], flush=True)
    # light cone, exact statevector
    for th in (0.4, np.pi / 4):
        for steps in (1, 2):
            cone = backward_lightcone(lat, [Q], steps)[-1]
            idx = {q: i for i, q in enumerate(cone)}
            sub_edges = tuple(e for e in lat.edges if e[0] in idx and e[1] in idx)
            layers = tuple(tuple((idx[a], idx[c]) for a, c in L if a in idx and c in idx) for L in lat.layers)
            sub = Lattice(len(cone), tuple((idx[a], idx[c]) for a, c in sub_edges), tuple(l for l in layers if l))
            sv = Statevector(kicked_circuit(sub, th, steps)).expectation_value(zop(sub.n, idx[Q])).real
            pp = trajectory(z_observable(lat.n, [Q]), lat, th, steps, eps=0)["value"][-1]
            out["lightcone"].append({"theta": th, "steps": steps, "qubits": len(cone), "statevector": sv, "pauliprop": pp})
            print("lightcone", out["lightcone"][-1], flush=True)
    # MPS
    for th in (0.4, np.pi / 4):
        exact = trajectory(z_observable(lat.n, [Q]), lat, th, 5, eps=0)["value"][-1]
        for chi in (16, 32, 64, 128):
            qc = kicked_circuit(lat, th, 5)
            qc.save_expectation_value(zop(lat.n, Q), range(lat.n))
            sim = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi,
                               matrix_product_state_truncation_threshold=1e-12)
            t0 = time.time()
            v = sim.run(qc).result().data()["expectation_value"]
            out["mps"].append({"theta": th, "chi": chi, "value": float(v), "exact": exact, "seconds": time.time() - t0})
            print("mps", out["mps"][-1], flush=True)
            save("checks.json", out, digits=10)
    save("checks.json", out, digits=10)


if __name__ == "__main__":
    main()
