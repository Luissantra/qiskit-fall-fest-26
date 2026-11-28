"""Quantum resource accounting for an ansatz + Hamiltonian."""

from __future__ import annotations

import numpy as np
from qiskit import transpile


def circuit_resources(ansatz, qubit_op, optimization_level: int = 2, seed: int = 11) -> dict:
    """Qubits, parameters, 2-qubit gate count and depth (all-to-all CX/RZ/SX/X basis),
    Pauli terms and the number of qubit-wise-commuting measurement groups."""
    bound = ansatz.assign_parameters(np.random.default_rng(seed).normal(size=ansatz.num_parameters))
    tqc = transpile(bound, basis_gates=["cx", "rz", "sx", "x"],
                    optimization_level=optimization_level, seed_transpiler=seed)
    ops = tqc.count_ops()
    return {
        "n_qubits": int(ansatz.num_qubits),
        "n_parameters": int(ansatz.num_parameters),
        "cx": int(ops.get("cx", 0)),
        "depth": int(tqc.depth()),
        "depth_2q": int(tqc.depth(lambda inst: inst.operation.num_qubits == 2)),
        "n_pauli_terms": int(len(qubit_op)),
        "n_measurement_groups": int(len(qubit_op.group_commuting(qubit_wise=True))),
    }
