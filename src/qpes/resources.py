"""Quantum resource accounting for an ansatz + Hamiltonian."""

from __future__ import annotations

import numpy as np
from qiskit import transpile


def circuit_resources(ansatz, qubit_op, optimization_level: int = 2, seed: int = 11, backend=None) -> dict:
    """Qubits, parameters, 2-qubit gate count and depth (all-to-all CX/RZ/SX/X basis),
    Pauli terms and the number of qubit-wise-commuting measurement groups."""
    bound = ansatz.assign_parameters(np.random.default_rng(seed).normal(size=ansatz.num_parameters))
    tqc = transpile(bound, basis_gates=["cx", "rz", "sx", "x"],
                    optimization_level=optimization_level, seed_transpiler=seed)
    ops = tqc.count_ops()
    extra = {}
    if backend is not None:  # routed onto the real device topology (e.g. heavy-hex)
        dev = transpile(bound.decompose(reps=4), backend=backend, optimization_level=3, seed_transpiler=seed)
        extra = {"device_2q": int(sum(1 for i in dev.data if i.operation.num_qubits == 2)),
                 "device_depth_2q": int(dev.depth(lambda inst: inst.operation.num_qubits == 2))}
    return {**extra,
        "n_qubits": int(ansatz.num_qubits),
        "n_parameters": int(ansatz.num_parameters),
        "cx": int(ops.get("cx", 0)),
        "depth": int(tqc.depth()),
        "depth_2q": int(tqc.depth(lambda inst: inst.operation.num_qubits == 2)),
        "n_pauli_terms": int(len(qubit_op)),
        "n_measurement_groups": int(len(qubit_op.group_commuting(qubit_wise=True))),
    }


def shots_for_accuracy(qubit_op, state: np.ndarray, epsilon: float, groups=None) -> dict:
    """Shots needed so the energy estimator's standard error equals ``epsilon``.

    Each qubit-wise commuting group g is measured in one basis; its estimator has
    variance Var_g / N_g with Var_g = <A_g^2> - <A_g>^2, A_g = sum of the group's
    terms. With the optimal allocation N_g ~ sqrt(Var_g), the total is
    N = (sum_g sqrt(Var_g))^2 / epsilon^2 (and sum_g Var_g * G / epsilon^2 if the
    shots are split uniformly). ``state`` is the exact (ideal) ground state.
    """
    groups = groups if groups is not None else qubit_op.group_commuting(qubit_wise=True)
    sds = []
    for g in groups:
        m = g.to_matrix(sparse=True)
        av = m @ state
        mean = np.vdot(state, av).real
        var = max(np.vdot(av, av).real - mean**2, 0.0)
        sds.append(np.sqrt(var))
    sds = np.array(sds)
    return {
        "shots_optimal": float(sds.sum() ** 2 / epsilon**2),
        "shots_uniform": float(len(sds) * (sds**2).sum() / epsilon**2),
        "n_groups": len(sds),
    }
