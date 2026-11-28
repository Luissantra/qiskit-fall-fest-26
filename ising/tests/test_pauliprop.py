"""Pauli propagation against Qiskit statevectors and an Aer density-matrix simulation with the same noise."""

import numpy as np
import pytest
import rustworkx as rx
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error, pauli_error

from tfim.kicked import backward_lightcone, expectation, kicked_circuit, layers_for, magnetization, pauli_string, z_observable
from tfim.models import from_graph
from tfim.pauliprop import propagate


def small_heavy_hex():
    """A 9-qubit piece of heavy-hex: a 8-ring with one spoke (bipartite, degree <= 3)."""
    g = rx.PyGraph()
    g.add_nodes_from(range(9))
    for i in range(8):
        g.add_edge(i, (i + 1) % 8, None)
    g.add_edge(0, 8, None)
    return from_graph(g, "hh9")


def z_op(n, ops):
    return SparsePauliOp.from_sparse_list([("".join(ops.values()), list(ops.keys()), 1.0)], n)


@pytest.mark.parametrize("th,tj", [(0.3, -np.pi / 2), (0.7, 0.4), (np.pi / 2, -np.pi / 2), (1.1, -0.9)])
def test_noiseless_matches_statevector(th, tj):
    lat = small_heavy_hex()
    steps = 3
    sv = Statevector(kicked_circuit(lat, th, steps, tj))
    for ops in ({4: "Z"}, {0: "Z", 8: "Z"}, {1: "X", 2: "Y", 3: "Z"}):
        ref = sv.expectation_value(z_op(lat.n, ops)).real
        O = propagate(pauli_string(lat.n, ops), layers_for(lat, th, steps, tj), eps=0)
        assert O.expectation_zero_state() == pytest.approx(ref, abs=1e-10)


def test_noisy_matches_aer_density_matrix():
    lat = small_heavy_hex()
    rng = np.random.default_rng(3)
    noise = {"p1": {q: float(rng.uniform(1e-3, 5e-3)) for q in range(lat.n)},
             "p2": {e: float(rng.uniform(5e-3, 2e-2)) for e in lat.edges},
             "idle": {q: tuple(rng.uniform(1e-4, 2e-3, 3)) for q in range(lat.n)}}
    th, steps = 0.6, 3
    for fold in (1, 3):
        qc = QuantumCircuit(lat.n)
        for L in layers_for(lat, th, steps, noise=noise, fold=fold):
            if L.kind == "rx":
                for q in L.sites:
                    qc.rx(L.theta, q)
                    qc.append(depolarizing_error(4 / 3 * noise["p1"][q], 1), [q])
            else:
                for a, b in L.sites:
                    qc.rzz(L.theta, a, b)
                    for _ in range(fold):
                        qc.append(depolarizing_error(16 / 15 * noise["p2"][(a, b)], 2), [a, b])
                for q, (px, py, pz) in L.idle.items():
                    for _ in range(fold):
                        qc.append(pauli_error([("X", px), ("Y", py), ("Z", pz), ("I", 1 - px - py - pz)]), [q])
        obs = {4: "Z"}
        qc.save_expectation_value(z_op(lat.n, obs), range(lat.n))
        ref = AerSimulator(method="density_matrix").run(qc).result().data()["expectation_value"]
        val, dropped, _ = expectation(pauli_string(lat.n, obs), lat, th, steps, noise=noise, eps=0, fold=fold)
        assert val == pytest.approx(ref, abs=1e-9)


def test_noise_scale_equals_folding():
    lat = small_heavy_hex()
    noise = {"p1": {}, "p2": {e: 0.01 for e in lat.edges}, "idle": {}}
    a = expectation(z_observable(lat.n, [3]), lat, 0.5, 3, noise=noise, eps=0, fold=3)[0]
    b = expectation(z_observable(lat.n, [3]), lat, 0.5, 3, noise=noise, eps=0, noise_scale=3)[0]
    assert a == pytest.approx(b, abs=1e-12)


def test_clifford_limits():
    lat = small_heavy_hex()
    # theta_h = 0: nothing happens, every <Z> = 1
    assert expectation(magnetization(lat.n), lat, 0.0, 4)[0] == pytest.approx(1.0)
    # theta_h = pi/2 is Clifford: no branching, a single term survives
    val, dropped, terms = expectation(z_observable(lat.n, [2]), lat, np.pi / 2, 4)
    assert terms == 1 and dropped == 0


def test_truncation_budget_bounds_error():
    lat = small_heavy_hex()
    exact = expectation(z_observable(lat.n, [5]), lat, 0.8, 4, eps=0)[0]
    val, dropped, _ = expectation(z_observable(lat.n, [5]), lat, 0.8, 4, eps=1e-3)
    assert abs(val - exact) <= dropped + 1e-12


def test_lightcone_contains_support():
    lat = small_heavy_hex()
    cones = backward_lightcone(lat, [4], 2)
    O = propagate(pauli_string(lat.n, {4: "Z"}), layers_for(lat, 0.7, 2, 0.3), eps=0)
    support = set()
    for k in range(len(O)):
        for q in range(lat.n):
            if O.bit(O.x, q)[k] or O.bit(O.z, q)[k]:
                support.add(q)
    assert support <= set(cones[-1])


def test_trajectory_matches_single_depth_runs():
    from tfim.kicked import trajectory
    lat = small_heavy_hex()
    tr = trajectory(z_observable(lat.n, [2]), lat, 0.7, 4, eps=0)
    for k in range(5):
        assert tr["value"][k] == pytest.approx(expectation(z_observable(lat.n, [2]), lat, 0.7, k, eps=0)[0], abs=1e-12)


def test_amplified_noise_without_learning_error_is_generator_scaling():
    from tfim.kicked import amplified_noise, expectation
    lat = small_heavy_hex()
    rng = np.random.default_rng(1)
    noise = {"p1": {q: 2e-3 for q in range(lat.n)}, "p2": {e: float(rng.uniform(5e-3, 2e-2)) for e in lat.edges},
             "idle": {q: (1e-4, 1e-4, 5e-4) for q in range(lat.n)}, "readout": {}}
    a = expectation(z_observable(lat.n, [3]), lat, 0.5, 3, noise=amplified_noise(noise, noise, 1.7), eps=0)[0]
    b = expectation(z_observable(lat.n, [3]), lat, 0.5, 3, noise=noise, eps=0, noise_scale=1.7)[0]
    assert a == pytest.approx(b, abs=1e-12)
