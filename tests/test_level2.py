"""Tests for resource reduction, ADAPT-VQE, shot estimates and the noisy estimator."""

import numpy as np
import pytest

from qpes import ActiveSpace, CHEMICAL_ACCURACY, build_geometry, build_setup
from qpes.mapping import get_mapper
from qpes.resources import shots_for_accuracy
from qpes.solvers import adapt_vqe, build_uccsd, fci_energy, vqe_uccsd


@pytest.fixture(scope="module")
def lih():
    return build_setup(build_geometry("LiH", r=1.6), "sto-3g", ActiveSpace(2, 5))


@pytest.mark.parametrize("mapping,n_qubits", [("jw", 10), ("parity_2q", 8), ("parity_tapered", 6),
                                              ("jw_tapered", 6)])
def test_mappings_preserve_ground_state(lih, mapping, n_qubits):
    qop = get_mapper(lih, mapping).map(lih.fermionic_op())
    assert qop.num_qubits == n_qubits
    res = vqe_uccsd(lih, mapping)
    assert res.energy == pytest.approx(fci_energy(lih), abs=1e-6)


def test_adapt_reaches_uccsd(lih):
    full = vqe_uccsd(lih, "parity_tapered")
    ad = adapt_vqe(lih, "parity_tapered", grad_tol=1e-5)
    assert ad.energy <= full.energy + 1e-8
    assert len(ad.extra["history"]) >= 1


def test_shots_formula_single_group():
    from qiskit.quantum_info import SparsePauliOp
    op = SparsePauliOp.from_list([("Z", 0.5)])
    plus = np.array([1, 1]) / np.sqrt(2)  # Var(Z) = 1  ->  sd(0.5 Z) = 0.5
    s = shots_for_accuracy(op, plus, 0.01)
    assert s["shots_optimal"] == pytest.approx(0.25 / 1e-4)


@pytest.mark.slow
def test_noisy_estimator_noiseless_is_unbiased():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from qpes.noisy import NoisyEnergyEstimator
    s = build_setup(build_geometry("HeH+", r=0.9), "sto-3g")
    v = vqe_uccsd(s, "jw")
    ansatz, qop, _, _ = build_uccsd(s, "jw")
    est = NoisyEnergyEstimator(FakeKingston(), noiseless=True, seed=3)
    r = est.estimate(ansatz.assign_parameters(v.parameters), qop, shots=20000, trex=False)
    assert abs(r.energy + s.e_core - v.energy) < 4 * r.stderr + 1e-4
    assert r.stderr < 3 * CHEMICAL_ACCURACY
