"""Tests against independent reference values (PySCF and Qiskit circuits)."""

import numpy as np
import pytest
from pyscf import fci, gto, scf
from qiskit.quantum_info import Statevector

from qpes import ActiveSpace, build_geometry, build_setup
from qpes.solvers import (EvolvedOperatorEmulator, build_uccsd, fci_energy,
                          hf_energy_from_qubits, vqe_uccsd, _reference_vector)

CHEM_ACC = 1.6e-3


def full_fci(geom, basis):
    mol = gto.M(atom=geom.pyscf_atom(), basis=basis, charge=geom.charge, spin=geom.spin, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    return mf.e_tot, fci.FCI(mf).kernel()[0]


def test_h2_tutorial_values():
    # Values reproduced by the challenge tutorial (H2, 0.735 A, sto-3g).
    s = build_setup(build_geometry("H2", r=0.735), "sto-3g")
    assert s.e_hf == pytest.approx(-1.116998996, abs=1e-6)
    assert fci_energy(s) == pytest.approx(-1.137306036, abs=1e-6)
    assert vqe_uccsd(s).energy == pytest.approx(-1.137306036, abs=1e-8)


@pytest.mark.parametrize("r", [0.5, 0.774, 1.5, 4.0])
@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_heh_plus_matches_pyscf(r, basis):
    g = build_geometry("HeH+", r=r)
    e_hf, e_fci = full_fci(g, basis)
    s = build_setup(g, basis)
    assert s.e_hf == pytest.approx(e_hf, abs=1e-8)
    assert hf_energy_from_qubits(s) == pytest.approx(e_hf, abs=1e-8)
    assert fci_energy(s) == pytest.approx(e_fci, abs=1e-8)
    assert abs(vqe_uccsd(s).energy - e_fci) < CHEM_ACC


def test_fci_is_in_right_particle_sector():
    # Unfiltered diagonalisation of the qubit Hamiltonian is *below* the 2-electron FCI.
    s = build_setup(build_geometry("HeH+", r=0.774), "sto-3g")
    _, qop, _, _ = build_uccsd(s)
    e_all_sectors = np.linalg.eigvalsh(qop.to_matrix()).min() + s.e_core
    e, s2 = fci_energy(s, return_s2=True)
    assert e_all_sectors < e - 0.1
    assert s2 == pytest.approx(0.0, abs=1e-8)


def test_emulator_equals_circuit_statevector():
    s = build_setup(build_geometry("LiH", r=1.6), "sto-3g", ActiveSpace(2, 3))
    ansatz, qop, hf, _ = build_uccsd(s)
    emu = EvolvedOperatorEmulator(ansatz.operators, qop, _reference_vector(hf))
    theta = np.random.default_rng(0).normal(scale=0.3, size=ansatz.num_parameters)
    v_circ = Statevector(ansatz.assign_parameters(theta)).data
    assert abs(np.vdot(v_circ, emu.state(theta))) == pytest.approx(1.0, abs=1e-10)
    # gradient check
    e, g = emu.energy_and_grad(theta)
    h = 1e-6
    fd = [(emu.energy(theta + h * np.eye(len(theta))[k]) - emu.energy(theta - h * np.eye(len(theta))[k])) / (2 * h)
          for k in range(len(theta))]
    assert np.allclose(g, fd, atol=1e-6)


def test_active_space_frozen_core_lih():
    g = build_geometry("LiH", r=1.6)
    s_full = build_setup(g, "sto-3g")
    s_fc = build_setup(g, "sto-3g", ActiveSpace(2, 5))
    assert s_fc.n_qubits_jw == 10 and s_full.n_qubits_jw == 12
    # frozen core costs < 1 mHa for LiH at equilibrium
    assert 0 < fci_energy(s_fc) - fci_energy(s_full) < 1e-3
