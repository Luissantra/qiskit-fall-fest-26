"""SQD pipeline on a small chain: variational, and exact once the subspace is complete."""

import numpy as np

from qpes import build_geometry, build_setup
from qpes.solvers import fci_energy
from qpes.sqd import lucj_operator, run_sqd_expanded, sample_lucj


def test_sqd_h4_variational_and_exact_with_full_coverage():
    s = build_setup(build_geometry("Hchain", n=4, r=1.0), "sto-3g")
    f = fci_energy(s)
    op = lucj_operator(s, n_reps=1)
    bits = sample_lucj(s, op, 2000, seed=1)
    assert bits.shape == (2000, 2 * s.n_orbitals)
    assert np.all(bits[:, s.n_orbitals:].sum(axis=1) == s.n_alpha)  # ideal samples conserve N_alpha
    res = run_sqd_expanded(s, bits, samples_per_batch=500, num_batches=2, max_iterations=3, expand=True, seed=0)
    assert res.energy >= f - 1e-8
    assert abs(res.energy - f) < 1e-6          # H4/STO-3G: 36 determinants, all recovered


def test_noise_model_breaks_particle_number():
    s = build_setup(build_geometry("Hchain", n=4, r=1.0), "sto-3g")
    bits = sample_lucj(s, lucj_operator(s, n_reps=1), 2000, seed=2, fidelity=0.2, readout_error=0.01)
    ok = (bits[:, s.n_orbitals:].sum(axis=1) == s.n_alpha) & (bits[:, :s.n_orbitals].sum(axis=1) == s.n_beta)
    assert 0.2 < ok.mean() < 0.6
