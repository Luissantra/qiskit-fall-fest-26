"""Sample-based quantum diagonalisation (SQD) with an LUCJ sampling circuit.

The circuit is a local unitary cluster Jastrow (LUCJ) ansatz whose parameters
come from classical CCSD amplitudes (no variational loop): the quantum computer
only has to *sample* electronic configurations. The Hamiltonian is then
diagonalised classically in the subspace those samples span, with
self-consistent configuration recovery (qiskit-addon-sqd) to repair samples
that noise has pushed into the wrong particle-number sector. The energy is
variational: it is an upper bound to the exact energy for any subspace.

References: Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025);
Motta et al., Chem. Sci. 14, 11213 (2023) for LUCJ.
"""

from __future__ import annotations

from dataclasses import dataclass

import ffsim
import numpy as np
from pyscf import cc
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian

from .hamiltonian import ElectronicSetup


@dataclass
class SQDResult:
    energy: float
    subspace_dim: int
    fci_dim: int
    n_samples: int
    frac_right_sector: float      # sampled bitstrings already in the right (N_a, N_b) sector
    fidelity_model: float | None = None
    n_2q_device: int | None = None


def lucj_operator(setup: ElectronicSetup, n_reps: int = 2) -> ffsim.UCJOpSpinBalanced:
    """LUCJ with linear-chain connectivity, seeded from CCSD t1/t2 amplitudes."""
    mycc = cc.CCSD(setup.mf)
    mycc.conv_tol = 1e-8
    mycc.max_cycle = 300
    mycc.level_shift = 0.2   # damps the amplitude equations far from equilibrium
    mycc.kernel()
    t1, t2 = mycc.t1, mycc.t2
    if not mycc.converged or not np.all(np.isfinite(t2)):  # fall back to MP2 amplitudes
        from pyscf import mp
        t2 = mp.MP2(setup.mf).run().t2
        t1 = np.zeros_like(mycc.t1)
    norb = setup.n_orbitals
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    pairs_ab = [(p, p) for p in range(norb)]  # same-orbital alpha-beta pairs, as on a heavy-hex ladder
    return ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, t1=t1, n_reps=n_reps,
                                                     interaction_pairs=(pairs_aa, pairs_ab))


def lucj_circuit(setup: ElectronicSetup, op) -> QuantumCircuit:
    norb, nelec = setup.n_orbitals, setup.num_particles
    qubits = QuantumRegister(2 * norb, name="q")
    qc = QuantumCircuit(qubits)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qubits)
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), qubits)
    qc.measure_all()
    return qc


def device_fidelity(circuit: QuantumCircuit, backend, seed: int = 7) -> tuple[float, int]:
    """Error-budget estimate of the circuit fidelity on ``backend``: the product of
    (1 - error) over every routed gate and measurement, using the backend's
    calibrated error rates. Returns (fidelity, number of two-qubit gates)."""
    decomposed = ffsim.qiskit.PRE_INIT.run(circuit)
    tqc = transpile(decomposed, backend=backend, optimization_level=3, seed_transpiler=seed)
    target = backend.target
    log_f, n2q = 0.0, 0
    for inst in tqc.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qargs = tuple(tqc.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs) if name in target else None
        err = (props.error or 0.0) if props is not None else 0.0
        log_f += np.log1p(-min(err, 0.5))
        n2q += len(qargs) == 2
    return float(np.exp(log_f)), n2q


def train_lucj(setup: ElectronicSetup, n_reps: int = 2, x0=None, maxiter: int = 40, seed: int = 0):
    """Variationally optimise an LUCJ ansatz (the 'single ansatz' baseline).

    Classical emulation with ffsim, optimised with the linear method. Returns
    (operator, energy, parameters). Seeded from CCSD/MP2 amplitudes unless ``x0``.
    """
    norb, nelec = setup.n_orbitals, setup.num_particles
    pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(norb)])
    mh = ffsim.MolecularHamiltonian(setup.h1, setup.h2, constant=setup.e_core)
    H = ffsim.linear_operator(mh, norb=norb, nelec=nelec)
    ref = ffsim.hartree_fock_state(norb, nelec)

    def make(x):
        return ffsim.UCJOpSpinBalanced.from_parameters(x, norb=norb, n_reps=n_reps, interaction_pairs=pairs,
                                                       with_final_orbital_rotation=True)

    def energy(x):
        v = ffsim.apply_unitary(ref, make(x), norb=norb, nelec=nelec)
        return float(np.vdot(v, H @ v).real)

    def params_to_vec(x):
        return ffsim.apply_unitary(ref, make(x), norb=norb, nelec=nelec)

    starts = []
    if x0 is not None:
        starts.append(np.asarray(x0))
    starts.append(lucj_operator(setup, n_reps=n_reps).to_parameters(interaction_pairs=pairs))
    best = None
    for x in starts:
        # the linear method (Toulouse & Umrigar) converges in tens of iterations
        res = ffsim.optimize.minimize_linear_method(params_to_vec, H, x, maxiter=maxiter)
        if best is None or res.fun < best.fun:
            best = res
    return make(best.x), float(best.fun), best.x


def sample_lucj(setup: ElectronicSetup, op, shots: int, seed: int = 0, fidelity: float | None = None,
                readout_error: float = 0.0) -> np.ndarray:
    """Bitstrings (bool array, shape shots x 2*norb, qiskit ordering b_N..b_0 a_N..a_0).

    Ideal samples come from the exact LUCJ state (ffsim). With ``fidelity`` set,
    an effective global-depolarising model is applied: each shot is an ideal
    sample with probability ``fidelity``, otherwise a uniformly random bitstring
    of any Hamming weight; ``readout_error`` then flips each bit independently.
    """
    norb, nelec = setup.n_orbitals, setup.num_particles
    rng = np.random.default_rng(seed)
    vec = ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nelec), op, norb=norb, nelec=nelec)
    strings = ffsim.sample_state_vector(vec, norb=norb, nelec=nelec, shots=shots, seed=rng)
    bits = np.array([[c == "1" for c in s] for s in strings], dtype=bool)
    if fidelity is not None:
        bad = rng.random(shots) > fidelity
        bits[bad] = rng.random((int(bad.sum()), 2 * norb)) < 0.5
    if readout_error:
        bits ^= rng.random(bits.shape) < readout_error
    return bits


def run_sqd(setup: ElectronicSetup, bits: np.ndarray, samples_per_batch: int = 300, num_batches: int = 4,
            max_iterations: int = 10, seed: int = 0) -> SQDResult:
    norb, (na, nb) = setup.n_orbitals, setup.num_particles
    res = diagonalize_fermionic_hamiltonian(
        setup.h1, setup.h2, bits, samples_per_batch=samples_per_batch, norb=norb, nelec=(na, nb),
        num_batches=num_batches, max_iterations=max_iterations, symmetrize_spin=True, seed=seed)
    a = bits[:, norb:].sum(axis=1)
    b = bits[:, :norb].sum(axis=1)
    from math import comb
    dim = int(np.prod([len(x) for x in (res.sci_state.ci_strs_a, res.sci_state.ci_strs_b)]))
    return SQDResult(energy=float(res.energy + setup.e_core), subspace_dim=dim,
                     fci_dim=comb(norb, na) * comb(norb, nb), n_samples=len(bits),
                     frac_right_sector=float(np.mean((a == na) & (b == nb))))


def _single_excitations(strings: np.ndarray, norb: int) -> np.ndarray:
    """All strings reachable by moving one electron within a spin sector."""
    out = set(int(x) for x in strings)
    for x in strings:
        x = int(x)
        occ = [i for i in range(norb) if x >> i & 1]
        vir = [a for a in range(norb) if not x >> a & 1]
        for i in occ:
            for a in vir:
                out.add(x ^ (1 << i) ^ (1 << a))
    return np.array(sorted(out), dtype=np.int64)


def run_sqd_expanded(setup: ElectronicSetup, bits: np.ndarray, samples_per_batch: int = 1000,
                     num_batches: int = 4, max_iterations: int = 10, expand: bool = True, seed: int = 0) -> SQDResult:
    """SQD with configuration recovery, then (optionally) one classical expansion step:
    the recovered alpha/beta strings are augmented with all their single excitations
    and the Hamiltonian is re-diagonalised in that larger product space. The result
    stays variational."""
    from math import comb
    from qiskit_addon_sqd.fermion import solve_sci
    norb, (na, nb) = setup.n_orbitals, setup.num_particles
    res = diagonalize_fermionic_hamiltonian(
        setup.h1, setup.h2, bits, samples_per_batch=samples_per_batch, norb=norb, nelec=(na, nb),
        num_batches=num_batches, max_iterations=max_iterations, symmetrize_spin=True, seed=seed)
    sa, sb = np.asarray(res.sci_state.ci_strs_a), np.asarray(res.sci_state.ci_strs_b)
    energy = res.energy
    if expand:
        strs = np.union1d(sa, sb) if na == nb else None
        ea = _single_excitations(strs if strs is not None else sa, norb)
        eb = ea if na == nb else _single_excitations(sb, norb)
        r2 = solve_sci((ea, eb), setup.h1, setup.h2, norb, (na, nb), spin_sq=0.0 if na == nb else None)
        if r2.energy < energy:
            energy, sa, sb = r2.energy, ea, eb
    a = bits[:, norb:].sum(axis=1)
    b = bits[:, :norb].sum(axis=1)
    return SQDResult(energy=float(energy + setup.e_core), subspace_dim=int(len(sa) * len(sb)),
                     fci_dim=comb(norb, na) * comb(norb, nb), n_samples=len(bits),
                     frac_right_sector=float(np.mean((a == na) & (b == nb))))
