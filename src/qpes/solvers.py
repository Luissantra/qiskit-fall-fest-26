"""Ground-state solvers.

Classical references (PySCF): HF, FCI (in the active space, always in the
correct particle-number and S_z sector), CCSD, CCSD(T), CASSCF, NEVPT2.

Quantum: VQE with a UCCSD ansatz on top of Hartree-Fock. The ansatz *circuit*
comes from Qiskit Nature (that exact circuit is what goes to hardware), and for
noiseless optimisation we evaluate it with an exact emulator that applies each
excitation exp(-i theta_k G_k) as a sparse matrix exponential. Because every
G_k is a sum of mutually commuting Pauli strings, this is *identical* to the
circuit's statevector (checked in the tests) but supports exact adjoint
gradients, which makes optimisation fast and reliable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from pyscf import cc, fci, mcscf, mrpt
from scipy.optimize import minimize

from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock

from .hamiltonian import ElectronicSetup, build_setup
from .mapping import get_mapper


# ----------------------------------------------------------------------------
# Classical references
# ----------------------------------------------------------------------------

def fci_energy(setup: ElectronicSetup, nroots: int = 1, return_s2: bool = False):
    """Exact diagonalisation in the active space, restricted to (n_alpha, n_beta).

    Note: diagonalising the full qubit Hamiltonian (e.g. NumPyMinimumEigensolver
    without a filter) can return a state with the *wrong number of electrons*;
    here the sector is fixed by construction.
    """
    if setup.num_particles == (1, 1) and nroots == 1 and not return_s2:
        return _fci_two_electron_singlet(setup)
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    solver.max_cycle = 300
    nelec = setup.num_particles
    e, civec = solver.kernel(setup.h1, setup.h2, setup.n_orbitals, nelec,
                             ecore=setup.e_core, nroots=max(nroots, 1))
    if return_s2:
        vec = civec[0] if nroots > 1 else civec
        s2, _ = solver.spin_square(vec, setup.n_orbitals, nelec)
        return (e, s2)
    return e


def _fci_two_electron_singlet(setup: ElectronicSetup) -> float:
    """Exact 2-electron singlet ground state via Lanczos on the n^2 pair space.

    H c = h c + c h^T + sum_rs (pr|qs) c_rs for an (alpha p, beta q) amplitude
    matrix c; the ground state of a 2-electron system is always a singlet.
    Equivalent to FCI, but O(n^4) per iteration instead of the generic code path,
    which matters for large basis-set reference curves (e.g. aug-cc-pVQZ).
    """
    from scipy.sparse.linalg import LinearOperator, eigsh
    n, h1, eri = setup.n_orbitals, setup.h1, setup.h2
    j_pair = np.ascontiguousarray(eri.transpose(0, 2, 1, 3).reshape(n * n, n * n))

    def matvec(x):
        c = x.reshape(n, n)
        return (h1 @ c + c @ h1.T).ravel() + j_pair @ x

    op = LinearOperator((n * n, n * n), matvec=matvec, dtype=float)
    diag = (np.add.outer(np.diag(h1), np.diag(h1)) + np.einsum("ppqq->pq", eri)).ravel()
    v0 = np.zeros(n * n)
    v0[np.argmin(diag)] = 1.0
    w = eigsh(op, k=1, which="SA", v0=v0, tol=1e-12)[0]
    return float(w[0] + setup.e_core)


def ccsd_energies(setup: ElectronicSetup) -> dict:
    """CCSD and CCSD(T) total energies (full space of the SCF), or NaN if not converged."""
    try:
        mycc = cc.CCSD(setup.mf)
        mycc.conv_tol = 1e-10
        mycc.max_cycle = 300
        mycc.kernel()
        out = {"ccsd": float(mycc.e_tot) if mycc.converged else float("nan")}
        out["ccsd_t"] = float(mycc.e_tot + mycc.ccsd_t()) if mycc.converged else float("nan")
        return out
    except Exception:  # noqa: BLE001 - CC may genuinely fail far from equilibrium
        return {"ccsd": float("nan"), "ccsd_t": float("nan")}


def casscf_energies(setup: ElectronicSetup, ncas: int, nelecas: int, nevpt2: bool = True,
                    mo_coeff=None) -> dict:
    """CASSCF(nelecas, ncas) on top of the setup's SCF, optionally with SC-NEVPT2."""
    mc = mcscf.CASSCF(setup.mf, ncas, nelecas)
    mc.conv_tol = 1e-10
    mc.kernel(mo_coeff)
    out = {"casscf": float(mc.e_tot), "casscf_mo": mc.mo_coeff}
    if nevpt2:
        out["nevpt2"] = float(mc.e_tot + mrpt.NEVPT(mc).kernel())
    return out


# ----------------------------------------------------------------------------
# VQE
# ----------------------------------------------------------------------------

@dataclass
class VQEResult:
    energy: float                     # total energy (Ha), incl. e_core
    parameters: np.ndarray
    n_qubits: int
    n_parameters: int
    n_pauli_terms: int
    n_evaluations: int
    converged: bool
    runtime_s: float
    mapping: str
    extra: dict = field(default_factory=dict)


class EvolvedOperatorEmulator:
    """Exact, fast statevector emulation of an EvolvedOperatorAnsatz (e.g. UCCSD).

    State: |psi(theta)> = prod_k exp(-i theta_k G_k) |ref>, with operators applied
    in circuit order. For fermionic excitation generators G^3 = c^2 G, so
    exp(-i t G) = 1 - i sin(c t)/c G + (cos(c t) - 1)/c^2 G^2 (exact, cheap).
    """

    def __init__(self, generators, hamiltonian, reference_state: np.ndarray):
        self.G = [g.to_matrix(sparse=True).tocsr() for g in generators]
        self.G2 = [g @ g for g in self.G]
        self.c = []
        for g, g2 in zip(self.G, self.G2):
            g3 = g2 @ g
            norm_g = sp.linalg.norm(g)
            c2 = sp.linalg.norm(g3) / norm_g  # exact if G^3 = c^2 G, verified below
            if sp.linalg.norm(g3 - c2 * g) > 1e-9 * max(1.0, norm_g):
                raise ValueError("Generator does not satisfy G^3 = c^2 G; use a circuit simulator")
            self.c.append(np.sqrt(c2))
        self.H = hamiltonian.to_matrix(sparse=True).tocsr()
        self.ref = np.asarray(reference_state, dtype=complex)
        self.n_evals = 0

    def _apply(self, k: int, t: float, v: np.ndarray) -> np.ndarray:
        c = self.c[k]
        gv = self.G[k] @ v
        return v - 1j * np.sin(c * t) / c * gv + (np.cos(c * t) - 1) / c**2 * (self.G[k] @ gv)

    def state(self, theta) -> np.ndarray:
        v = self.ref.copy()
        for k, t in enumerate(theta):
            v = self._apply(k, t, v)
        return v

    def energy(self, theta) -> float:
        self.n_evals += 1
        v = self.state(theta)
        return float(np.vdot(v, self.H @ v).real)

    def energy_and_grad(self, theta):
        """Energy and exact gradient via the adjoint (reverse-mode) method."""
        self.n_evals += 1
        theta = np.asarray(theta, dtype=float)
        phi = self.state(theta)
        lam = self.H @ phi
        e = float(np.vdot(phi, lam).real)
        grad = np.empty_like(theta)
        for k in range(len(theta) - 1, -1, -1):
            grad[k] = 2.0 * np.vdot(lam, -1j * (self.G[k] @ phi)).real
            phi = self._apply(k, -theta[k], phi)
            lam = self._apply(k, -theta[k], lam)
        return e, grad


def build_uccsd(setup: ElectronicSetup, mapping: str = "jw", reps: int = 1,
                generalized: bool = False, preserve_spin: bool = True):
    """UCCSD ansatz (with HF initial state), the mapped qubit Hamiltonian and mapper."""
    mapper = get_mapper(setup, mapping)
    qubit_op = mapper.map(setup.fermionic_op())
    hf = HartreeFock(setup.n_orbitals, setup.num_particles, mapper)
    ansatz = UCCSD(setup.n_orbitals, setup.num_particles, mapper, reps=reps,
                   initial_state=hf, generalized=generalized, preserve_spin=preserve_spin)
    return ansatz, qubit_op, hf, mapper


def _reference_vector(hf_circuit) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    return Statevector(hf_circuit).data


def vqe_uccsd(setup: ElectronicSetup, mapping: str = "jw", initial_point=None, reps: int = 1,
              gtol: float = 1e-9, maxiter: int = 2000, restarts: int = 0, seed: int = 7) -> VQEResult:
    """Noiseless VQE-UCCSD with exact gradients (L-BFGS-B).

    ``initial_point`` (e.g. the optimum from the neighbouring geometry) is tried
    together with the HF point (all zeros); the lower energy wins. ``restarts``
    adds randomly perturbed starting points to guard against local minima.
    """
    t0 = time.perf_counter()
    ansatz, qubit_op, hf, _ = build_uccsd(setup, mapping, reps=reps)
    if len(ansatz.operators) != ansatz.num_parameters:
        raise ValueError("Each UCCSD operator must carry exactly one parameter")
    emu = EvolvedOperatorEmulator(ansatz.operators, qubit_op, _reference_vector(hf))
    n = ansatz.num_parameters
    starts = [np.zeros(n)]
    if initial_point is not None and len(initial_point) == n:
        starts.append(np.asarray(initial_point, dtype=float))
    rng = np.random.default_rng(seed)
    starts += [rng.normal(scale=0.1, size=n) for _ in range(restarts)]

    best = None
    for x0 in starts:
        res = minimize(emu.energy_and_grad, x0, jac=True, method="L-BFGS-B",
                       options={"gtol": gtol, "ftol": 1e-15, "maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return VQEResult(
        energy=float(best.fun + setup.e_core), parameters=np.asarray(best.x),
        n_qubits=ansatz.num_qubits, n_parameters=n, n_pauli_terms=len(qubit_op),
        n_evaluations=emu.n_evals, converged=bool(best.success),
        runtime_s=time.perf_counter() - t0, mapping=mapping,
        extra={"state": emu.state(best.x), "circuit": ansatz},
    )


def hf_energy_from_qubits(setup: ElectronicSetup, mapping: str = "jw") -> float:
    """<HF|H|HF> evaluated on qubits; must equal the PySCF RHF energy."""
    from qiskit.quantum_info import Statevector
    _, qubit_op, hf, _ = build_uccsd(setup, mapping)
    return float(Statevector(hf).expectation_value(qubit_op).real + setup.e_core)


def adapt_vqe(setup: ElectronicSetup, mapping: str = "jw", grad_tol: float = 1e-4,
              max_ops: int = 60) -> VQEResult:
    """ADAPT-VQE (Grimsley et al., Nat. Commun. 10, 3007, 2019) with the UCCSD
    excitations as the operator pool.

    At each step the pool operator with the largest energy gradient is appended
    and all parameters are re-optimised. It stops when every pool gradient is below
    ``grad_tol``; the stopping rule never looks at the exact energy.
    """
    from qiskit.circuit.library import EvolvedOperatorAnsatz

    t0 = time.perf_counter()
    ansatz, qubit_op, hf, _ = build_uccsd(setup, mapping)
    pool = list(ansatz.operators)
    pool_emu = EvolvedOperatorEmulator(pool, qubit_op, _reference_vector(hf))
    chosen, theta, history = [], np.zeros(0), []
    n_evals = 0
    while len(chosen) < max_ops:
        emu = EvolvedOperatorEmulator([pool[i] for i in chosen], qubit_op, pool_emu.ref) if chosen else None
        psi = emu.state(theta) if chosen else pool_emu.ref
        hpsi = pool_emu.H @ psi
        grads = np.array([2.0 * np.vdot(hpsi, g @ psi).imag for g in pool_emu.G])
        k = int(np.argmax(np.abs(grads)))
        if abs(grads[k]) < grad_tol:
            break
        chosen.append(k)
        emu = EvolvedOperatorEmulator([pool[i] for i in chosen], qubit_op, pool_emu.ref)
        res = minimize(emu.energy_and_grad, np.append(theta, 0.0), jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 2000})
        theta, n_evals = np.asarray(res.x), n_evals + emu.n_evals
        history.append({"op": k, "max_grad": float(abs(grads[k])), "energy": float(res.fun + setup.e_core)})
    energy = history[-1]["energy"] if history else float(pool_emu.energy([]) + setup.e_core)
    circuit = EvolvedOperatorAnsatz([pool[i] for i in chosen], initial_state=hf) if chosen else hf
    return VQEResult(energy=energy, parameters=theta, n_qubits=qubit_op.num_qubits,  # noqa: E501
                     n_parameters=len(chosen), n_pauli_terms=len(qubit_op), n_evaluations=n_evals,
                     converged=True, runtime_s=time.perf_counter() - t0, mapping=mapping,
                     extra={"history": history, "operators": chosen, "circuit": circuit,
                            "pool_ops": pool, "hf": hf,
                            "state": (EvolvedOperatorEmulator([pool[i] for i in chosen], qubit_op, pool_emu.ref)
                                      .state(theta) if chosen else pool_emu.ref),
                            "pool_size": len(pool)})
