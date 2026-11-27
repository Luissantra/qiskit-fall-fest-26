"""Geometry -> electronic-structure problem (PySCF integrals -> Qiskit Nature).

PySCF does the mean-field calculation and produces the active-space integrals;
Qiskit Nature turns them into a second-quantised Hamiltonian that can be mapped
to qubits. Frozen-core / active-space reduction is done *here* (CASCI-style
effective integrals), so every downstream solver sees the same Hamiltonian and
the same constant energy shift ``e_core`` (nuclear repulsion + frozen core).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.problems import ElectronicStructureProblem

from .molecules import Geometry


@dataclass(frozen=True)
class ActiveSpace:
    """Active space of ``n_electrons`` electrons in ``n_orbitals`` spatial orbitals.

    ``None`` for both means "all electrons, all orbitals" (no reduction).
    ``orbitals`` optionally selects explicit (0-based) MO indices.
    """

    n_electrons: int | None = None
    n_orbitals: int | None = None
    orbitals: tuple[int, ...] | None = None

    def key(self) -> dict:
        return {"ne": self.n_electrons, "no": self.n_orbitals, "orbs": self.orbitals}


@dataclass
class ElectronicSetup:
    """Everything a solver needs for one geometry."""

    geometry: Geometry
    basis: str
    active: ActiveSpace
    mol: gto.Mole
    mf: scf.hf.SCF
    h1: np.ndarray            # active-space one-body integrals (MO basis)
    h2: np.ndarray            # active-space two-body integrals, chemists' order (pq|rs)
    e_core: float             # nuclear repulsion + frozen-core energy
    n_orbitals: int
    n_alpha: int
    n_beta: int
    mo_coeff: np.ndarray = field(repr=False, default=None)

    @property
    def num_particles(self) -> tuple[int, int]:
        return (self.n_alpha, self.n_beta)

    @property
    def n_qubits_jw(self) -> int:
        return 2 * self.n_orbitals

    @property
    def e_hf(self) -> float:
        return float(self.mf.e_tot)

    def problem(self) -> ElectronicStructureProblem:
        """Qiskit Nature problem for the active space (electronic part only)."""
        hamiltonian = ElectronicEnergy.from_raw_integrals(self.h1, self.h2)
        hamiltonian.constants["core + nuclear repulsion"] = self.e_core
        prob = ElectronicStructureProblem(hamiltonian)
        prob.num_spatial_orbitals = self.n_orbitals
        prob.num_particles = self.num_particles
        # Reference determinant occupations are needed for Z2 tapering sector selection.
        prob.reference_energy = self.e_hf
        return prob

    def fermionic_op(self):
        """Electronic Hamiltonian as a FermionicOp *without* the constant shift."""
        return ElectronicEnergy.from_raw_integrals(self.h1, self.h2).second_q_op()


def run_scf(geometry: Geometry, basis: str, dm0: np.ndarray | None = None,
            verbose: int = 0) -> tuple[gto.Mole, scf.hf.SCF]:
    """Restricted (open-shell when spin != 0) Hartree-Fock with a stability check."""
    mol = gto.M(atom=geometry.pyscf_atom(), basis=basis, charge=geometry.charge,
                spin=geometry.spin, unit="Angstrom", verbose=verbose)
    mf = scf.RHF(mol) if geometry.spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 200
    mf.kernel(dm0)
    if not mf.converged:  # second-order fallback for difficult stretched geometries
        mf = mf.newton()
        mf.kernel(mf.make_rdm1())
    # Follow internal instabilities so we sit at a true RHF minimum.
    for _ in range(3):
        try:
            mo_new = mf.stability()[0]
        except Exception:  # noqa: BLE001 - Davidson can fail for 1x1 orbital-rotation spaces
            break
        if np.allclose(mo_new, mf.mo_coeff):
            break
        mf.kernel(mf.make_rdm1(mo_new, mf.mo_occ))
    return mol, mf


def build_setup(geometry: Geometry, basis: str = "sto-3g",
                active: ActiveSpace | None = None, dm0: np.ndarray | None = None,
                mo_coeff: np.ndarray | None = None) -> ElectronicSetup:
    """Run RHF and build active-space integrals for ``geometry``.

    ``mo_coeff`` lets the caller supply better orbitals (e.g. CASSCF natural
    orbitals) for the active-space projection; RHF orbitals are used otherwise.
    """
    active = active or ActiveSpace()
    mol, mf = run_scf(geometry, basis, dm0=dm0)
    n_mo = mf.mo_coeff.shape[1]
    ne_tot = mol.nelectron
    ne = ne_tot if active.n_electrons is None else active.n_electrons
    no = n_mo if active.n_orbitals is None else active.n_orbitals
    if (ne_tot - ne) % 2:
        raise ValueError("The number of frozen electrons must be even")
    if no > n_mo:
        raise ValueError(f"Active space has {no} orbitals but the basis only has {n_mo}")

    cas = mcscf.CASCI(mf, no, ne)
    mo = mf.mo_coeff if mo_coeff is None else mo_coeff
    if active.orbitals is not None:
        mo = cas.sort_mo([i + 1 for i in active.orbitals], mo_coeff=mo)  # sort_mo is 1-based
    cas.mo_coeff = mo
    h1, e_core = cas.get_h1eff()
    h2 = ao2mo.restore(1, cas.get_h2eff(), no)
    n_alpha, n_beta = cas.nelecas if isinstance(cas.nelecas, tuple) else (ne // 2, ne // 2)
    return ElectronicSetup(geometry, basis, active, mol, mf, np.asarray(h1), np.asarray(h2),
                           float(e_core), no, int(n_alpha), int(n_beta), mo_coeff=mo)
