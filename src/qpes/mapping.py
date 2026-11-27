"""Fermion -> qubit mappings, including symmetry tapering."""

from __future__ import annotations

from qiskit_nature.second_q.mappers import (BravyiKitaevMapper, JordanWignerMapper,
                                            ParityMapper, QubitMapper)

from .hamiltonian import ElectronicSetup

MAPPINGS = ("jw", "bk", "parity", "parity_2q", "jw_tapered", "parity_tapered")


def get_mapper(setup: ElectronicSetup, name: str = "jw") -> QubitMapper:
    """Return a mapper for ``setup``.

    * ``jw`` / ``bk`` / ``parity``: plain mappings, 2 * n_orbitals qubits.
    * ``parity_2q``: parity with the two-qubit reduction (particle-number parity of
      each spin sector), 2 * n_orbitals - 2 qubits.
    * ``*_tapered``: additionally remove every Z2 symmetry found in the qubit
      Hamiltonian (spatial point-group symmetries), with the sector fixed by the
      Hartree-Fock reference.
    """
    if name == "jw":
        return JordanWignerMapper()
    if name == "bk":
        return BravyiKitaevMapper()
    if name == "parity":
        return ParityMapper()
    if name == "parity_2q":
        return ParityMapper(num_particles=setup.num_particles)
    if name == "jw_tapered":
        return setup.problem().get_tapered_mapper(JordanWignerMapper())
    if name == "parity_tapered":
        return setup.problem().get_tapered_mapper(ParityMapper(num_particles=setup.num_particles))
    raise ValueError(f"Unknown mapping {name!r}; choose from {MAPPINGS}")
