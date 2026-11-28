"""Potential-energy scans with caching and warm-started VQE."""

from __future__ import annotations

import numpy as np

from .cache import ResultCache, make_key
from .hamiltonian import ActiveSpace, build_setup
from .molecules import build_geometry
from .solvers import ccsd_energies, fci_energy, vqe_uccsd

METHODS = ("hf", "fci", "vqe_uccsd", "ccsd")


def point(molecule: str, params: dict, basis: str, active: ActiveSpace | None = None,
          methods=("hf", "fci", "vqe_uccsd"), mapping: str = "jw", cache: ResultCache | None = None,
          vqe_initial_point=None, vqe_restarts: int = 0) -> dict:
    """Compute (or load) all requested energies at one geometry."""
    active = active or ActiveSpace()
    geom = build_geometry(molecule, **params)
    spec = {"geom": geom.key(), "basis": basis, "active": active.key(),
            "methods": sorted(methods), "mapping": mapping,
            **({"vqe_restarts": vqe_restarts} if vqe_restarts else {})}
    key = make_key(**spec)
    if cache is not None and (hit := cache.get(key)) is not None:
        return hit

    setup = build_setup(geom, basis, active)
    out = {"params": params, "hf": setup.e_hf, "n_orbitals": setup.n_orbitals,
           "n_qubits_jw": setup.n_qubits_jw, "e_core": setup.e_core}
    if "fci" in methods:
        out["fci"] = float(fci_energy(setup))
    if "ccsd" in methods:
        out.update(ccsd_energies(setup))
    if "vqe_uccsd" in methods:
        r = vqe_uccsd(setup, mapping=mapping, initial_point=vqe_initial_point, restarts=vqe_restarts)
        out.update({"vqe_uccsd": r.energy, "vqe_params": r.parameters.tolist(),
                    "vqe_n_qubits": r.n_qubits, "vqe_n_parameters": r.n_parameters,
                    "vqe_converged": r.converged, "vqe_evals": r.n_evaluations,
                    "vqe_runtime_s": r.runtime_s})
    if cache is not None:
        cache.put(key, spec, out)
    return out


def scan_1d(molecule: str, coord: str, values, basis: str, fixed: dict | None = None,
            active: ActiveSpace | None = None, methods=("hf", "fci", "vqe_uccsd"),
            mapping: str = "jw", cache: ResultCache | None = None, progress: bool = False,
            vqe_restarts: int = 0) -> list[dict]:
    """Scan ``coord`` over ``values``; VQE is warm-started from the previous point."""
    fixed = fixed or {}
    rows, prev = [], None
    for x in values:
        row = point(molecule, {**fixed, coord: float(x)}, basis, active, methods, mapping, cache,
                    vqe_initial_point=prev, vqe_restarts=vqe_restarts)
        prev = row.get("vqe_params")
        rows.append(row)
        if progress:
            print(f"{molecule} {basis} {coord}={x:.3f}  " +
                  "  ".join(f"{m}={row[m]:.8f}" for m in methods if m in row), flush=True)
    return rows
