"""Spectroscopic analysis of 1D potential energy curves."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.constants import physical_constants, c as SPEED_OF_LIGHT, angstrom

from .units import HARTREE_TO_EV

AMU = physical_constants["atomic mass constant"][0]
HARTREE_J = physical_constants["Hartree energy"][0]
#: Isotope masses (u) of the most abundant isotopes.
MASSES = {"H": 1.00782503207, "He": 4.00260325415, "Li": 7.016004, "Be": 9.0121822, "N": 14.0030740048}


def equilibrium(r, e) -> dict:
    """Equilibrium distance, minimum energy and harmonic curvature from a cubic spline."""
    r, e = np.asarray(r, float), np.asarray(e, float)
    spl = CubicSpline(r, e)
    i = int(np.argmin(e))
    lo, hi = r[max(i - 1, 0)], r[min(i + 1, len(r) - 1)]
    res = minimize_scalar(spl, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8})
    return {"r_e": float(res.x), "E_min": float(res.fun), "k_au_per_A2": float(spl(res.x, 2))}


def harmonic_wavenumber(k_ha_per_a2: float, atom_a: str, atom_b: str) -> float:
    """Harmonic vibrational wavenumber omega_e (cm^-1) for a diatomic."""
    mu = MASSES[atom_a] * MASSES[atom_b] / (MASSES[atom_a] + MASSES[atom_b]) * AMU
    k_si = k_ha_per_a2 * HARTREE_J / angstrom**2
    return float(np.sqrt(k_si / mu) / (2 * np.pi * SPEED_OF_LIGHT) / 100.0)


def curve_summary(r, e, e_fragments: float, atoms=("He", "H")) -> dict:
    """r_e, E_min, D_e (Ha and eV, w.r.t. separated fragments) and omega_e."""
    eq = equilibrium(r, e)
    de = e_fragments - eq["E_min"]
    return {**eq, "D_e_Ha": float(de), "D_e_eV": float(de * HARTREE_TO_EV),
            "omega_e_cm": harmonic_wavenumber(eq["k_au_per_A2"], *atoms)}
