"""Parametrised molecular geometries.

Every geometry is a pure function of a small set of named coordinates
(bond lengths in Angstrom, angles in degrees) so that scans, caching and
the 3D viewer all share one definition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Geometry:
    """A molecular geometry with its charge and spin (2S = n_alpha - n_beta)."""

    name: str
    atoms: tuple[tuple[str, tuple[float, float, float]], ...]
    charge: int = 0
    spin: int = 0
    params: dict = field(default_factory=dict, compare=False, hash=False)

    def pyscf_atom(self) -> str:
        return "; ".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in self.atoms)

    def xyz(self, comment: str = "") -> str:
        """XYZ file content (used by the 3D molecule viewer)."""
        lines = [str(len(self.atoms)), comment or self.name]
        lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in self.atoms]
        return "\n".join(lines)

    def key(self) -> dict:
        return {"name": self.name, "atom": self.pyscf_atom(), "charge": self.charge, "spin": self.spin}


def _diatomic(a: str, b: str, charge: int = 0, spin: int = 0) -> Callable[..., Geometry]:
    def build(r: float) -> Geometry:
        return Geometry(f"{a}{b}", ((a, (0.0, 0.0, 0.0)), (b, (0.0, 0.0, float(r)))),
                        charge, spin, {"r": float(r)})
    return build


def heh_plus(r: float) -> Geometry:
    """HeH+ with the He-H distance ``r`` (Angstrom)."""
    g = _diatomic("He", "H", charge=1)(r)
    return Geometry("HeH+", g.atoms, 1, 0, g.params)


def triatomic_xh2(center: str, r1: float, r2: float | None = None, angle: float = 180.0,
                  name: str | None = None) -> Geometry:
    """Symmetric/asymmetric X-H2 molecule: X at origin, H atoms in the xz plane.

    ``angle`` is the H-X-H angle in degrees; the bisector lies on the z axis.
    """
    r2 = r1 if r2 is None else r2
    half = np.deg2rad(angle) / 2.0
    h1 = (r1 * np.sin(half), 0.0, r1 * np.cos(half))
    h2 = (-r2 * np.sin(half), 0.0, r2 * np.cos(half))
    atoms = ((center, (0.0, 0.0, 0.0)), ("H", tuple(map(float, h1))), ("H", tuple(map(float, h2))))
    return Geometry(name or f"{center}H2", atoms, 0, 0,
                    {"r1": float(r1), "r2": float(r2), "angle": float(angle)})


def beh2(r: float, angle: float = 180.0) -> Geometry:
    """BeH2 with both Be-H bonds equal to ``r`` and H-Be-H angle ``angle`` (degrees)."""
    g = triatomic_xh2("Be", r, r, angle, name="BeH2")
    return Geometry("BeH2", g.atoms, 0, 0, {"r": float(r), "angle": float(angle)})


def h2o(r1: float, r2: float | None = None, angle: float = 104.5) -> Geometry:
    """H2O with O-H distances ``r1``, ``r2`` and H-O-H angle (degrees)."""
    return triatomic_xh2("O", r1, r2, angle, name="H2O")


def h_chain(n: int, r: float) -> Geometry:
    """Linear, equally spaced H_n chain (spacing ``r``); spin chosen for parity of n."""
    atoms = tuple(("H", (0.0, 0.0, float(i * r))) for i in range(n))
    return Geometry(f"H{n}", atoms, 0, n % 2, {"n": n, "r": float(r)})


GEOMETRIES: dict[str, Callable[..., Geometry]] = {
    "H2": _diatomic("H", "H"),
    "HeH+": heh_plus,
    "LiH": _diatomic("Li", "H"),
    "N2": _diatomic("N", "N"),
    "BeH2": beh2,
    "H2O": h2o,
    "Hchain": h_chain,
}


def build_geometry(name: str, **params) -> Geometry:
    try:
        return GEOMETRIES[name](**params)
    except KeyError as exc:
        raise ValueError(f"Unknown molecule {name!r}; known: {sorted(GEOMETRIES)}") from exc
