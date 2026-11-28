"""Product formulas for H = A + B with A = -J sum ZZ (diagonal) and B = -h sum X.

A product formula is stored as a *schedule*: a list of ("ZZ", tau) / ("X", tau)
factors meaning exp(-i * tau * A) or exp(-i * tau * B), applied left to right
(the first item acts first). Adjacent factors of the same kind are merged, which
is what makes the second-order formula cost the same number of two-qubit gates
as the first-order one.

Each ZZ factor is exact: all ZZ terms commute, and they are split into the
lattice's edge-colour layers only so that each layer is one round of parallel gates.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .models import Lattice

SUZUKI4_P = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))


def _merge(seq):
    out = []
    for kind, tau in seq:
        if abs(tau) < 1e-15:
            continue
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + tau)
        else:
            out.append((kind, tau))
    return out


def step_schedule(order: int, dt: float):
    """One step of size dt of the Lie-Trotter (1), Strang (2) or Suzuki (4) formula."""
    if order == 1:
        return [("ZZ", dt), ("X", dt)]
    if order == 2:
        return [("X", dt / 2), ("ZZ", dt), ("X", dt / 2)]
    if order == 4:
        p = SUZUKI4_P
        seq = []
        for c in (p, p, 1 - 4 * p, p, p):
            seq += step_schedule(2, c * dt)
        return _merge(seq)
    raise ValueError("order must be 1, 2 or 4")


def schedule(order: int, dt: float, steps: int):
    """``steps`` steps of size dt, with neighbouring factors merged."""
    seq = []
    for _ in range(steps):
        seq += step_schedule(order, dt)
    return _merge(seq)


def zz_layers_per_step(order: int) -> int:
    """Number of ZZ factors per step once merged (asymptotically, for many steps)."""
    return {1: 1, 2: 1, 4: 5}[order]


def two_qubit_gates(lat: Lattice, order: int, dt: float, steps: int, per_rzz: int = 2) -> int:
    """Two-qubit gates in the schedule (2 CZ per RZZ on CZ hardware)."""
    n_zz = sum(1 for k, _ in schedule(order, dt, steps) if k == "ZZ")
    return n_zz * len(lat.edges) * per_rzz


def two_qubit_depth(lat: Lattice, order: int, dt: float, steps: int, per_rzz: int = 2) -> int:
    n_zz = sum(1 for k, _ in schedule(order, dt, steps) if k == "ZZ")
    return n_zz * len(lat.layers) * per_rzz


# ---------------------------------------------------------------- circuits
def append_factor(qc: QuantumCircuit, lat: Lattice, kind: str, tau: float, J: float, h: float, qubits=None):
    """Append exp(-i tau A) or exp(-i tau B). RZZ(t) = exp(-i t/2 ZZ), RX(t) = exp(-i t/2 X)."""
    q = list(range(lat.n)) if qubits is None else list(qubits)
    if kind == "ZZ":
        for layer in lat.layers:
            for a, b in layer:
                qc.rzz(-2.0 * J * tau, q[a], q[b])
    elif kind == "X":
        for i in range(lat.n):
            qc.rx(-2.0 * h * tau, q[i])
    else:
        raise ValueError(kind)


def initial_state_circuit(n: int, flips=()) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for i in flips:
        qc.x(i)
    return qc


def trotter_circuit(lat: Lattice, J: float, h: float, order: int, dt: float, steps: int, flips=()) -> QuantumCircuit:
    """|0...0> (with ``flips`` spins flipped), then ``steps`` Trotter steps."""
    qc = initial_state_circuit(lat.n, flips)
    for kind, tau in schedule(order, dt, steps):
        append_factor(qc, lat, kind, tau, J, h)
    return qc


# ---------------------------------------------------------------- fast numpy evolution
def _zz_diagonal(lat: Lattice) -> np.ndarray:
    """sum_<ij> z_i z_j for every basis state (z = +1 for bit 0)."""
    idx = np.arange(2 ** lat.n)
    s = 1 - 2 * ((idx[:, None] >> np.arange(lat.n)) & 1)
    return sum(s[:, a] * s[:, b] for a, b in lat.edges).astype(float)


def apply_x_rotation(psi: np.ndarray, n: int, phi: float) -> np.ndarray:
    """exp(+i phi sum_i X_i) applied to psi (product of single-qubit rotations)."""
    c, s = np.cos(phi), 1j * np.sin(phi)
    t = psi.reshape([2] * n)
    for ax in range(n):  # axis k of the reshaped tensor is qubit n-1-k
        a = np.take(t, 0, axis=ax)
        b = np.take(t, 1, axis=ax)
        t = np.stack([c * a + s * b, s * a + c * b], axis=ax)
    return t.reshape(-1)


class FastTrotter:
    """Statevector evolution of a schedule without building circuits (tested against Qiskit)."""

    def __init__(self, lat: Lattice, J: float, h: float):
        self.lat, self.J, self.h = lat, J, h
        self.zz = _zz_diagonal(lat)

    def apply(self, psi: np.ndarray, seq) -> np.ndarray:
        for kind, tau in seq:
            if kind == "ZZ":  # exp(-i tau (-J ZZ)) = exp(+i J tau zz)
                psi = np.exp(1j * self.J * tau * self.zz) * psi
            else:  # exp(+i h tau X)
                psi = apply_x_rotation(psi, self.lat.n, self.h * tau)
        return psi

    def trajectory(self, psi0: np.ndarray, order: int, dt: float, steps: int):
        """States after 0, 1, ..., steps Trotter steps (each step closed, i.e. unmerged at the ends)."""
        out = [psi0]
        psi = psi0
        one = step_schedule(order, dt)
        for _ in range(steps):
            psi = self.apply(psi, one)
            out.append(psi)
        return out
