"""Exact references: full diagonalisation (small N) and Krylov propagation (up to ~22 qubits)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .models import Lattice, tfim_hamiltonian


def basis_state(n: int, flips=()) -> np.ndarray:
    psi = np.zeros(2 ** n, dtype=complex)
    psi[sum(1 << i for i in flips)] = 1.0
    return psi


def hamiltonian_matrix(lat: Lattice, J: float, h: float, sparse: bool = True):
    m = tfim_hamiltonian(lat, J, h).to_matrix(sparse=True)
    return sp.csr_matrix(m) if sparse else m.toarray()


class ExactEvolution:
    """psi(t) = exp(-iHt) psi0 at many times."""

    def __init__(self, lat: Lattice, J: float, h: float):
        self.lat, self.J, self.h = lat, J, h
        self.H = hamiltonian_matrix(lat, J, h)
        self._eig = None
        if lat.n <= 10:
            w, v = np.linalg.eigh(self.H.toarray())
            self._eig = (w, v)

    def states(self, psi0: np.ndarray, times) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        if self._eig is not None:
            w, v = self._eig
            c = v.conj().T @ psi0
            return (v @ (np.exp(-1j * np.outer(w, times)) * c[:, None])).T
        uniform = len(times) > 1 and np.allclose(np.diff(times), times[1] - times[0])
        if uniform:
            return expm_multiply(-1j * self.H, psi0, start=times[0], stop=times[-1], num=len(times), endpoint=True)
        return np.array([expm_multiply(-1j * self.H * t, psi0) for t in times])


# ---------------------------------------------------------------- observables from statevectors
def spins(n: int) -> np.ndarray:
    """s[k, i] = +1 if qubit i of basis state k is 0, else -1."""
    idx = np.arange(2 ** n)
    return (1 - 2 * ((idx[:, None] >> np.arange(n)) & 1)).astype(np.int8)


def z_expectations(states: np.ndarray, n: int, s=None):
    """<Z_i> (T, n) and <Z_i Z_j> (T, n, n) from statevectors (T, 2^n)."""
    s = spins(n) if s is None else s
    p = np.abs(np.atleast_2d(states)) ** 2
    z = p @ s
    zz = np.einsum("tk,ki,kj->tij", p, s, s, optimize=True)
    return z, zz


def bloch_vectors(states: np.ndarray, n: int) -> np.ndarray:
    """Single-site Bloch vectors (<X_i>, <Y_i>, <Z_i>) with shape (T, n, 3)."""
    states = np.atleast_2d(states)
    out = np.zeros((len(states), n, 3))
    for t, psi in enumerate(states):
        tens = psi.reshape([2] * n)
        for i in range(n):
            ax = n - 1 - i
            m = np.moveaxis(tens, ax, 0).reshape(2, -1)
            rho = m @ m.conj().T
            out[t, i] = [2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real]
    return out


def half_chain_entropy(states: np.ndarray, n: int, cut: int | None = None) -> np.ndarray:
    """Von Neumann entropy (bits) of qubits [0, cut) for each state."""
    cut = n // 2 if cut is None else cut
    out = []
    for psi in np.atleast_2d(states):
        m = psi.reshape(2 ** (n - cut), 2 ** cut)  # rows: high qubits, cols: low qubits
        sv = np.linalg.svd(m, compute_uv=False) ** 2
        sv = sv[sv > 1e-14]
        out.append(float(-(sv * np.log2(sv)).sum()))
    return np.array(out)


def connected(z: np.ndarray, zz: np.ndarray) -> np.ndarray:
    """C_ij = <Z_i Z_j> - <Z_i><Z_j>."""
    return zz - z[..., :, None] * z[..., None, :]


def fidelity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.sum(np.conj(a) * b, axis=-1)) ** 2
