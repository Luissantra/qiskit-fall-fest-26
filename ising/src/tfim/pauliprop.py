"""Heisenberg-picture Pauli propagation with Pauli noise (a classical reference for large circuits).

An observable O = sum_k c_k P_k is pulled back through the circuit gate by gate,
O -> G^dag O G. For a Pauli rotation G = exp(-i theta/2 R):

    G^dag Q G = Q                                   if Q commutes with R
              = cos(theta) Q - i sin(theta) Q R      if Q anticommutes with R

so a term splits in two only when theta is not a multiple of pi/2. In the kicked
Ising circuit every RZZ(-pi/2) is Clifford, so only the RX kicks branch. Pauli
noise is diagonal in this basis: after a noisy gate each term is just multiplied
by its Pauli fidelity, which also damps high-weight terms naturally.

Terms are stored as packed bit arrays (x | z, 64 qubits per word) with real
coefficients; terms below ``eps`` in magnitude are dropped and their total weight
is reported as a truncation-error budget. Finally <0...0| P |0...0> is 1 if P has
no X/Y component and 0 otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PauliSum:
    n: int
    x: np.ndarray  # (M, W) uint64
    z: np.ndarray  # (M, W) uint64
    c: np.ndarray  # (M,) float64
    dropped: float = 0.0  # sum of |c| of every truncated term

    @property
    def words(self):
        return (self.n + 63) // 64

    @classmethod
    def from_terms(cls, n: int, terms):
        """terms: iterable of (coeff, {qubit: 'X'|'Y'|'Z'})."""
        W = (n + 63) // 64
        terms = list(terms)
        x = np.zeros((len(terms), W), np.uint64)
        z = np.zeros((len(terms), W), np.uint64)
        c = np.zeros(len(terms))
        for k, (coef, ops) in enumerate(terms):
            c[k] = coef
            for q, p in ops.items():
                w, b = divmod(q, 64)
                if p in "XY":
                    x[k, w] |= np.uint64(1) << np.uint64(b)
                if p in "ZY":
                    z[k, w] |= np.uint64(1) << np.uint64(b)
        return cls(n, x, z, c)

    def __len__(self):
        return len(self.c)

    def bit(self, arr, q):
        w, b = divmod(q, 64)
        return ((arr[:, w] >> np.uint64(b)) & np.uint64(1)).astype(bool)

    def flip(self, arr, rows, q):
        w, b = divmod(q, 64)
        arr[rows, w] ^= np.uint64(1) << np.uint64(b)

    def weight(self):
        """Number of non-identity sites of every term."""
        tot = np.zeros(len(self.c), dtype=np.int64)
        for w in range(self.words):
            v = self.x[:, w] | self.z[:, w]
            tot += np.bitwise_count(v).astype(np.int64)
        return tot

    def merge(self):
        if len(self.c) == 0:
            return
        key = np.ascontiguousarray(np.concatenate([self.x, self.z], axis=1))
        view = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel()
        _, first, inv = np.unique(view, return_index=True, return_inverse=True)
        c = np.bincount(inv.ravel(), weights=self.c, minlength=len(first))
        self.x, self.z, self.c = self.x[first], self.z[first], c

    def truncate(self, eps: float):
        if eps <= 0:
            return
        keep = np.abs(self.c) >= eps
        self.dropped += float(np.abs(self.c[~keep]).sum())
        self.x, self.z, self.c = self.x[keep], self.z[keep], self.c[keep]

    def _branch(self, rows, sign, s, flips):
        """Append sin-branch copies of ``rows`` with coefficient s*sign and the bits in ``flips`` toggled."""
        nx, nz = self.x[rows].copy(), self.z[rows].copy()
        idx = np.arange(len(rows))
        for arr_name, q in flips:
            self.flip(nx if arr_name == "x" else nz, idx, q)
        self.x = np.concatenate([self.x, nx])
        self.z = np.concatenate([self.z, nz])
        self.c = np.concatenate([self.c, s * sign * self.c[rows]])

    # ---------------------------------------------------------- gates (Heisenberg conjugation)
    def rx(self, q: int, theta: float):
        """O -> RX^dag O RX:  Z -> cos Z + sin Y,  Y -> cos Y - sin Z."""
        hit = np.nonzero(self.bit(self.z, q))[0]
        if len(hit) == 0:
            return
        c, s = np.cos(theta), np.sin(theta)
        sign = np.where(self.bit(self.x, q)[hit], -1.0, 1.0)
        if abs(s) < 1e-15:
            self.c[hit] *= c
            return
        if abs(c) < 1e-15:  # Clifford: no branching
            self.flip(self.x, hit, q)
            self.c[hit] *= s * sign
            return
        self._branch(hit, sign, s, [("x", q)])
        self.c[hit] *= c

    def rzz(self, a: int, b: int, theta: float):
        """O -> RZZ^dag O RZZ:  X_a -> cos X_a - sin Y_a Z_b,  Y_a -> cos Y_a + sin X_a Z_b (and a <-> b)."""
        xa, xb = self.bit(self.x, a), self.bit(self.x, b)
        hit = np.nonzero(xa ^ xb)[0]
        if len(hit) == 0:
            return
        c, s = np.cos(theta), np.sin(theta)
        # the site carrying X/Y: its z bit decides the sign (X -> -, Y -> +)
        za, zb = self.bit(self.z, a)[hit], self.bit(self.z, b)[hit]
        zsite = np.where(xa[hit], za, zb)
        sign = np.where(zsite, 1.0, -1.0)
        if abs(s) < 1e-15:
            self.c[hit] *= c
            return
        if abs(c) < 1e-15:
            self.flip(self.z, hit, a)
            self.flip(self.z, hit, b)
            self.c[hit] *= s * sign
            return
        self._branch(hit, sign, s, [("z", a), ("z", b)])
        self.c[hit] *= c

    # ---------------------------------------------------------- noise (diagonal in the Pauli basis)
    # ``lam`` raises every Pauli fidelity to that power: lam = 3 is the channel applied three
    # times (gate folding), non-integer lam is generator scaling (probabilistic error amplification).
    def depolarize1(self, q: int, p: float, lam: float = 1.0):
        """Single-qubit depolarising with total error probability p: non-identity terms x (1 - 4p/3)."""
        if p <= 0:
            return
        on = self.bit(self.x, q) | self.bit(self.z, q)
        self.c[on] *= (1 - 4 * p / 3) ** lam

    def depolarize2(self, a: int, b: int, p: float, lam: float = 1.0):
        """Two-qubit depolarising with total error probability p: terms acting on (a, b) x (1 - 16p/15)."""
        if p <= 0:
            return
        on = self.bit(self.x, a) | self.bit(self.z, a) | self.bit(self.x, b) | self.bit(self.z, b)
        self.c[on] *= (1 - 16 * p / 15) ** lam

    def pauli_channel1(self, q: int, px: float, py: float, pz: float, lam: float = 1.0):
        """General single-qubit Pauli channel (e.g. Pauli-twirled T1/T2 relaxation)."""
        xq, zq = self.bit(self.x, q), self.bit(self.z, q)
        f = np.ones(len(self.c))
        f[xq & ~zq] = 1 - 2 * (py + pz)   # X
        f[xq & zq] = 1 - 2 * (px + pz)    # Y
        f[~xq & zq] = 1 - 2 * (px + py)   # Z
        self.c *= f ** lam

    def expectation_zero_state(self) -> float:
        """<0...0| O |0...0>: only terms made of I and Z survive."""
        diag = np.all(self.x == 0, axis=1)
        return float(self.c[diag].sum())


# ------------------------------------------------------------------ circuits as layers
@dataclass
class Layer:
    kind: str                  # "rx" or "rzz"
    theta: float
    sites: list                # qubits (rx) or edges (rzz)
    noise1: dict = field(default_factory=dict)   # qubit -> depolarising p (after rx)
    noise2: dict = field(default_factory=dict)   # edge -> depolarising p (after rzz)
    idle: dict = field(default_factory=dict)     # qubit -> (px, py, pz) for qubits idle during the layer
    repeat: int = 1            # noise applied ``repeat`` times (digital folding)


def propagate(obs: PauliSum, layers: list[Layer], eps: float = 1e-5, max_terms: int = 5_000_000,
              noise_scale: float = 1.0) -> PauliSum:
    """Pull ``obs`` back through ``layers`` (given in circuit order, first layer acts first)."""
    O = PauliSum(obs.n, obs.x.copy(), obs.z.copy(), obs.c.copy())
    for L in reversed(layers):
        lam = noise_scale * L.repeat
        # noise acts after the gates, so in the Heisenberg picture it is applied first
        for q, (px, py, pz) in L.idle.items():
            O.pauli_channel1(q, px, py, pz, lam)
        if L.kind == "rx":
            for q, p in L.noise1.items():
                O.depolarize1(q, p, lam)
            start = len(O)
            for q in L.sites:
                O.rx(q, L.theta)
                # no duplicates can appear inside one kick layer, but a term with many Z/Y
                # sites would branch 2^k times: truncate as we go
                if len(O) > 2 * start + 1024:
                    O.truncate(eps)
                    start = len(O)
        elif L.kind == "rzz":
            for e, p in L.noise2.items():
                O.depolarize2(*e, p, lam)
            for a, b in L.sites:
                O.rzz(a, b, L.theta)
        else:
            raise ValueError(L.kind)
        O.merge()
        O.truncate(eps)
        if len(O) > max_terms:
            # keep the largest terms; record what is lost
            order = np.argsort(-np.abs(O.c))
            cut = order[max_terms:]
            O.dropped += float(np.abs(O.c[cut]).sum())
            keep = np.sort(order[:max_terms])
            O.x, O.z, O.c = O.x[keep], O.z[keep], O.c[keep]
    return O
