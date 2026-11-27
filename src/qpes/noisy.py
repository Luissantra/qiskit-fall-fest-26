"""Hardware-like evaluation of an ansatz energy on a noisy simulator.

The circuit is transpiled for a real IBM device layout (a fake backend with that
device's calibrated noise), and the energy is *measured* the way it would be on
hardware: one circuit per qubit-wise-commuting Pauli group, finite shots,
expectation values from bitstring counts. Two error-mitigation techniques can
be layered on top and switched on and off independently, so each one's
contribution can be measured on its own:

* TREX, twirled readout error extinction (van den Berg et al., PRA 105, 032620,
  2022). Random X gates before measurement, undone classically, turn readout
  noise into a pure rescaling of each Pauli expectation. The rescaling factor is
  calibrated with the same twirl on |0...0>.
* ZNE, zero-noise extrapolation with local folding of every 2-qubit gate
  (G -> G (G^dag G)^k, noise scale 1 + 2k) and extrapolation to zero noise.

Shot noise is propagated with the bootstrap, so every energy comes with an error bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator


@dataclass
class NoisyResult:
    energy: float          # electronic energy estimate (Ha), without e_core
    stderr: float          # bootstrap standard error (Ha)
    per_scale: dict        # noise scale -> (energy, stderr)
    n_2q_gates: int
    shots_total: int
    layout: list


def _measure_basis(group: SparsePauliOp) -> str:
    """Common measurement basis (X/Y/Z or I per qubit) of a QWC group, little-endian label."""
    n = group.num_qubits
    basis = ["I"] * n
    for label in group.paulis.to_labels():
        for q, ch in enumerate(reversed(label)):
            if ch != "I":
                basis[q] = ch
    return "".join(basis)


def _fold_2q(circ: QuantumCircuit, scale: int) -> QuantumCircuit:
    """Local folding of every 2-qubit gate; ``scale`` must be odd (1, 3, 5, ...)."""
    if scale == 1:
        return circ
    k = (scale - 1) // 2
    out = circ.copy_empty_like()
    for inst in circ.data:
        out.append(inst)
        if inst.operation.num_qubits == 2 and inst.operation.name not in ("barrier", "measure"):
            inv = inst.operation.inverse()
            for _ in range(k):
                out.append(inv, inst.qubits, inst.clbits)
                out.append(inst.operation, inst.qubits, inst.clbits)
    return out


class NoisyEnergyEstimator:
    def __init__(self, backend, seed: int = 1234, optimization_level: int = 3, noiseless: bool = False):
        self.backend = backend
        self.sim = AerSimulator(seed_simulator=seed) if noiseless else \
            AerSimulator.from_backend(backend, seed_simulator=seed)
        self.rng = np.random.default_rng(seed)
        self.opt = optimization_level
        self.seed = seed

    def _transpile(self, circuits, layout=None):
        return transpile(circuits, backend=self.backend, optimization_level=self.opt,
                         seed_transpiler=self.seed, initial_layout=layout)

    def estimate(self, state_circuit: QuantumCircuit, qubit_op: SparsePauliOp, shots: int = 4000,
                 trex: bool = True, zne_scales=(1,), n_twirls: int = 8, n_boot: int = 200) -> NoisyResult:
        n = qubit_op.num_qubits
        groups = qubit_op.group_commuting(qubit_wise=True)
        # transpile the state preparation once, then reuse its layout for every basis
        base = self._transpile(state_circuit.decompose(reps=4))
        layout = base.layout.final_index_layout() if base.layout else list(range(n))
        n2q = sum(1 for i in base.data if i.operation.num_qubits == 2)

        per_scale = {}
        for scale in zne_scales:
            folded = _fold_2q(base, scale)
            samples = []  # per group: list of (twirl mask, counts)
            jobs = []
            for g in groups:
                b = _measure_basis(g)
                for t in range(n_twirls if trex else 1):
                    flips = self.rng.integers(0, 2, n) if trex else np.zeros(n, int)
                    jobs.append((g, b, flips))
            circuits = [self._measurement_circuit(folded, b, flips, layout) for _, b, flips in jobs]
            per_twirl_shots = max(shots // (n_twirls if trex else 1), 1)
            result = self.sim.run(circuits, shots=per_twirl_shots, memory=True).result()
            # calibration of TREX rescaling factors on |0...0> (same twirls)
            calib = self._trex_calibration(n, layout, n_twirls, per_twirl_shots) if trex else None
            samples = []
            for k, (g, b, flips) in enumerate(jobs):
                mem = result.get_memory(k)
                bits = np.array([[int(c) for c in reversed(m.replace(" ", ""))] for m in mem], dtype=np.int8)
                bits ^= flips.astype(np.int8)  # undo the classical part of the twirl
                samples.append((g, bits))
            e, se = self._energy_from_samples(groups, samples, calib, n_boot)
            per_scale[scale] = (e, se)

        if len(zne_scales) == 1:
            e, se = per_scale[zne_scales[0]]
        else:
            e, se = self._extrapolate(per_scale)
        return NoisyResult(float(e), float(se), {int(k): tuple(map(float, v)) for k, v in per_scale.items()},
                           n2q, int(shots * len(groups) * len(zne_scales)), list(map(int, layout)))

    # --------------------------------------------------------------------- helpers
    def _measurement_circuit(self, base, basis, flips, layout):
        n = len(basis)
        rot = QuantumCircuit(base.num_qubits, n)
        for q, ch in enumerate(basis):
            p = layout[q]
            if ch == "X":
                rot.h(p)
            elif ch == "Y":
                rot.sdg(p)
                rot.h(p)
            if flips[q]:
                rot.x(p)
        for q in range(n):
            rot.measure(layout[q], q)
        rot = transpile(rot, backend=self.backend, optimization_level=1, initial_layout=list(range(base.num_qubits)))
        return _compose_with_clbits(base, rot, n)

    def _trex_calibration(self, n, layout, n_twirls, shots):
        circs, masks = [], []
        for _ in range(n_twirls):
            flips = self.rng.integers(0, 2, n)
            qc = QuantumCircuit(self.backend.num_qubits, n)
            for q in range(n):
                if flips[q]:
                    qc.x(layout[q])
                qc.measure(layout[q], q)
            circs.append(transpile(qc, backend=self.backend, optimization_level=0))
            masks.append(flips)
        res = self.sim.run(circs, shots=shots, memory=True).result()
        bits = np.concatenate([
            np.array([[int(c) for c in reversed(m)] for m in res.get_memory(k)], dtype=np.int8) ^ masks[k].astype(np.int8)
            for k in range(len(circs))])
        return bits  # calibration samples of |0...0>

    @staticmethod
    def _pauli_values(paulis_z_masks, bits):
        # eigenvalue (+1/-1) of each Z-string on each shot
        parity = (bits @ paulis_z_masks.T) % 2
        return 1.0 - 2.0 * parity

    def _energy_from_samples(self, groups, samples, calib, n_boot):
        # collect per-group shot matrices
        by_group = {}
        for g, bits in samples:
            by_group.setdefault(id(g), (g, []))[1].append(bits)
        terms = []  # (coeff, values per shot, calib factor)
        for g, chunks in by_group.values():
            bits = np.concatenate(chunks)
            masks = np.array([[1 if ch != "I" else 0 for ch in reversed(lbl)] for lbl in g.paulis.to_labels()],
                             dtype=np.int8)
            vals = self._pauli_values(masks, bits)
            factor = np.ones(len(masks))
            if calib is not None:
                factor = self._pauli_values(masks, calib).mean(axis=0)
                factor = np.where(np.abs(factor) > 0.05, factor, 1.0)
            terms.append((np.real(g.coeffs), vals, factor))

        def total(idx_sets=None):
            e = 0.0
            for k, (c, vals, factor) in enumerate(terms):
                v = vals if idx_sets is None else vals[idx_sets[k]]
                e += float(np.sum(c * v.mean(axis=0) / factor))
            return e

        e0 = total()
        boots = []
        for _ in range(n_boot):
            idx = [self.rng.integers(0, len(t[1]), len(t[1])) for t in terms]
            boots.append(total(idx))
        return e0, float(np.std(boots, ddof=1))

    @staticmethod
    def _extrapolate(per_scale):
        """Richardson (polynomial through all points) when <= 3 scales, linear fit otherwise.
        The error bar comes from linear error propagation of the fit weights."""
        xs = np.array(sorted(per_scale))
        ys = np.array([per_scale[x][0] for x in xs])
        ss = np.array([per_scale[x][1] for x in xs])
        deg = min(len(xs) - 1, 2)
        V = np.vander(xs, deg + 1)
        W = np.linalg.pinv(V)[-1]        # weights giving the polynomial's value at x = 0
        return float(W @ ys), float(np.sqrt(np.sum((W * ss) ** 2)))


def _compose_with_clbits(base: QuantumCircuit, rot: QuantumCircuit, n: int) -> QuantumCircuit:
    qc = QuantumCircuit(base.num_qubits, n)
    qc.compose(base, qubits=range(base.num_qubits), inplace=True)
    qc.compose(rot, qubits=range(base.num_qubits), clbits=range(n), inplace=True)
    return qc
