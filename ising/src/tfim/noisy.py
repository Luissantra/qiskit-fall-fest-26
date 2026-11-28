"""Hardware-like execution on a noisy simulation of an IBM device (no real hardware).

Everything a device run would do is reproduced: layout on low-error physical
qubits, translation to the native gate set, ALAP scheduling (so idle qubits
relax), optional dynamical decoupling, Pauli twirling of the CZ gates, readout
twirling (TREX), digital gate folding for ZNE, and estimation from bitstrings.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import rustworkx as rx
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Delay, pauli_twirl_2q_gates
from qiskit.circuit.library import RZGate, XGate
from qiskit.transpiler import PassManager
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import ALAPScheduleAnalysis, Optimize1qGatesDecomposition, PadDelay, PadDynamicalDecoupling
from qiskit_aer import AerSimulator

from .models import Lattice, coupling_graph
from .trotter import append_factor, initial_state_circuit, schedule


# ---------------------------------------------------------------- device and layout
def load_backend(name: str = "FakeKingston"):
    from qiskit_ibm_runtime import fake_provider

    return getattr(fake_provider, name)()


def two_qubit_gate_name(backend) -> str:
    return "cz" if "cz" in backend.target else "ecr"


def edge_error(backend, a: int, b: int) -> float:
    t = backend.target[two_qubit_gate_name(backend)]
    errs = [t[q].error for q in ((a, b), (b, a)) if q in t and t[q] is not None and t[q].error is not None]
    return min(errs) if errs else 1.0


def readout_error(backend, q: int) -> float:
    p = backend.target["measure"].get((q,))
    return p.error if p is not None and p.error is not None else 1.0


def _cost_tables(backend):
    g = coupling_graph(backend)
    w = {}
    for a, b in g.edge_list():
        e = edge_error(backend, a, b)
        w[(a, b)] = w[(b, a)] = -np.log(max(1e-9, 1 - min(e, 0.999)))
    ro = {q: -np.log(max(1e-9, 1 - min(readout_error(backend, q), 0.999))) for q in g.node_indices()}
    return g, w, ro


def best_line(backend, n: int, beam: int = 400) -> list[int]:
    """A path of n physical qubits minimising (2q errors on its edges) + (readout errors).

    Beam search over simple paths. Each edge is used twice per Trotter step's RZZ
    (2 CZ), so edge costs are doubled.
    """
    g, w, ro = _cost_tables(backend)
    paths = [([q], ro[q]) for q in g.node_indices() if ro[q] < 0.2]
    for _ in range(n - 1):
        nxt = []
        for p, c in paths:
            for q in g.neighbors(p[-1]):
                if q not in p:
                    nxt.append((p + [q], c + 2 * w[(p[-1], q)] + ro[q]))
        nxt.sort(key=lambda x: x[1])
        seen, paths = set(), []
        for p, c in nxt:
            key = (min(p[0], p[-1]), max(p[0], p[-1]), frozenset(p))
            if key not in seen:
                seen.add(key)
                paths.append((p, c))
            if len(paths) >= beam:
                break
    return paths[0][0]


def heavy_hex_cycles(backend) -> list[list[int]]:
    """The 12-qubit rings (unit cells) of a heavy-hex device."""
    g = coupling_graph(backend)
    return [list(c) for c in rx.cycle_basis(g) if len(c) == 12]


def best_patch(backend, rings: int = 2) -> list[int]:
    """Union of ``rings`` adjacent heavy-hex unit cells with the lowest total error."""
    g, w, ro = _cost_tables(backend)
    cyc = heavy_hex_cycles(backend)
    best, best_cost = None, np.inf
    for combo in itertools.combinations(range(len(cyc)), rings):
        qs = set().union(*(set(cyc[i]) for i in combo))
        sub = g.subgraph(sorted(qs))
        if not rx.is_connected(sub) or len(qs) > 12 * rings - 3 * (rings - 1):
            continue
        edges = [(a, b) for a in qs for b in g.neighbors(a) if b in qs and a < b]
        c = sum(2 * w[e] for e in edges) + sum(ro[q] for q in qs)
        if c < best_cost:
            best, best_cost = sorted(qs), c
    return best


# ---------------------------------------------------------------- circuits
def logical_circuits(lat: Lattice, J: float, h: float, order: int, dt: float, steps: list[int], flips=()):
    """One unmeasured circuit per number of Trotter steps."""
    out = []
    for n in steps:
        qc = initial_state_circuit(lat.n, flips)
        for kind, tau in schedule(order, dt, n):
            append_factor(qc, lat, kind, tau, J, h)
        out.append(qc)
    return out


def to_device(qc: QuantumCircuit, backend, layout: list[int]) -> QuantumCircuit:
    """Translate to native gates on the chosen physical qubits, with no routing."""
    return transpile(qc, backend, initial_layout=layout, optimization_level=1, routing_method="none",
                     layout_method="trivial", seed_transpiler=7)


def fold_two_qubit_gates(qc: QuantumCircuit, factor: int, gate: str = "cz") -> QuantumCircuit:
    """Digital ZNE: replace each two-qubit gate G by G (G^dag G)^((factor-1)/2).

    CZ and ECR are self-inverse up to 1q frames; for CZ the fold is exactly CZ^factor.
    Barriers keep the transpiler from cancelling the pairs.
    """
    if factor == 1:
        return qc.copy()
    if factor % 2 == 0:
        raise ValueError("odd fold factors only")
    out = qc.copy_empty_like()
    for inst in qc.data:
        out.append(inst)
        if inst.operation.name == gate:
            for _ in range(factor - 1):
                out.barrier(inst.qubits)
                out.append(inst)
    return out


class CoherentIdleZ(TransformationPass):
    """Optional extra noise: a static frequency offset (coherent Z drift) on idle qubits.

    Aer's device noise is Markovian (T1/T2), which dynamical decoupling cannot
    refocus. Real devices also have quasi-static detuning and ZZ crosstalk; this
    pass adds a coherent RZ(2*pi*df*duration) after each delay so the effect of
    DD can be studied honestly in both regimes.
    """

    def __init__(self, detuning_hz: dict[int, float], dt: float):
        super().__init__()
        self.detuning, self.dt = detuning_hz, dt

    def run(self, dag):
        for node in dag.op_nodes(Delay):
            q = dag.find_bit(node.qargs[0]).index
            df = self.detuning.get(q, 0.0)
            if df == 0.0:
                continue
            dur = node.op.duration * (self.dt if node.op.unit == "dt" else 1.0)
            mini = QuantumCircuit(1)
            mini.delay(node.op.duration, 0, unit=node.op.unit)
            mini.append(RZGate(2 * np.pi * df * dur), [0])
            from qiskit.converters import circuit_to_dag

            dag.substitute_node_with_dag(node, circuit_to_dag(mini))
        return dag


def schedule_circuit(qc: QuantumCircuit, backend, dd: str | None = None, detuning: dict | None = None) -> QuantumCircuit:
    """ALAP-schedule the circuit so idle periods become delays (Aer turns them into T1/T2 relaxation).

    ``dd="XX"`` fills each idle period with an X-X echo instead.
    """
    passes = [ALAPScheduleAnalysis(target=backend.target)]
    if dd == "XX":
        passes.append(PadDynamicalDecoupling(target=backend.target, dd_sequence=[XGate(), XGate()]))
    elif dd is None:
        passes.append(PadDelay(target=backend.target))
    else:
        raise ValueError(dd)
    out = PassManager(passes).run(qc)
    if detuning:
        out = PassManager([CoherentIdleZ(detuning, backend.dt)]).run(out)
    return out


# ---------------------------------------------------------------- randomised execution
@dataclass
class RunConfig:
    shots: int = 4096
    randomizations: int = 32
    twirl_gates: bool = True
    trex: bool = True
    dd: str | None = None
    detuning: dict | None = None
    seed: int = 11


def _readout_twirl(qc: QuantumCircuit, phys: list[int], flip_mask: np.ndarray, measure: bool) -> QuantumCircuit:
    """X before readout wherever flip_mask is set (TREX), then (optionally) measure the active qubits."""
    out = QuantumCircuit(qc.num_qubits, len(phys) if measure else 0)
    out.compose(qc, inplace=True)
    out.barrier(phys)
    for k, q in enumerate(phys):
        if flip_mask[k]:
            out.x(q)
    if measure:
        for k, q in enumerate(phys):
            out.measure(q, k)
    return out


def prepare_instances(dev_qc: QuantumCircuit, backend, phys: list[int], cfg: RunConfig, rng, fold: int = 1,
                      measure: bool = False):
    """Randomised, scheduled copies of one device circuit, plus their readout-twirl masks."""
    two = two_qubit_gate_name(backend)
    folded = fold_two_qubit_gates(dev_qc, fold, two)
    insts, masks = [], []
    opt = PassManager([Optimize1qGatesDecomposition(target=backend.target)])
    for _ in range(cfg.randomizations):
        c = folded
        if cfg.twirl_gates:
            c = pauli_twirl_2q_gates(folded, twirling_gate=two, seed=int(rng.integers(1 << 31)), target=backend.target)
            c = opt.run(c)
        mask = rng.integers(0, 2, len(phys)).astype(bool) if cfg.trex else np.zeros(len(phys), bool)
        c = _readout_twirl(c, phys, mask, measure)
        c = transpile(c, backend, optimization_level=0, routing_method="none", layout_method="trivial")
        c = schedule_circuit(c, backend, cfg.dd, cfg.detuning)
        insts.append(c)
        masks.append(mask)
    return insts, masks


def counts_to_bits(counts: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    keys = list(counts)
    bits = np.array([[int(k[-1 - i]) for i in range(n)] for k in keys], dtype=np.int8)
    return bits, np.array([counts[k] for k in keys], dtype=float)


def moments(s: np.ndarray, w: np.ndarray):
    """<Z_i>, <Z_i Z_j> from weighted signed spins."""
    W = w.sum()
    z = (w @ s) / W
    zz = (s * w[:, None]).T @ s / W
    return z, zz


# ---------------------------------------------------------------- compact device slice
class DeviceSlice:
    """The noise of ``phys`` (a handful of the device's qubits), as a small Aer simulator.

    ``AerSimulator.from_backend`` re-serialises the noise model of all 156 qubits on
    every run (~5 s of overhead per call). Here the same per-gate errors
    (depolarising + thermal relaxation, from the device calibration), readout errors
    and idle T1/T2 relaxation are kept only for the active qubits, relabelled 0..k-1.
    The physics is identical to the full-device model restricted to those qubits.
    """

    def __init__(self, backend, phys: list[int], readout: bool = True, seed: int = 0):
        from qiskit_aer.noise import NoiseModel
        from qiskit_aer.noise.device import basic_device_gate_errors, basic_device_readout_errors
        from qiskit_aer.noise.noise_model import _truncate_t2_value
        from qiskit_aer.noise.passes import RelaxationNoisePass

        self.backend, self.phys = backend, list(phys)
        self.index = {q: i for i, q in enumerate(self.phys)}
        k = len(self.phys)
        target = backend.target
        nm = NoiseModel(basis_gates=["cz", "ecr", "rz", "sx", "x", "id", "measure", "delay"])
        for name, qubits, err in basic_device_gate_errors(target=target):
            if all(q in self.index for q in qubits):
                nm.add_quantum_error(err, name, [self.index[q] for q in qubits])
        if readout:
            for qubits, err in basic_device_readout_errors(target=target):
                if qubits[0] in self.index:
                    nm.add_readout_error(err, [self.index[qubits[0]]])
        props = [backend.qubit_properties(q) for q in self.phys]
        t1 = [p.t1 if p.t1 is not None else np.inf for p in props]
        t2 = [_truncate_t2_value(a, p.t2) if p.t2 is not None else np.inf for a, p in zip(t1, props)]
        nm._custom_noise_passes.append(RelaxationNoisePass(t1s=t1, t2s=t2, dt=backend.dt, op_types=Delay))
        self.noise_model = nm
        self.sim = AerSimulator(noise_model=nm, seed_simulator=seed, method="statevector")
        self.ideal = AerSimulator(method="statevector", seed_simulator=seed)
        self.k = k

    def compact(self, qc: QuantumCircuit) -> QuantumCircuit:
        """Relabel a full-device circuit onto the slice (it must only touch ``phys``)."""
        out = QuantumCircuit(self.k, qc.num_clbits)
        for inst in qc.data:
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if not all(q in self.index for q in qs):
                if inst.operation.name in ("barrier", "delay"):
                    qs = [q for q in qs if q in self.index]
                    if not qs:
                        continue
                    if inst.operation.name == "delay" and len(qs) != 1:
                        continue
                else:
                    raise ValueError(f"{inst.operation.name} acts outside the slice: {qs}")
            out.append(inst.operation, [out.qubits[self.index[q]] for q in qs],
                       [out.clbits[qc.find_bit(c).index] for c in inst.clbits])
        return out

    def run_counts(self, circuits, shots: int, ideal: bool = False):
        sim = self.ideal if ideal else self.sim
        res = sim.run([self.compact(c) for c in circuits], shots=shots).result()
        return [res.get_counts(i) for i in range(len(circuits))]

    # -------------------------------------------------- trajectory-averaged execution
    def readout_matrices(self) -> np.ndarray:
        """Per-qubit assignment matrices A[k][meas, prep] from the device calibration."""
        from qiskit_aer.noise.device import basic_device_readout_errors

        A = np.tile(np.eye(2), (self.k, 1, 1))
        for qubits, err in basic_device_readout_errors(target=self.backend.target):
            if qubits[0] in self.index:
                A[self.index[qubits[0]]] = np.asarray(err.probabilities).T
        return A

    def probabilities(self, circuits, trajectories: int, ideal: bool = False) -> np.ndarray:
        """Exact outcome distribution of each circuit, averaged over noise trajectories (no readout error)."""
        comp = []
        for c in circuits:
            cc = self.compact(c).remove_final_measurements(inplace=False)
            cc.save_probabilities(label="p")
            comp.append(cc)
        sim = self.ideal if ideal else self.sim
        res = sim.run(comp, shots=1 if ideal else trajectories).result()
        return np.array([res.data(i)["p"] for i in range(len(comp))])


def apply_readout(p: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Push a distribution over k qubits through independent per-qubit assignment matrices."""
    k = A.shape[0]
    t = p.reshape([2] * k)
    for q in range(k):
        ax = k - 1 - q
        t = np.moveaxis(np.tensordot(A[q], t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def flip_distribution(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Distribution after X on every qubit where mask is set (index XOR)."""
    m = int(sum(1 << i for i, f in enumerate(mask) if f))
    return p[np.arange(len(p)) ^ m]


def sample_spins(p: np.ndarray, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial shots from p as (signed spins of the distinct outcomes, counts)."""
    p = np.clip(p, 0, None)
    counts = rng.multinomial(shots, p / p.sum())
    idx = np.nonzero(counts)[0]
    k = int(np.log2(len(p)))
    bits = (idx[:, None] >> np.arange(k)) & 1
    return 1 - 2 * bits.astype(float), counts[idx].astype(float)


# ---------------------------------------------------------------- estimation
@dataclass
class Shots:
    """Signed spins (after undoing the readout twirl) and counts, one entry per randomisation."""

    spins: list
    counts: list

    def pooled(self, idx=None):
        idx = range(len(self.spins)) if idx is None else idx
        return np.concatenate([self.spins[i] for i in idx]), np.concatenate([self.counts[i] for i in idx])

    def moments(self, idx=None):
        return moments(*self.pooled(idx))


def execute(sl: DeviceSlice, dev_qc: QuantumCircuit, cfg: RunConfig, rng, fold: int = 1,
            trajectories: int = 8, ideal_gates: bool = False) -> Shots:
    """Run one device circuit as a device would: randomisations x shots, bitstrings out.

    Each randomisation's outcome distribution is averaged over ``trajectories`` noise
    trajectories, pushed through the calibrated readout error and sampled with
    ``cfg.shots / cfg.randomizations`` shots.
    """
    insts, masks = prepare_instances(dev_qc, sl.backend, sl.phys, cfg, rng, fold)
    P = sl.probabilities(insts, trajectories, ideal=ideal_gates)
    A = sl.readout_matrices()
    per = max(1, cfg.shots // cfg.randomizations)
    spins, counts = [], []
    for p, m in zip(P, masks):  # the readout-twirl X gates are already in the circuits
        s, w = sample_spins(apply_readout(p, A), per, rng)
        spins.append(s * np.where(m, -1.0, 1.0))
        counts.append(w)
    return Shots(spins, counts)


def trex_calibration(sl: DeviceSlice, cfg: RunConfig, rng) -> Shots:
    """|0...0> measured with the same readout twirls; <Z_S>_cal is the readout attenuation of Z_S."""
    A = sl.readout_matrices()
    p0 = np.zeros(2 ** sl.k)
    p0[0] = 1.0
    per = max(1, cfg.shots // cfg.randomizations)
    spins, counts = [], []
    for _ in range(cfg.randomizations):
        m = rng.integers(0, 2, sl.k).astype(bool) if cfg.trex else np.zeros(sl.k, bool)
        s, w = sample_spins(apply_readout(flip_distribution(p0, m), A), per, rng)
        spins.append(s * np.where(m, -1.0, 1.0))
        counts.append(w)
    return Shots(spins, counts)


def bootstrap(fn, shots_list, n_boot: int = 200, seed: int = 0):
    """Mean and standard error of fn(*[Shots.moments(idx)]) by resampling randomisations.

    Resampling whole randomisations captures twirl, trajectory and shot noise together.
    """
    rng = np.random.default_rng(seed)
    R = len(shots_list[0].spins)
    full = fn(*[s.moments() for s in shots_list])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, R, R)
        vals.append(fn(*[s.moments(idx) for s in shots_list]))
    return np.asarray(full), np.std(np.array(vals), axis=0)
