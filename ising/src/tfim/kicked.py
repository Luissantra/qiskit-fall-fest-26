"""Kicked (Floquet) Ising dynamics on a heavy-hex device, in the style of the 2023 utility experiment.

One Floquet step:  RX(theta_h) on every qubit, then RZZ(theta_J) on every edge of the
device in three colour layers. With theta_J = -pi/2 the ZZ layers are Clifford.

Noise model (from the device calibration, Pauli-twirled so it is a Pauli channel):
  * RZZ(-pi/2) = one native 2q gate (ECR/CZ) + single-qubit gates: two-qubit depolarising
    with p = 5/4 * (reported 2q error, an average gate infidelity);
  * RX = two SX pulses: single-qubit depolarising with p = 3/2 * 2 * (SX error);
  * idle qubits during each 2q layer: Pauli-twirled T1/T2 relaxation for the 2q duration;
  * readout: symmetric bit flips with the reported readout error (removed by TREX).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .models import Lattice, coupling_graph, from_graph
from .pauliprop import Layer, PauliSum, propagate


def device_lattice(backend, max_edge_error: float = 0.5) -> Lattice:
    """The device's heavy-hex graph, without couplers the calibration reports as broken (error ~ 1)."""
    from .noisy import edge_error

    g = coupling_graph(backend)
    for a, b in list(g.edge_list()):
        if edge_error(backend, a, b) >= max_edge_error:
            g.remove_edge(a, b)
    return from_graph(g, name=backend.name)


def kicked_circuit(lat: Lattice, theta_h: float, steps: int, theta_j: float = -np.pi / 2,
                   measure: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(lat.n)
    for _ in range(steps):
        for q in range(lat.n):
            qc.rx(theta_h, q)
        for layer in lat.layers:
            for a, b in layer:
                qc.rzz(theta_j, a, b)
    if measure:
        qc.measure_all()
    return qc


# ------------------------------------------------------------------ noise from calibration
def noise_from_backend(backend, lat: Lattice):
    """Per-gate Pauli error rates for the kicked circuit, from the backend's calibration data."""
    from .noisy import edge_error, readout_error, two_qubit_gate_name

    t = backend.target
    p2 = {e: 1.25 * edge_error(backend, *e) for e in lat.edges}
    sx = {q: (t["sx"][(q,)].error or 0.0) for q in range(lat.n)}
    p1 = {q: 1.5 * 2 * sx[q] for q in range(lat.n)}
    gate = two_qubit_gate_name(backend)
    dur = np.median([p.duration for p in t[gate].values() if p is not None and p.duration])
    idle = {}
    for q in range(lat.n):
        qp = backend.qubit_properties(q)
        t1 = qp.t1 if qp.t1 else np.inf
        t2 = min(qp.t2 if qp.t2 else np.inf, 2 * t1)
        px = py = (1 - np.exp(-dur / t1)) / 4
        pz = max(0.0, (1 - np.exp(-dur / t2)) / 2 - px)
        idle[q] = (px, py, pz)
    ro = {q: readout_error(backend, q) for q in range(lat.n)}
    return {"p2": p2, "p1": p1, "idle": idle, "readout": ro, "gate_duration": float(dur)}


def layers_for(lat: Lattice, theta_h: float, steps: int, theta_j: float = -np.pi / 2, noise=None,
               fold: int = 1) -> list[Layer]:
    """The circuit as Pauli-propagation layers. ``fold`` repeats every 2q gate's noise (G G^dag G)."""
    out = []
    for _ in range(steps):
        out.append(Layer("rx", theta_h, list(range(lat.n)), noise1=(noise or {}).get("p1", {})))
        for layer in lat.layers:
            busy = {q for e in layer for q in e}
            idle = {q: v for q, v in (noise or {}).get("idle", {}).items() if q not in busy}
            n2 = {e: (noise or {}).get("p2", {}).get(e, 0.0) for e in layer} if noise else {}
            out.append(Layer("rzz", theta_j, list(layer), noise2=n2, idle=idle, repeat=fold))
    return out


# ------------------------------------------------------------------ observables
def z_observable(n: int, qubits, coeff: float = 1.0) -> PauliSum:
    return PauliSum.from_terms(n, [(coeff, {q: "Z"}) for q in qubits])


def magnetization(n: int) -> PauliSum:
    return z_observable(n, range(n), 1.0 / n)


def pauli_string(n: int, ops: dict) -> PauliSum:
    return PauliSum.from_terms(n, [(1.0, ops)])


def expectation(obs: PauliSum, lat: Lattice, theta_h: float, steps: int, noise=None, eps: float = 1e-5,
                noise_scale: float = 1.0, fold: int = 1, readout: bool = False, max_terms: int = 3_000_000):
    """<O> after ``steps`` kicks from |0...0>, with truncation budget. Readout error is applied
    to the surviving Z-strings when ``readout`` is set (what an unmitigated device would report)."""
    O = propagate(obs, layers_for(lat, theta_h, steps, noise=noise, fold=fold), eps=eps,
                  noise_scale=noise_scale, max_terms=max_terms)
    if readout and noise:
        ro = noise["readout"]
        diag = np.all(O.x == 0, axis=1)
        f = np.ones(diag.sum())
        zs = O.z[diag]
        for q, p in ro.items():
            w, b = divmod(q, 64)
            on = ((zs[:, w] >> np.uint64(b)) & np.uint64(1)).astype(bool)
            f[on] *= 1 - 2 * p
        return float((O.c[diag] * f).sum()), O.dropped, len(O)
    return O.expectation_zero_state(), O.dropped, len(O)


def backward_lightcone(lat: Lattice, qubits, steps: int) -> list[list[int]]:
    """Qubits that can influence ``qubits`` after k = 0..steps Floquet steps (graph distance <= 3k)."""
    adj = [[] for _ in range(lat.n)]
    for a, b in lat.edges:
        adj[a].append(b)
        adj[b].append(a)
    # each step has 3 ZZ layers; a layer moves support by at most one edge of that colour
    colour = {}
    for c, layer in enumerate(lat.layers):
        for e in layer:
            colour[e] = colour[e[::-1]] = c
    cur = set(qubits)
    out = [sorted(cur)]
    for _ in range(steps):
        for c in reversed(range(len(lat.layers))):
            nxt = set(cur)
            for q in cur:
                for r in adj[q]:
                    if colour[(q, r)] == c:
                        nxt.add(r)
            cur = nxt
        out.append(sorted(cur))
    return out


def readout_factor_expectation(O: PauliSum, readout: dict | None) -> float:
    """<0..0|O|0..0> with each surviving Z_q attenuated by (1 - 2 p_q) (unmitigated readout)."""
    diag = np.all(O.x == 0, axis=1)
    if not readout:
        return float(O.c[diag].sum())
    zs = O.z[diag]
    f = np.ones(len(zs))
    for q, p in readout.items():
        w, b = divmod(q, 64)
        on = ((zs[:, w] >> np.uint64(b)) & np.uint64(1)).astype(bool)
        f[on] *= 1 - 2 * p
    return float((O.c[diag] * f).sum())


def trajectory(obs: PauliSum, lat: Lattice, theta_h: float, steps: int, noise=None, eps: float = 1e-5,
               noise_scale: float = 1.0, fold: int = 1, max_terms: int = 3_000_000):
    """<O> after 0, 1, ..., ``steps`` Floquet steps in one pass.

    Every step is the same layer sequence U, so O_k = U^dag O_{k-1} U: back-propagating one
    more step gives the next depth. Returns a dict with the value without readout error
    ("value"), with the calibrated readout error ("with_readout"), the number of terms and the
    truncated weight at each depth.
    """
    one = layers_for(lat, theta_h, 1, noise=noise, fold=fold)
    ro = noise.get("readout") if noise else None
    O = PauliSum(obs.n, obs.x.copy(), obs.z.copy(), obs.c.copy())
    out = {"value": [O.expectation_zero_state()], "with_readout": [readout_factor_expectation(O, ro)],
           "terms": [len(O)], "dropped": [0.0]}
    for _ in range(steps):
        O = propagate(O, one, eps=eps, noise_scale=noise_scale, max_terms=max_terms)
        out["value"].append(O.expectation_zero_state())
        out["with_readout"].append(readout_factor_expectation(O, ro))
        out["terms"].append(len(O))
        out["dropped"].append(O.dropped)
    return {k: np.array(v) for k, v in out.items()}


def amplified_noise(true: dict, learned: dict, lam: float) -> dict:
    """Noise of a PEA-style run at factor lam: the device's own noise plus (lam - 1) x the
    *learned* model, which differs from the true one by the learning error."""
    if lam == 1:
        return true
    out = {"readout": true["readout"], "gate_duration": true.get("gate_duration")}
    a1, a2 = 4 / 3, 16 / 15
    out["p1"] = {q: (1 - (1 - a1 * p) * (1 - a1 * learned["p1"][q]) ** (lam - 1)) / a1 for q, p in true["p1"].items()}
    out["p2"] = {e: (1 - (1 - a2 * p) * (1 - a2 * learned["p2"][e]) ** (lam - 1)) / a2 for e, p in true["p2"].items()}
    idle = {}
    for q, (px, py, pz) in true["idle"].items():
        lx, ly, lz = learned["idle"][q]
        f = [(1 - 2 * (py + pz)) * (1 - 2 * (ly + lz)) ** (lam - 1),
             (1 - 2 * (px + pz)) * (1 - 2 * (lx + lz)) ** (lam - 1),
             (1 - 2 * (px + py)) * (1 - 2 * (lx + ly)) ** (lam - 1)]
        idle[q] = ((1 - f[1] - f[2] + f[0]) / 4, (1 - f[0] - f[2] + f[1]) / 4, (1 - f[0] - f[1] + f[2]) / 4)
    out["idle"] = idle
    return out


def learned_model(true: dict, rel_error: float, seed: int = 0) -> dict:
    """The noise model as a learning protocol would report it: each rate off by ~rel_error."""
    rng = np.random.default_rng(seed)
    j = lambda p: max(0.0, p * (1 + rel_error * rng.standard_normal()))
    return {"p1": {q: j(p) for q, p in true["p1"].items()}, "p2": {e: j(p) for e, p in true["p2"].items()},
            "idle": {q: tuple(j(x) for x in v) for q, v in true["idle"].items()}, "readout": true["readout"]}
