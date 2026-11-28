"""Lattices and Hamiltonians.

Convention (same as the challenge tutorial):

    H = -J * sum_<ij> Z_i Z_j  -  h * sum_i X_i

Qubit i is bit i of a basis-state index (Qiskit little-endian order).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import rustworkx as rx
from qiskit.quantum_info import SparsePauliOp


@dataclass(frozen=True)
class Lattice:
    """A spin graph: ``n`` sites, undirected ``edges`` and a proper edge colouring.

    ``layers`` groups the edges so that no two edges in one layer share a site,
    so every layer of ZZ rotations is one round of parallel two-qubit gates.
    ``coords`` are 2D positions for drawing (optional).
    """

    n: int
    edges: tuple[tuple[int, int], ...]
    layers: tuple[tuple[tuple[int, int], ...], ...]
    name: str = "lattice"
    coords: tuple[tuple[float, float], ...] | None = field(default=None, compare=False)

    def __post_init__(self):
        flat = sorted(e for layer in self.layers for e in layer)
        if flat != sorted(self.edges):
            raise ValueError("layers must partition the edges")
        for layer in self.layers:
            sites = [q for e in layer for q in e]
            if len(sites) != len(set(sites)):
                raise ValueError("edges inside a layer must not share a site")

    @property
    def degree(self) -> np.ndarray:
        d = np.zeros(self.n, dtype=int)
        for a, b in self.edges:
            d[a] += 1
            d[b] += 1
        return d


def chain(n: int, periodic: bool = False) -> Lattice:
    """Open (or periodic) chain with the usual even/odd brickwork colouring."""
    edges = [(i, i + 1) for i in range(n - 1)]
    if periodic and n > 2:
        edges.append((0, n - 1))
    even = tuple(e for e in edges if e[0] % 2 == 0 and not (periodic and e == (0, n - 1)))
    odd = tuple(e for e in edges if e[0] % 2 == 1)
    layers = [even, odd]
    if periodic and n > 2:
        if n % 2 == 0:
            odd = odd + ((0, n - 1),)
            layers = [even, odd]
        else:
            layers.append(((0, n - 1),))
    coords = tuple((float(i), 0.0) for i in range(n))
    return Lattice(n, tuple(edges), tuple(l for l in layers if l), name=f"chain{n}", coords=coords)


def from_graph(graph: rx.PyGraph, name: str = "graph", coords=None) -> Lattice:
    """Lattice from an undirected rustworkx graph whose nodes are 0..n-1."""
    edges = sorted(tuple(sorted(graph.get_edge_endpoints_by_index(i))) for i in graph.edge_indices())
    try:
        colour = rx.graph_bipartite_edge_color(graph)
    except Exception:  # not bipartite
        colour = rx.graph_misra_gries_edge_color(graph)
    by = {}
    for idx, c in colour.items():
        by.setdefault(c, []).append(tuple(sorted(graph.get_edge_endpoints_by_index(idx))))
    layers = tuple(tuple(sorted(by[c])) for c in sorted(by))
    return Lattice(graph.num_nodes(), tuple(edges), layers, name=name, coords=coords)


def coupling_graph(backend) -> rx.PyGraph:
    """Undirected simple graph of a backend's coupling map."""
    return backend.coupling_map.graph.to_undirected(multigraph=False)


def subgraph_lattice(backend, qubits: list[int], name: str = "patch") -> tuple[Lattice, list[int]]:
    """Induced subgraph of the device on ``qubits``, relabelled 0..k-1.

    Returns the lattice and the physical qubit of every site, so the circuit
    can be laid out with no SWAPs.
    """
    g = coupling_graph(backend)
    qubits = list(qubits)
    idx = {q: i for i, q in enumerate(qubits)}
    sub = rx.PyGraph()
    sub.add_nodes_from(range(len(qubits)))
    for a, b in g.edge_list():
        if a in idx and b in idx:
            sub.add_edge(idx[a], idx[b], None)
    if not rx.is_connected(sub):
        raise ValueError("patch is not connected on the device")
    return from_graph(sub, name=name, coords=None), qubits


def tfim_hamiltonian(lat: Lattice, J: float = 1.0, h: float = 1.0) -> SparsePauliOp:
    """H = -J sum ZZ - h sum X as a SparsePauliOp (ZZ terms first)."""
    terms = [("ZZ", [a, b], -J) for a, b in lat.edges] + [("X", [i], -h) for i in range(lat.n)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=lat.n)


def lieb_robinson_velocity(J: float, h: float) -> float:
    """Maximum quasiparticle group velocity of the 1D TFIM, 2 min(|J|, |h|) (sites per unit time)."""
    return 2.0 * min(abs(J), abs(h))
