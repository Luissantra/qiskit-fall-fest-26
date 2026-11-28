"""2D drawing coordinates for IBM heavy-hex devices (rows of consecutive qubits joined by bridge qubits)."""

from __future__ import annotations

from .models import coupling_graph


def heavy_hex_coords(backend) -> list[tuple[float, float]]:
    g = coupling_graph(backend)
    n = g.num_nodes()
    nbr = {q: set(g.neighbors(q)) for q in range(n)}
    # rows: runs of consecutive indices linked by an edge
    rows, cur = [], [0]
    for q in range(1, n):
        if q - 1 in nbr[q]:
            cur.append(q)
        else:
            rows.append(cur)
            cur = [q]
    rows.append(cur)
    long = [r for r in rows if len(r) > 3]
    bridges = [q for r in rows if len(r) <= 3 for q in r]
    row_of = {q: i for i, r in enumerate(long) for q in r}
    x = {}
    for q in long[0]:
        x[q] = float(long[0].index(q))
    for i in range(1, len(long)):
        # align row i with row i-1 through any bridge connecting them
        for b in bridges:
            up = [u for u in nbr[b] if row_of.get(u) == i - 1]
            dn = [d for d in nbr[b] if row_of.get(d) == i]
            if up and dn:
                off = x[up[0]] - long[i].index(dn[0])
                break
        else:
            off = 0.0
        for k, q in enumerate(long[i]):
            x[q] = off + k
    y = {q: -2.0 * row_of[q] for q in row_of}
    for b in bridges:
        ns = [u for u in nbr[b] if u in row_of]
        x[b] = sum(x[u] for u in ns) / len(ns)
        y[b] = sum(y[u] for u in ns) / len(ns)
    return [(x[q], y[q]) for q in range(n)]
