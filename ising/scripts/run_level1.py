"""Nivel principiante: dinámica exacta, correlaciones y error de Trotter en una cadena de 12 espines.

python scripts/run_level1.py      (~1 min)
"""

import numpy as np

from tfim.exact import (ExactEvolution, basis_state, bloch_vectors, connected, fidelity, half_chain_entropy,
                        z_expectations)
from tfim.io import save
from tfim.models import chain, lieb_robinson_velocity
from tfim.trotter import FastTrotter, two_qubit_depth, two_qubit_gates

N, J = 12, 1.0
HS = [0.5, 1.0, 2.0]
CENTER = N // 2 - 1  # site 5


def nn(zz):
    return np.array([np.mean([m[i, i + 1] for i in range(N - 1)]) for m in zz])


def dynamics():
    lat = chain(N)
    t = np.round(np.arange(0, 10.0001, 0.05), 4)
    out = {}
    for h in HS:
        ev = ExactEvolution(lat, J, h)
        st = ev.states(basis_state(N), t)
        z, zz = z_expectations(st, N)
        C = connected(z, zz)
        loc = ev.states(basis_state(N, (CENTER,)), t)
        zl, zzl = z_expectations(loc, N)
        out[str(h)] = {
            "mz": z.mean(1), "z": z, "cnn": nn(zz), "entropy": half_chain_entropy(st, N),
            "bloch": bloch_vectors(st[::2], N),            # every 0.1 for the 3D animation
            "corr_center": C[:, CENTER, :],                 # connected <Z_c Z_j> - <Z_c><Z_j>
            "corr_dist": [[float(np.mean([C[k, i, i + d] for i in range(N - d)])) for d in range(N)] for k in range(len(t))],
            "local_z": zl, "local_bloch": bloch_vectors(loc[::2], N),
            "v_lr": lieb_robinson_velocity(J, h),
        }
    return {"t": t, "t_bloch": t[::2], "by_h": out}


def trotter_study(h=1.0, T=5.0):
    """Error at fixed final time T against step size, for orders 1, 2, 4."""
    lat = chain(N)
    fast = FastTrotter(lat, J, h)
    ev = ExactEvolution(lat, J, h)
    psi0 = basis_state(N)
    res = {}
    steps_list = sorted(set(int(round(x)) for x in np.geomspace(3, 400, 26)))
    for order in (1, 2, 4):
        rows = []
        for n in steps_list:
            if order == 4 and n > 200:
                continue
            dt = T / n
            traj = np.array(fast.trajectory(psi0, order, dt, n))
            ex = ev.states(psi0, np.arange(n + 1) * dt)
            zt, zzt = z_expectations(traj, N)
            ze, zze = z_expectations(ex, N)
            rows.append({
                "steps": n, "dt": dt,
                "infidelity": float(1 - fidelity(traj[-1], ex[-1])),
                "err_mz": float(np.max(np.abs(zt.mean(1) - ze.mean(1)))),
                "err_cnn": float(np.max(np.abs(nn(zzt) - nn(zze)))),
                "gates_2q": two_qubit_gates(lat, order, dt, n),
                "depth_2q": two_qubit_depth(lat, order, dt, n),
            })
        res[str(order)] = rows
    # cheapest circuit that reaches each accuracy target
    targets = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]
    best = {}
    for order, rows in res.items():
        best[order] = [min((r["gates_2q"] for r in rows if r["err_cnn"] <= eps), default=None) for eps in targets]
    return {"h": h, "T": T, "orders": res, "targets": targets, "cheapest": best}


def trotter_map(h=1.0, T=20.0):
    """|error| of <Z_i Z_i+1> over time for a range of (large) step sizes: the Trotter threshold."""
    lat = chain(N)
    fast = FastTrotter(lat, J, h)
    ev = ExactEvolution(lat, J, h)
    psi0 = basis_state(N)
    dts = np.round(np.linspace(0.05, 1.6, 32), 4)
    tgrid = np.round(np.arange(0, T + 1e-9, 0.2), 4)
    out = {}
    for order in (1, 2):
        M = []
        for dt in dts:
            n = int(np.floor(T / dt + 1e-9))
            traj = np.array(fast.trajectory(psi0, order, dt, n))
            ts = np.arange(n + 1) * dt
            ex = ev.states(psi0, ts)
            e = np.abs(nn(z_expectations(traj, N)[1]) - nn(z_expectations(ex, N)[1]))
            idx = np.clip(np.searchsorted(ts, tgrid, side="right") - 1, 0, n)
            M.append(e[idx])
        out[str(order)] = np.array(M)
    return {"h": h, "dt": dts, "t": tgrid, "err": out}


if __name__ == "__main__":
    save("level1.json", {"N": N, "J": J, "hs": HS, "center": CENTER, "dynamics": dynamics(),
                         "trotter": trotter_study(), "trotter_map": trotter_map()}, digits=4)
