"""Nivel intermedio: la cadena de 12 espines bajo el ruido de un procesador Heron (FakeKingston) y su mitigación.

python scripts/run_level2.py chain      raw / TREX / ZNE a lo largo del tiempo   (~20 min)
python scripts/run_level2.py budget     error total contra número de pasos       (~5 min)
python scripts/run_level2.py dd         desacoplamiento dinámico                  (~3 min)
No real hardware is used: everything is Aer with the device's calibration.
"""

import json
import sys
import time
import warnings

import numpy as np

from tfim import mitigation as mt
from tfim import noisy as nz
from tfim.exact import ExactEvolution, basis_state, z_expectations
from tfim.io import DATA, _clean, save
from tfim.models import chain
from tfim.trotter import FastTrotter, two_qubit_gates

warnings.filterwarnings("ignore")
N, J, H = 12, 1.0, 1.0
ORDER, DT, STEPS = 2, 0.25, 16
FOLDS = [1, 3, 5]
CFG = nz.RunConfig(shots=4096, randomizations=32)
TRAJ = 8  # noise trajectories per randomisation (256 per circuit)


def nn_mean(zz):
    return float(np.mean([zz[i, i + 1] for i in range(N - 1)]))


def setup():
    b = nz.load_backend("FakeKingston")
    line = nz.best_line(b, N)
    sl = nz.DeviceSlice(b, line)
    info = {"backend": b.name, "layout": line,
            "cz_error": [nz.edge_error(b, a, c) for a, c in zip(line, line[1:])],
            "readout_error": [nz.readout_error(b, q) for q in line],
            "t1_us": [b.qubit_properties(q).t1 * 1e6 for q in line],
            "t2_us": [b.qubit_properties(q).t2 * 1e6 for q in line]}
    return b, line, sl, info


def summarize(z, zz):
    return {"z": z, "zz_nn": [zz[i, i + 1] for i in range(N - 1)], "mz": float(np.mean(z)), "cnn": nn_mean(zz)}


def stats(shots, cal=None):
    """Mean and bootstrap error of (Mz, Cnn) with or without TREX."""
    def f(m, c=None):
        z, zz = m
        if c is not None:
            z, zz = mt.trex(z, c[0]), mt.trex(zz, c[1])
        return np.array([np.mean(z), nn_mean(zz)])
    lst = [shots] + ([cal] if cal is not None else [])
    return nz.bootstrap(f, lst)


def run_chain():
    b, line, sl, info = setup()
    lat = chain(N)
    rng = np.random.default_rng(2026)
    t = np.arange(STEPS + 1) * DT
    ex = ExactEvolution(lat, J, H).states(basis_state(N), np.linspace(0, t[-1], 161))
    ze, zze = z_expectations(ex, N)
    tr = np.array(FastTrotter(lat, J, H).trajectory(basis_state(N), ORDER, DT, STEPS))
    zt, zzt = z_expectations(tr, N)
    cal = nz.trex_calibration(sl, CFG, rng)
    raw_cfg = nz.RunConfig(**{**CFG.__dict__, "twirl_gates": False, "trex": False})
    part = DATA / "level2_chain.partial.json"
    rows = json.loads(part.read_text()) if part.exists() else []
    for n in range(len(rows), STEPS + 1):
        rng = np.random.default_rng(2026 + n)  # reproducible per step, so a resumed run is identical
        t0 = time.time()
        dev = nz.to_device(nz.logical_circuits(lat, J, H, ORDER, DT, [n])[0], b, line)
        row = {"step": n, "t": n * DT, "gates_2q": two_qubit_gates(lat, ORDER, DT, n)}
        raw = nz.execute(sl, dev, raw_cfg, rng, trajectories=TRAJ)
        row["raw"] = summarize(*raw.moments())
        row["raw"]["err"] = stats(raw)[1]
        folds = {}
        for f in FOLDS:
            sh = nz.execute(sl, dev, CFG, rng, fold=f, trajectories=TRAJ)
            z, zz = sh.moments()
            zc, zzc = cal.moments()
            m, e = stats(sh, cal)
            folds[f] = {"twirl": summarize(z, zz), "trex": summarize(mt.trex(z, zc), mt.trex(zz, zzc)), "trex_err": e,
                        "_shots": sh}
        row["twirl"] = folds[1]["twirl"]
        row["trex"] = {**folds[1]["trex"], "err": folds[1]["trex_err"]}
        row["folds"] = {str(f): {"mz": folds[f]["trex"]["mz"], "cnn": folds[f]["trex"]["cnn"], "err": folds[f]["trex_err"]}
                        for f in FOLDS}
        for model in ("linear", "exponential", "richardson"):
            zf = np.array([folds[f]["trex"]["z"] for f in FOLDS])
            zzf = np.array([folds[f]["trex"]["zz_nn"] for f in FOLDS])
            z0 = mt.extrapolate_array(FOLDS, zf, model)
            zz0 = mt.extrapolate_array(FOLDS, zzf, model)

            def zne_fn(*ms, model=model):
                vals = []
                for (z, zz) in ms[:-1]:
                    zc, zzc = ms[-1]
                    vals.append([np.mean(mt.trex(z, zc)), nn_mean(mt.trex(zz, zzc))])
                vals = np.array(vals)
                return np.array([mt.extrapolate(FOLDS, vals[:, k], model) for k in range(2)])
            m, e = nz.bootstrap(zne_fn, [folds[f]["_shots"] for f in FOLDS] + [cal], n_boot=100)
            row["zne_" + model] = {"z": z0, "zz_nn": zz0, "mz": float(m[0]), "cnn": float(m[1]), "err": e}
        row["trotter"] = summarize(zt[n], zzt[n])
        rows.append(json.loads(json.dumps(_clean(row, 6))))
        part.write_text(json.dumps(rows))  # resume point
        print(f"step {n:2d}  {time.time() - t0:5.1f}s  Mz exact {zt[n].mean():+.3f} raw {row['raw']['mz']:+.3f} "
              f"trex {row['trex']['mz']:+.3f} zne {row['zne_exponential']['mz']:+.3f} | Cnn trotter {nn_mean(zzt[n]):.3f} "
              f"raw {row['raw']['cnn']:.3f} zne {row['zne_exponential']['cnn']:.3f}", flush=True)
    save("level2_chain.json", {"N": N, "J": J, "h": H, "order": ORDER, "dt": DT, "folds": FOLDS, "shots": CFG.shots,
                               "randomizations": CFG.randomizations, "trajectories": TRAJ * CFG.randomizations,
                               "device": info, "rows": rows,
                               "exact": {"t": np.linspace(0, t[-1], 161), "mz": ze.mean(1),
                                         "cnn": [nn_mean(m) for m in zze], "z": ze}})


def run_budget(T=2.0):
    """Fixed final time: total error (Trotter + noise) against the number of steps."""
    b, line, sl, info = setup()
    lat = chain(N)
    rng = np.random.default_rng(7)
    ex = ExactEvolution(lat, J, H).states(basis_state(N), [T])
    ze, zze = z_expectations(ex, N)
    cal = nz.trex_calibration(sl, CFG, rng)
    out = {}
    for order, ns in ((1, range(1, 13)), (2, range(1, 13)), (4, range(1, 5))):
        rows = []
        for n in ns:
            dt = T / n
            tr = FastTrotter(lat, J, H).trajectory(basis_state(N), order, dt, n)[-1]
            zt, zzt = z_expectations(tr, N)
            dev = nz.to_device(nz.logical_circuits(lat, J, H, order, dt, [n])[0], b, line)
            sh = nz.execute(sl, dev, CFG, rng, trajectories=TRAJ)
            m, e = stats(sh, cal)
            rows.append({"steps": n, "dt": dt, "gates_2q": two_qubit_gates(lat, order, dt, n),
                         "trotter_cnn": nn_mean(zzt[0]), "noisy_cnn": float(m[1]), "noisy_err": float(e[1]),
                         "trotter_mz": float(zt[0].mean()), "noisy_mz": float(m[0])})
            print(order, n, rows[-1], flush=True)
        out[str(order)] = rows
    save("level2_budget.json", {"T": T, "exact_cnn": nn_mean(zze[0]), "exact_mz": float(ze[0].mean()), "orders": out,
                                "device": info})


def run_dd(steps=(8, 16)):
    """Dynamical decoupling with Markovian idle noise (Aer) and with an added coherent detuning."""
    b, line, sl, info = setup()
    lat = chain(N)
    rng = np.random.default_rng(99)
    det_rng = np.random.default_rng(5)
    detuning = {q: float(det_rng.choice([-1, 1]) * det_rng.uniform(20e3, 60e3)) for q in line}
    cal = nz.trex_calibration(sl, CFG, rng)
    rows = []
    for n in steps:
        tr = FastTrotter(lat, J, H).trajectory(basis_state(N), ORDER, DT, n)[-1]
        zt, zzt = z_expectations(tr, N)
        dev = nz.to_device(nz.logical_circuits(lat, J, H, ORDER, DT, [n])[0], b, line)
        sched = nz.schedule_circuit(dev, b)
        dur = sched.duration * b.dt
        idle = sum(i.operation.duration for i in sched.data if i.operation.name == "delay"
                   and sched.find_bit(i.qubits[0]).index in line) * b.dt
        row = {"step": n, "trotter_cnn": nn_mean(zzt[0]), "trotter_mz": float(zt[0].mean()),
               "duration_us": dur * 1e6, "idle_fraction": idle / (dur * N)}
        for label, det in (("markov", None), ("coherent", detuning)):
            for dd in (None, "XX"):
                cfg = nz.RunConfig(**{**CFG.__dict__, "dd": dd, "detuning": det})
                sh = nz.execute(sl, dev, cfg, rng, trajectories=TRAJ)
                m, e = stats(sh, cal)
                row[f"{label}_{dd or 'none'}"] = {"mz": float(m[0]), "cnn": float(m[1]), "err": e}
        rows.append(row)
        print(row, flush=True)
    save("level2_dd.json", {"rows": rows, "detuning_hz": detuning, "device": info})


if __name__ == "__main__":
    what = sys.argv[1:] or ["chain", "budget", "dd"]
    for w in what:
        {"chain": run_chain, "budget": run_budget, "dd": run_dd}[w]()
