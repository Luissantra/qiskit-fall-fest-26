"""Nivel avanzado: Ising pateado (Floquet) en los 127 qubits heavy-hex de un procesador Eagle (FakeKyiv).

python scripts/run_level3.py scan     <Z_62> vs theta_h and depth: reference, noisy, mitigated
python scripts/run_level3.py mz       <M_z> exact up to 5 steps (mean of the 127 <Z_q>), noisy, mitigated
python scripts/run_level3.py maps     per-qubit <Z_q> for the 3D view
No real hardware: the "device" is the calibration of FakeKyiv turned into a Pauli-twirled noise model,
propagated exactly in the Heisenberg picture (validated against Aer in tests/test_pauliprop.py).
"""

import sys
import time
import warnings

import numpy as np

from tfim import mitigation as mt
from tfim import noisy as nz
from tfim.io import save
from tfim.kicked import (amplified_noise, backward_lightcone, device_lattice, learned_model, magnetization,
                         noise_from_backend, trajectory, z_observable)

warnings.filterwarnings("ignore")
STEPS = 20
THETAS = np.linspace(0, np.pi / 2, 17)
PEA = [1.0, 1.5, 2.0, 3.0]
FOLD = [1, 3, 5]
SHOTS = 10_000
LEARN_ERR = 0.10
Q = 62


def setup():
    b = nz.load_backend("FakeKyiv")
    lat = device_lattice(b)
    nm = noise_from_backend(b, lat)
    return b, lat, nm


def mitigate(noisy_by_lam, raw_ro, n_avg, rng, lams, n_draw=300):
    """Simulated estimates with shot noise: raw, TREX and ZNE (exponential and linear) with 1-sigma errors.

    noisy_by_lam: true noisy expectation (no readout error) at each lam, shape (L, D)
    raw_ro: same at lam = 1 with the readout error, shape (D,)
    Shot noise: sigma^2 = (1 - <Z>^2) / (n_avg * SHOTS) per estimate (Z-strings averaged over n_avg
    qubits are treated as independent), divided by the readout attenuation for TREX.
    """
    v = np.asarray(noisy_by_lam)
    att = np.where(np.abs(v[0]) > 1e-12, raw_ro / np.where(np.abs(v[0]) > 1e-12, v[0], 1), 1.0)
    att = np.clip(np.abs(att), 0.5, 1.0)
    sig_raw = np.sqrt(np.clip(1 - raw_ro ** 2, 0, 1) / (n_avg * SHOTS))
    sig = np.sqrt(np.clip(1 - (v * att) ** 2, 0, 1) / (n_avg * SHOTS)) / att
    draws = v[None] + sig[None] * rng.standard_normal((n_draw,) + v.shape)
    out = {"raw": raw_ro, "raw_err": sig_raw, "trex": v[0], "trex_err": sig[0]}
    for model in ("exponential", "linear"):
        z = np.array([[mt.extrapolate(lams, d[:, k], model) for k in range(v.shape[1])] for d in draws])
        point = np.array([mt.extrapolate(lams, v[:, k], model) for k in range(v.shape[1])])
        out[f"zne_{model}"] = point
        out[f"zne_{model}_err"] = z.std(0)
    return out


def run_observable(name, obs_fn, lat, nm, learned, eps_ref, eps_noisy, exact_steps, rng, n_avg):
    rows = []
    for th in THETAS:
        t0 = time.time()
        row = {"theta": th}
        refs = {}
        for e in eps_ref:
            refs[str(e)] = trajectory(obs_fn(), lat, th, STEPS, eps=e)
        row["ref"] = {k: {"value": r["value"], "terms": r["terms"]} for k, r in refs.items()}
        if exact_steps:
            ex = trajectory(obs_fn(), lat, th, exact_steps, eps=0.0, max_terms=10_000_000)
            row["exact"] = {"value": ex["value"], "terms": ex["terms"]}
        pea = [trajectory(obs_fn(), lat, th, STEPS, noise=amplified_noise(nm, learned, lam), eps=eps_noisy) for lam in PEA]
        fold = [pea[0]] + [trajectory(obs_fn(), lat, th, STEPS, noise=nm, fold=f, eps=eps_noisy) for f in FOLD[1:]]
        row["noisy"] = {"pea": [p["value"] for p in pea], "fold": [f["value"] for f in fold],
                        "raw_readout": pea[0]["with_readout"], "terms": pea[0]["terms"]}
        row["pea"] = mitigate([p["value"] for p in pea], pea[0]["with_readout"], n_avg, rng, PEA)
        row["fold"] = mitigate([f["value"] for f in fold], pea[0]["with_readout"], n_avg, rng, FOLD)
        rows.append(row)
        best = refs[str(eps_ref[-1])]["value"]
        print(f"{name} theta={th:.3f} {time.time() - t0:6.1f}s  ref@5 {best[5]:+.3f} ref@20 {best[20]:+.4f} "
              f"raw@20 {row['pea']['raw'][20]:+.4f} zne@20 {row['pea']['zne_exponential'][20]:+.4f}", flush=True)
    return rows


def run_scan():
    b, lat, nm = setup()
    learned = learned_model(nm, LEARN_ERR, seed=1)
    rng = np.random.default_rng(42)
    info = {"backend": b.name, "n": lat.n, "edges": lat.edges, "layers": lat.layers,
            "p2_median": float(np.median(list(nm["p2"].values()))), "p1_median": float(np.median(list(nm["p1"].values()))),
            "readout_median": float(np.median(list(nm["readout"].values()))),
            "idle_median": float(np.median([sum(v) for v in nm["idle"].values()])), "gate_duration_ns": nm["gate_duration"] * 1e9}
    z = run_observable("Z62", lambda: z_observable(lat.n, [Q]), lat, nm, learned, [1e-3, 1e-4], 3e-5, 5, rng, 1)
    save("level3_z62.json", {"device": info, "thetas": THETAS, "steps": STEPS, "pea": PEA, "fold": FOLD, "shots": SHOTS,
                             "learn_err": LEARN_ERR, "qubit": Q, "rows": z,
                             "lightcone": [len(c) for c in backward_lightcone(lat, [Q], STEPS)]})


MZ_STEPS = 5


def _mz_one(args):
    """Exact and noisy <Z_q> for one qubit, up to MZ_STEPS (no truncation in the reference)."""
    q, th = args
    b, lat, nm = setup()
    learned = learned_model(nm, LEARN_ERR, seed=1)
    obs = lambda: z_observable(lat.n, [q])
    ex = trajectory(obs(), lat, th, MZ_STEPS, eps=0.0, max_terms=10_000_000)["value"]
    pea = [trajectory(obs(), lat, th, MZ_STEPS, noise=amplified_noise(nm, learned, lam), eps=1e-7) for lam in PEA]
    fold = [trajectory(obs(), lat, th, MZ_STEPS, noise=nm, fold=f, eps=1e-7)["value"] for f in FOLD[1:]]
    return ex, [p["value"] for p in pea], [pea[0]["value"]] + fold, pea[0]["with_readout"]


def run_mz(workers: int = 2):
    """<M_z> = mean of the 127 <Z_q>, exact (untruncated) up to 5 steps, for every other theta."""
    from multiprocessing import Pool

    b, lat, nm = setup()
    rng = np.random.default_rng(43)
    rows = []
    with Pool(workers) as pool:
        for th in THETAS[::2]:
            t0 = time.time()
            res = pool.map(_mz_one, [(q, th) for q in range(lat.n)])
            ex = np.mean([r[0] for r in res], axis=0)
            pea = np.mean([r[1] for r in res], axis=0)
            fold = np.mean([r[2] for r in res], axis=0)
            ro = np.mean([r[3] for r in res], axis=0)
            rows.append({"theta": th, "ref": {"exact": {"value": ex}}, "exact": {"value": ex},
                         "noisy": {"pea": pea, "fold": fold, "raw_readout": ro},
                         "pea": mitigate(pea, ro, lat.n, rng, PEA), "fold": mitigate(fold, ro, lat.n, rng, FOLD),
                         "per_qubit_exact": [r[0][-1] for r in res]})
            print(f"Mz theta={th:.3f} {time.time() - t0:.0f}s exact@5 {ex[-1]:+.4f} raw {ro[-1]:+.4f} zne {rows[-1]['pea']['zne_exponential'][-1]:+.4f}", flush=True)
    save("level3_mz.json", {"thetas": THETAS[::2], "steps": MZ_STEPS, "pea": PEA, "fold": FOLD, "shots": SHOTS,
                            "learn_err": LEARN_ERR, "rows": rows})


def run_maps(thetas=(np.pi / 8, np.pi / 4, 3 * np.pi / 8)):
    b, lat, nm = setup()
    out = []
    for th in thetas:
        t0 = time.time()
        ideal = np.array([trajectory(z_observable(lat.n, [q]), lat, th, STEPS, eps=1e-3)["value"] for q in range(lat.n)]).T
        noisy = np.array([trajectory(z_observable(lat.n, [q]), lat, th, STEPS, noise=nm, eps=3e-4)["with_readout"]
                          for q in range(lat.n)]).T
        out.append({"theta": th, "ideal": ideal, "noisy": noisy})
        print(f"maps theta={th:.3f} {time.time() - t0:.0f}s", flush=True)
    import rustworkx as rx
    from tfim.models import coupling_graph
    dist = dict(rx.dijkstra_shortest_path_lengths(coupling_graph(b), Q, lambda e: 1.0))
    save("level3_maps.json", {"n": lat.n, "edges": lat.edges, "maps": out,
                              "lightcone": backward_lightcone(lat, [Q], STEPS), "qubit": Q,
                              "dist": [float(dist[q]) if q in dist else 0.0 for q in range(lat.n)]}, digits=4)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["scan", "mz", "maps"]:
        {"scan": run_scan, "mz": run_mz, "maps": run_maps}[w]()
