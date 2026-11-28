"""Level 3 control experiment: is SQD's accuracy coming from the quantum samples?

With enough shots, noisy samples on a 20-qubit chain cover every determinant,
and then "SQD" is just exact diagonalisation (FCI). The fair comparison is at a
fixed subspace size. For each sampler we rank the alpha (= beta) strings by how
often they appear, keep the top k, and diagonalise H in the k x k product space:

  * oracle       ranked by the exact FCI weight (best possible ranking)
  * LUCJ ideal   ranked by noiseless LUCJ samples
  * LUCJ noisy   ranked by samples with the FakeKingston-calibrated noise model
  * uniform      random order (a sampler that knows nothing)
  * CISD-like    ranked by excitation level from HF, then orbital energy (no quantum input)

Usage: python scripts/run_sqd_dimscan.py  -> data/sqd_h10_dimscan.json
"""

import json
from math import comb
from pathlib import Path

import ffsim
import numpy as np
from pyscf import fci
from pyscf.fci import cistring
from qiskit_addon_sqd.fermion import solve_sci
from qiskit_ibm_runtime.fake_provider import FakeKingston

from qpes import build_geometry, build_setup
from qpes.sqd import device_fidelity, lucj_circuit, sample_lucj

ROOT = Path(__file__).resolve().parents[1]
SHOTS = 100_000
READOUT = 0.01


def string_counts(bits: np.ndarray, norb: int, n_el: int) -> dict[int, float]:
    """Spin-symmetrised frequency of each alpha/beta string with the right Hamming weight."""
    w = 1 << np.arange(norb)                          # qiskit order: last column is orbital 0
    out: dict[int, float] = {}
    for half in (bits[:, norb:], bits[:, :norb]):     # alpha, beta
        h = half[:, ::-1]
        ok = h.sum(axis=1) == n_el
        vals, cnt = np.unique(h[ok].astype(np.int64) @ w, return_counts=True)
        for v, c in zip(vals, cnt):
            out[int(v)] = out.get(int(v), 0) + float(c)
    return out


def ranked(scores: dict[int, float], all_strs: np.ndarray, rng) -> np.ndarray:
    """All strings, by decreasing score; unseen strings come last in random order."""
    seen = sorted(scores, key=lambda s: -scores[s])
    rest = [s for s in rng.permutation(all_strs) if s not in scores]
    return np.array(seen + rest, dtype=np.int64)


def main():
    backend = FakeKingston()
    out = {"molecule": "H10", "basis": "sto-3g", "shots": SHOTS, "points": []}
    for f in sorted((ROOT / "data" / "lucj").glob("h10_r*.json")):
        d = json.loads(f.read_text())
        s = build_setup(build_geometry("Hchain", n=10, r=d["r"]), "sto-3g")
        norb, (na, nb) = s.n_orbitals, s.num_particles
        pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(norb)])
        op = ffsim.UCJOpSpinBalanced.from_parameters(np.array(d["params"]), norb=norb, n_reps=d["n_reps"],
                                                     interaction_pairs=pairs, with_final_orbital_rotation=True)
        fid, n2q = device_fidelity(lucj_circuit(s, op), backend)
        all_strs = np.asarray(cistring.make_strings(range(norb), na), dtype=np.int64)
        rng = np.random.default_rng(0)

        e0, civec = fci.direct_spin1.kernel(s.h1, s.h2, norb, (na, nb), conv_tol=1e-12)
        wa = (np.abs(civec) ** 2).sum(axis=1) + (np.abs(civec) ** 2).sum(axis=0)
        orders = {"oracle": all_strs[np.argsort(-wa, kind="stable")]}
        orders["lucj_ideal"] = ranked(string_counts(sample_lucj(s, op, SHOTS, seed=11), norb, na), all_strs, rng)
        noisy = sample_lucj(s, op, SHOTS, seed=12, fidelity=fid, readout_error=READOUT)
        orders["lucj_noisy"] = ranked(string_counts(noisy, norb, na), all_strs, rng)
        orders["uniform"] = rng.permutation(all_strs)
        mo = s.mf.mo_energy[:norb]  # H10/STO-3G: all orbitals are active
        hf = (1 << na) - 1
        exc = np.array([bin(x & ~hf).count("1") for x in all_strs])
        en = np.array([sum(mo[i] for i in range(norb) if x >> i & 1) for x in all_strs])
        orders["cisd_like"] = all_strs[np.lexsort((en, exc))]

        ks = sorted({k for k in [1, 6, 11, 16, 26, 36, 51, 76, 101, 126, 151, 201, len(all_strs)] if k <= len(all_strs)})
        pt = {"r": d["r"], "fci": d["fci"], "hf": d["hf"], "lucj_vqe": d["energy"], "fidelity": fid,
              "n_2q_device": n2q, "fci_dim": comb(norb, na) * comb(norb, nb), "k": ks, "dim": [k * k for k in ks],
              "seen_strings": {m: int(len(string_counts(b, norb, na))) for m, b in [("lucj_noisy", noisy)]}}
        for name, order in orders.items():
            es = []
            for k in ks:
                sub = np.sort(order[:k])
                r = solve_sci((sub, sub), s.h1, s.h2, norb, (na, nb), spin_sq=0.0)
                es.append(float(r.energy + s.e_core))
            pt[name] = es
            print(f"r={d['r']} {name:10s} " + " ".join(f"{1e3 * (e - d['fci']):7.2f}" for e in es), flush=True)
        out["points"].append(pt)
    (ROOT / "data" / "sqd_h10_dimscan.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
