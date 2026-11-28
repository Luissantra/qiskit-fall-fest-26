"""Level 3 visual: the H6 chain pulled apart.

For each spacing r: HF, CCSD, CCSD(T), VQE-UCCSD (multi-start) and FCI energies,
plus, from the exact (FCI) wavefunction:
  * natural-orbital occupations and the Head-Gordon number of effectively
    unpaired electrons, N_u = sum_i n_i (2 - n_i), a standard index of
    strong (static) correlation;
  * the unpaired-electron density u(r) = sum_i n_i (2 - n_i) |phi_i(r)|^2 on a
    coarse grid (cube format) for an isosurface on the 3D chain;
  * Mayer bond indices between neighbouring atoms from the correlated 1-RDM.

Usage: python scripts/run_chain.py  -> data/h6_chain.json
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from pyscf import fci
from pyscf.tools import cubegen

from qpes import build_geometry, build_setup
from qpes.solvers import ccsd_energies, vqe_uccsd

ROOT = Path(__file__).resolve().parents[1]
N = 6
R_CURVE = np.round(np.arange(0.5, 3.01, 0.1), 3)
R_FRAMES = np.round(np.arange(0.6, 3.01, 0.2), 3)
GRID = (20, 20, 64)


def correlated_quantities(setup, with_cube: bool):
    mol, mf = setup.mol, setup.mf
    norb, nelec = setup.n_orbitals, setup.num_particles
    e, civec = fci.direct_spin1.kernel(setup.h1, setup.h2, norb, nelec, ecore=setup.e_core, conv_tol=1e-12)
    dm_mo = fci.direct_spin1.make_rdm1(civec, norb, nelec)          # spin-summed, MO basis
    occ, nat = np.linalg.eigh(dm_mo)
    occ, nat = occ[::-1], nat[:, ::-1]
    C = setup.mo_coeff @ nat                                          # natural orbitals (AO)
    w = occ * (2 - occ)
    n_unpaired = float(w.sum())
    dm_ao = setup.mo_coeff @ dm_mo @ setup.mo_coeff.T
    S = mol.intor("int1e_ovlp")
    PS = dm_ao @ S
    labels = mol.ao_labels(fmt=False)
    atom_of = np.array([lab[0] for lab in labels])
    bonds = []
    for a in range(mol.natm - 1):
        ia, ib = atom_of == a, atom_of == a + 1
        bonds.append(float(np.sum(PS[np.ix_(ia, ib)] * PS[np.ix_(ib, ia)].T)))
    # per-atom unpaired electrons (Mulliken partition of the unpaired density matrix)
    Du = (C * w) @ C.T
    DuS = np.diag(Du @ S)
    per_atom = [float(DuS[atom_of == a].sum()) for a in range(mol.natm)]  # Mulliken gross populations
    cube = None
    if with_cube:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "u.cube")
            cubegen.density(mol, path, Du, nx=GRID[0], ny=GRID[1], nz=GRID[2], margin=2.5)
            cube = _compact_cube(Path(path).read_text())
    return float(e), {"occupations": occ.tolist(), "n_unpaired": n_unpaired, "bond_orders": bonds,
                      "unpaired_per_atom": per_atom, "cube": cube}


def _compact_cube(text: str) -> str:
    """Keep the cube header, write values with 3 significant digits (smaller file)."""
    lines = text.splitlines()
    natm = abs(int(lines[2].split()[0]))
    head = lines[: 6 + natm]
    vals = " ".join(lines[6 + natm:]).split()
    body = []
    for k in range(0, len(vals), 6):
        body.append(" ".join(f"{float(v):.2e}" for v in vals[k:k + 6]))
    return "\n".join(head + body) + "\n"


def main():
    out = {"molecule": f"H{N}", "basis": "sto-3g", "n_qubits": 2 * N, "curve": [], "frames": []}
    prev = None
    for r in R_CURVE:
        s = build_setup(build_geometry("Hchain", n=N, r=float(r)), "sto-3g")
        v = vqe_uccsd(s, initial_point=prev, restarts=4)
        prev = v.parameters
        e_fci, q = correlated_quantities(s, with_cube=False)
        cc_ = ccsd_energies(s)
        row = {"r": float(r), "hf": s.e_hf, "fci": e_fci, "vqe_uccsd": v.energy, **cc_,
               "n_unpaired": q["n_unpaired"], "bond_orders": q["bond_orders"]}
        out["curve"].append(row)
        print(f"r={r:.2f}  VQE err {1e3 * (v.energy - e_fci):7.3f} mHa  CCSD(T) err "
              f"{1e3 * (cc_['ccsd_t'] - e_fci):8.3f}  N_u {q['n_unpaired']:.2f}", flush=True)
    for r in R_FRAMES:
        s = build_setup(build_geometry("Hchain", n=N, r=float(r)), "sto-3g")
        _, q = correlated_quantities(s, with_cube=True)
        out["frames"].append({"r": float(r), **q})
    (ROOT / "data" / "h6_chain.json").write_text(json.dumps(out))
    print("wrote data/h6_chain.json", (ROOT / "data" / "h6_chain.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
