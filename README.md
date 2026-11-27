# Molecular potential energy surfaces with Qiskit

BasQ Qiskit Fall Fest 2026, **Challenge 1** (ground-state energies with VQE).

The goal is an interactive 3D potential energy surface where every layer can be
trusted: Hartree-Fock, VQE-UCCSD, SQD and exact references computed on the same
Hamiltonian, plus points measured on IBM Quantum hardware with error bars.

| Level | What | Status |
|---|---|---|
| 1 | HeH⁺ potential energy curve | ✅ done ([interactive page](docs/heh_plus.html)) |
| 2 | LiH / BeH₂ with fewer quantum resources, 2D surface | next |
| 3 | SQD on strongly correlated systems | planned |
| HW | `ibm_basquecountry` runs with error-mitigation ablation | planned |

## Level 1: HeH⁺

`python scripts/run_heh_plus.py && python scripts/make_heh_plus_page.py`

The curve has 54 geometries from 0.45 Å to 8 Å, plus the He + H⁺ limit at 50 Å. VQE-UCCSD
was run in STO-3G (4 qubits), 6-31G (8 qubits) and a cc-pVDZ CAS(2,6) active space
(12 qubits). FCI was run in every basis up to aug-cc-pVQZ.

| Basis | VQE qubits (JW) | r<sub>e</sub> (Å) | D<sub>e</sub> (eV) | ω<sub>e</sub> (cm⁻¹) |
|---|---|---|---|---|
| STO-3G | 4 | 0.9135 | 1.494 | 2744 |
| 6-31G | 8 | 0.7694 | 1.691 | 3272 |
| cc-pVDZ, CAS(2,6) | 12 | 0.7797 | 2.266 | 3372 |
| cc-pVDZ | – | 0.7902 | 1.996 | 3247 |
| cc-pVTZ | – | 0.7756 | 2.040 | 3208 |
| **aug-cc-pVQZ (reference)** | – | **0.7747** | **2.041** | **3214** |

Values are the FCI ones. Wherever VQE was run, it matches FCI to better than 10⁻¹³ Ha at
every geometry, so its r<sub>e</sub>, D<sub>e</sub> and ω<sub>e</sub> are identical.

**What we learned**

1. **The ansatz is not the bottleneck for HeH⁺, the basis set is.** With two electrons
   UCCSD is exact, and HeH⁺ dissociates into closed-shell He + H⁺, so even RHF stays
   qualitatively correct and VQE never loses accuracy along the curve. STO-3G, the
   basis the tutorial uses, puts the minimum 0.14 Å too far out and misses 0.55 eV of
   binding energy.
2. **"Exact" needs the right particle sector.** Diagonalising the whole qubit
   Hamiltonian, as `NumPyMinimumEigensolver` does without a filter, returns −3.015 Ha
   for HeH⁺/STO-3G at 0.774 Å. That is a state with the wrong number of electrons. The true
   2-electron ground state is −2.851 Ha. All references here are FCI in the
   correct (N<sub>α</sub>, N<sub>β</sub>) sector (see `tests/test_pipeline.py`).
3. **Active spaces must be chosen consistently along the surface.** Taking "the 6
   lowest RHF orbitals" of cc-pVDZ gives an exact VQE inside a space whose character
   changes with r, which overestimates D<sub>e</sub> by 0.22 eV. Level 2 addresses this.

## How it works

```
geometry (molecules.py) → PySCF RHF + active-space integrals (hamiltonian.py)
  → Qiskit Nature mapping: JW / parity / Z2 tapering (mapping.py)
  → solvers (solvers.py): HF, FCI, CCSD(T), CASSCF/NEVPT2 | VQE-UCCSD
  → cached scans (scan.py, cache.py) → analysis.py (r_e, D_e, ω_e) → viz.py (Plotly)
```

* **The VQE circuit is the Qiskit Nature `UCCSD` circuit**, the same one that goes to
  hardware. For noiseless optimisation we evaluate it with an exact emulator that
  applies each excitation `exp(-iθ G)` in closed form. Each generator is a sum of
  commuting Pauli strings, so the emulator gives the same state as the circuit;
  `tests/test_pipeline.py` checks this to 10⁻¹⁰. It also gives exact adjoint
  gradients, so L-BFGS-B converges to machine precision.
* VQE is warm-started from the neighbouring geometry and always also tried from
  the HF point, keeping the lower energy, which guards against jumping branches.
* Every result is cached in `data/*.jsonl`, keyed by a hash of geometry, basis,
  active space and method, so scans are reproducible and resumable.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Tested with Python 3.13, Qiskit 2.6, Qiskit Nature 0.8, PySCF 2.15.

Credits: builds on the challenge tutorial by B. Tirado, *Ground-State Energy of a
Molecule with VQE*, BasQ Qiskit Fall Fest 2026.
