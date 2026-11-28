# Molecular potential energy surfaces with Qiskit

BasQ Qiskit Fall Fest 2026, **Challenge 1** (ground-state energies with VQE).

The goal is an interactive 3D potential energy surface where every layer can be
trusted: Hartree-Fock, VQE-UCCSD, SQD and exact references computed on the same
Hamiltonian, plus points measured on IBM Quantum hardware with error bars.

| Level | What | Status |
|---|---|---|
| 1 | HeH⁺ potential energy curve | ✅ done |
| 2 | LiH / BeH₂ with fewer quantum resources, 2D BeH₂ surface, noisy simulation | ✅ done |
| 3 | Strong correlation: H₆ chain animation, SQD on a 20-qubit H₁₀ chain | ✅ done |
| HW | IBM Quantum hardware runs | not yet (everything so far is simulated) |

**Everything is on one interactive page**: [`docs/index.html`](docs/index.html) (loads Plotly and
3Dmol from a CDN). `python scripts/build_site.py --inline` writes a self-contained offline
version to `dist/index.html` (run `scripts/fetch_vendor.sh` first).

## Level 1: HeH⁺

`python scripts/run_heh_plus.py`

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
   changes with r, which overestimates D<sub>e</sub> by 0.22 eV.

## Level 2: fewer resources, a 2D surface, and noise

`python scripts/run_resources.py`, `python scripts/run_beh2_surface.py`, `python scripts/run_noisy.py`

**Resource reduction** (STO-3G; two-qubit gates after routing on the FakeKingston Heron r2
heavy-hex device, `optimization_level=3`):

| Step | LiH qubits | LiH 2q gates | BeH₂ qubits | BeH₂ 2q gates |
|---|---|---|---|---|
| Full space, JW, UCCSD | 12 | 9,553 | 14 | 23,639 |
| + frozen core | 10 | 1,486 | 12 | 9,553 |
| + parity, 2-qubit reduction | 8 | 1,478 | 10 | 8,740 |
| + Z₂ symmetry tapering | 6 | 345 | 7 | 944 |
| + ADAPT-VQE (gradient < 0.01) | 6 | **335** | 7 | **845** |

That is 29× fewer gates for LiH and 28× for BeH₂, with the BeH₂ error still 0.73 mHa
against the full-space FCI (target: 1.6 mHa). Tapering with JW instead of parity gives
the same qubit count and needs fewer shots, because more Pauli terms commute qubit-wise.

**BeH₂ surface**: 36 bond lengths × 23 angles = 828 geometries, CAS(4,6) of STO-3G, with
HF, CCSD, CCSD(T), VQE-UCCSD and FCI at every point. VQE-UCCSD is within chemical accuracy
on 61 % of the surface; its error peaks at intermediate stretch (2–2.7 Å), where the
two Be–H bonds break together.

**Noise** (Aer with the FakeKingston noise model, one circuit per qubit-wise commuting
group, bootstrap error bars). On HeH⁺ (4 qubits), the mean error drops from 67.8 mHa (raw)
to 44.2 mHa (TREX readout mitigation) and to 6.6 mHa (TREX + zero-noise extrapolation).
LiH (6 qubits, 322 two-qubit gates) fails even with mitigation: 645 → 404 → 114 mHa. At
that depth the noise is too large for VQE energies, which motivates level 3.

**What we learned**

4. **Warm starts are not enough on a surface.** A single scan warm-started from the
   neighbouring geometry got stuck in local minima up to 18 mHa too high. Taking the
   lowest of the HF start, the neighbour and 4 random restarts cut the maximum error
   from 13.5 to 6.7 kcal/mol, and the in-accuracy share from 36 % to 61 %. VQE is
   variational, so "keep the lowest" never peeks at the exact answer.
5. **Tapering is the big win, ADAPT the small one.** Z₂ tapering removes most gates
   (it shrinks the excitation pool too); ADAPT trims a further 3–10 %.

## Level 3: strong correlation

`python scripts/run_chain.py`, `python scripts/train_lucj_h10.py R`, `python scripts/run_sqd_h10.py`, `python scripts/run_sqd_dimscan.py`

**H₆ chain (12 qubits).** As the chain is stretched from 0.5 to 3 Å, the number of
effectively unpaired electrons (Head-Gordon index from the exact wavefunction) rises
from 0.12 to 5.97. The page animates the chain in 3D, with the unpaired-electron
density as an isosurface and bonds drawn by their Mayer index. CCSD(T) becomes
non-variational (−54 mHa) and then stops converging beyond 2 Å; VQE-UCCSD stays
variational, with an error that peaks at ~10 mHa around 1.8 Å.

**SQD on H₁₀ (20 qubits, 63,504 determinants).** A LUCJ circuit (2 layers) is trained
with ffsim's linear method at r = 1.0, 1.5 and 2.0 Å, then sampled; `qiskit-addon-sqd`
diagonalises H in the subspace of the samples, with configuration recovery. Noisy
samples use a model calibrated on FakeKingston: a shot is ideal with probability equal to
the routed circuit's estimated fidelity (7.9 %, 908 two-qubit gates), otherwise
random, plus 1 % readout flips.

| r (Å) | HF | LUCJ energy alone | CCSD(T) | SQD, 10k ideal shots | SQD, 100k ideal shots (subspace) |
|---|---|---|---|---|---|
| 1.0 | 165.9 | 15.9 | 0.1 | 7.5 | 1.0 (36 %) |
| 1.5 | 401.4 | 30.5 | -29.3 | 7.3 | 0.1 (99 %) |
| 2.0 | 791.7 | 11.1 | -140.2 | 0.0 | 0.0 (100 %) |

Errors in mHa against FCI; negative means below the exact energy (non-variational).

**What we learned**

6. **SQD beats the ansatz that feeds it.** With ideal samples, SQD goes well below the
   LUCJ variational energy, and reaches chemical accuracy at equilibrium with a subspace
   that is a fraction of the full space (1.0 mHa with 36 % of it at 1.0 Å). When the chain
   is stretched, the samples spread out and 100k shots already cover almost the whole
   space, so H₁₀/STO-3G is too small to show SQD's scaling there; that needs a longer
   chain or a larger basis. CCSD(T), meanwhile, falls 29 and 140 mHa *below* the exact
   energy at 1.5 and 2.0 Å.
7. **Noisy SQD "reaches FCI" for the wrong reason.** With a fidelity of a few percent,
   most shots are random bitstrings. After configuration recovery they cover the whole
   space, so the diagonalisation is just FCI. On a 20-qubit problem that is cheap. It
   would not be on a 100-qubit one.
8. **The fair test fixes the subspace size.** Ranking strings by how often each sampler
   produces them and keeping the top k:

   | Top 126 strings per spin (25 % of the space) | r = 1.0 Å | r = 1.5 Å | r = 2.0 Å |
   |---|---|---|---|
   | Oracle (exact FCI weights) | 1.4 | 25.2 | 129.6 |
   | LUCJ, ideal | 2.0 | 24.3 | 135.6 |
   | LUCJ, Heron noise | 17.3 | 65.7 | 185.6 |
   | CISD-like (classical) | 2.0 | 25.6 | 131.0 |
   | Uniform random | 128.0 | 334.8 | 669.4 |

   Ideal LUCJ samples are close to the oracle (ranking by exact FCI weight). Noise
   costs a lot at a fixed size; uniform sampling is useless. A classical
   "CISD-like" ranking (by excitation level from HF) is competitive, so the quantum
   advantage of SQD has to be shown against such a baseline, not against random.

## The circuits

`python scripts/export_circuits.py` exports the circuits the pipeline builds, with
their optimised parameters, to `data/circuits.json`; the site draws them as SVG.

* **HeH⁺ / STO-3G, VQE-UCCSD (level 1)**: 4 qubits (Jordan-Wigner), a Hartree-Fock state
  and 3 excitation operators (two singles, one double). Compiled to CX and rotations it has
  22 CX and depth 27.
* **H₁₀ / STO-3G, LUCJ (level 3)**: 20 qubits, Hartree-Fock, then two layers of
  orbital rotation K, diagonal Coulomb evolution J and K†, then a final orbital rotation:
  450 Givens rotations and 56 controlled phases, with interactions only between
  neighbouring orbitals.

## How it works

```
geometry (molecules.py) → PySCF RHF + active-space integrals (hamiltonian.py)
  → Qiskit Nature mapping: JW / parity / Z2 tapering (mapping.py)
  → solvers (solvers.py): HF, FCI, CCSD(T), CASSCF/NEVPT2 | VQE-UCCSD
  → resources.py (routed gate counts), noisy.py (Aer noise, TREX, ZNE), sqd.py (LUCJ, SQD)
  → cached scans (scan.py, cache.py) → analysis.py (r_e, D_e, ω_e)
  → web/site.template.html + scripts/build_site.py (Plotly + 3Dmol single page)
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
