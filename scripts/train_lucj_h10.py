"""Train the LUCJ sampling circuit for the H10 chain at a few spacings (linear method, ffsim).

Usage: python scripts/train_lucj_h10.py R   -> data/lucj/h10_r{R}.json
"""

import json
import sys
import time
from pathlib import Path

from qpes import build_geometry, build_setup
from qpes.solvers import fci_energy
from qpes.sqd import train_lucj

ROOT = Path(__file__).resolve().parents[1]
r = float(sys.argv[1])
s = build_setup(build_geometry("Hchain", n=10, r=r), "sto-3g")
t = time.time()
op, e, x = train_lucj(s, n_reps=2, maxiter=12)
f = fci_energy(s)
out = {"r": r, "n_reps": 2, "energy": e, "fci": f, "hf": s.e_hf, "params": list(map(float, x)),
       "runtime_s": time.time() - t}
(ROOT / "data" / "lucj" / f"h10_r{r:.2f}.json").write_text(json.dumps(out))
print(f"r={r}: LUCJ error {1e3 * (e - f):.2f} mHa in {time.time() - t:.0f} s")
