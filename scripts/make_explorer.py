"""Build the interactive 3D surface explorer (docs/beh2_explorer.html).

Reads data/beh2_surface.json, or with --partial assembles whatever cache shards
exist (useful to preview while the surface is still being computed).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [  # dark-mode categorical steps, fixed order; FCI is the reference
    {"key": "fci", "name": "FCI (exact)", "color": "#338ced"},
    {"key": "vqe_uccsd", "name": "VQE-UCCSD", "color": "#e76624"},
    {"key": "ccsd_t", "name": "CCSD(T)", "color": "#00a888"},
    {"key": "ccsd", "name": "CCSD", "color": "#d28e05"},
    {"key": "hf", "name": "Hartree-Fock", "color": "#9c9c9c"},
]


def from_shards() -> dict:
    rows = []
    for f in sorted((ROOT / "data" / "beh2_surface").glob("*.jsonl")):
        rows += [json.loads(line)["result"] for line in f.read_text().splitlines() if line.strip()]
    R = sorted({row["params"]["r"] for row in rows})
    A = sorted({row["params"]["angle"] for row in rows})
    grid = {m["key"]: np.full((len(A), len(R)), np.nan) for m in METHODS}
    for row in rows:
        i, j = A.index(row["params"]["angle"]), R.index(row["params"]["r"])
        for k in grid:
            grid[k][i, j] = row.get(k, np.nan)
    return {"r": R, "angle": A, "energies": {k: v.tolist() for k, v in grid.items()}}


def main():
    data = from_shards() if "--partial" in sys.argv else json.loads((ROOT / "data" / "beh2_surface.json").read_text())
    methods = [m for m in METHODS if m["key"] in data["energies"]]
    # NaN is not valid JSON: encode as null
    blob = json.dumps(data, allow_nan=True).replace("NaN", "null")
    html = (ROOT / "web" / "pes_explorer.template.html").read_text()
    html = html.replace("__DATA__", blob).replace("__METHODS__", json.dumps(methods))
    if "--inline" in sys.argv:  # self-contained, works offline (needs scripts/fetch_vendor.sh)
        for tag, f in (('<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>', "plotly.min.js"),
                       ('<script src="https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"></script>',
                        "3Dmol-min.js")):
            js = (ROOT / "web" / "vendor" / f).read_text()
            html = html.replace(tag, "<script>" + js.replace("</script>", "<\\/script>") + "</script>")
    out = ROOT / ("dist" if "--inline" in sys.argv else "docs") / "beh2_explorer.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print("wrote", out, f"({len(data['angle'])} angles x {len(data['r'])} bond lengths)")


if __name__ == "__main__":
    main()
