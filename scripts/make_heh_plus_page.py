"""Render docs/heh_plus.html (interactive Plotly page) from data/heh_plus_pes.json."""

import json
from pathlib import Path

from qpes.viz import heh_plus_figure, summary_table_html

ROOT = Path(__file__).resolve().parents[1]

CSS = """
body{font-family:Inter,system-ui,sans-serif;color:#191919;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.5}
h1{font-size:26px;margin-bottom:4px} .sub{color:#666}
table{border-collapse:collapse;margin:16px 0;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:6px 12px;border-bottom:1px solid #e6e6e6;text-align:right} th:first-child,td:first-child,
th:nth-child(2),td:nth-child(2){text-align:left} th{color:#666;font-weight:600}
.callout{background:#f6f8fb;border-left:3px solid #257de0;padding:10px 16px;margin:16px 0}
"""


def main():
    data = json.loads((ROOT / "data" / "heh_plus_pes.json").read_text())
    fig = heh_plus_figure(data)
    c = data["curves"]
    vq = c["6-31g"]
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>HeH+ potential energy curve</title><style>{CSS}</style></head><body>
<h1>HeH⁺ potential energy curve</h1>
<p class="sub">BasQ Qiskit Fall Fest 2026, Challenge 1, level 1. Noiseless VQE-UCCSD against exact diagonalisation (FCI) in the same basis, and FCI in a large basis as the physical reference.</p>
<div class="callout"><b>Result.</b> VQE-UCCSD reproduces FCI to {vq['vqe_max_abs_error']:.0e} Ha at every one of the {len(vq['r'])} geometries,
from compressed bonds to dissociation. For two electrons UCCSD is exact, and HeH⁺ dissociates into closed-shell He + H⁺,
so the ansatz never loses accuracy along the curve. The error that matters is the <b>basis set</b>: STO-3G puts the minimum at
{c['sto-3g']['summary']['fci']['r_e']:.3f} Å instead of {c['aug-cc-pvqz']['summary']['fci']['r_e']:.3f} Å and underestimates D<sub>e</sub> by
{c['aug-cc-pvqz']['summary']['fci']['D_e_eV'] - c['sto-3g']['summary']['fci']['D_e_eV']:.2f} eV.</div>
{fig.to_html(full_html=False, include_plotlyjs='cdn')}
<h2>Spectroscopic constants</h2>
<p>D<sub>e</sub> is measured against the He + H⁺ limit (r = {data['r_inf']:.0f} Å) in the same basis and method. ω<sub>e</sub> is the harmonic wavenumber from the spline curvature at r<sub>e</sub> (⁴He¹H⁺ masses).</p>
{summary_table_html(data)}
<p class="sub">The CAS(2,6) row shows a pitfall: an active space chosen as "the 6 lowest RHF orbitals" changes character with geometry,
so D<sub>e</sub> is overestimated even though VQE is exact inside it. Level 2 picks active orbitals consistently along the surface.</p>
</body></html>"""
    out = ROOT / "docs" / "heh_plus.html"
    out.write_text(html)
    print("wrote", out)


if __name__ == "__main__":
    main()
