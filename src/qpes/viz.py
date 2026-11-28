"""Plotly figures. Colours follow a validated, colour-blind-safe categorical order."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .units import CHEMICAL_ACCURACY, HARTREE_TO_EV

# Categorical slots in fixed order (validated palette), plus neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#8c8c8c"

METHOD_STYLE = {
    "fci": dict(name="FCI (exact)", color=SERIES[0]),
    "vqe_uccsd": dict(name="VQE-UCCSD", color=SERIES[1]),
    "hf": dict(name="Hartree-Fock", color=NEUTRAL),
    "sqd": dict(name="SQD", color=SERIES[2]),
    "ccsd": dict(name="CCSD", color=SERIES[3]),
}
BASIS_LABEL = {"sto-3g": "STO-3G", "6-31g": "6-31G", "cc-pvdz": "cc-pVDZ",
               "cc-pvtz": "cc-pVTZ", "aug-cc-pvqz": "aug-cc-pVQZ",
               "cc-pvdz/cas(2,6)": "cc-pVDZ, CAS(2,6)"}


def _layout(fig, title, height):
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=18, color=TEXT)),
        template="simple_white", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=TEXT),
        hovermode="x unified", legend=dict(orientation="v", y=-0.06, x=0, yanchor="top"),
        margin=dict(l=70, r=30, t=70, b=60),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=NEUTRAL, ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=NEUTRAL, ticks="outside")
    return fig


def heh_plus_figure(data: dict, vqe_basis: str = "6-31g", ref_basis: str = "aug-cc-pvqz") -> go.Figure:
    """Three panels: (a) method comparison in ``vqe_basis``; (b) |E - E_FCI| on a log
    scale with the chemical-accuracy band; (c) basis-set convergence of the FCI curve."""
    curves = data["curves"]
    c = curves[vqe_basis]
    r = np.array(c["r"])
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=False, vertical_spacing=0.09, row_heights=[0.4, 0.25, 0.35],
        subplot_titles=(f"(a) HeH⁺ / {BASIS_LABEL[vqe_basis]}: HF vs VQE-UCCSD vs exact",
                        f"(b) Error against FCI ({BASIS_LABEL[vqe_basis]}), log scale",
                        "(c) Basis-set convergence of the exact (FCI) curve"),
    )
    # (a)
    for m, dash, mode in (("hf", "dash", "lines"), ("fci", "solid", "lines"), ("vqe_uccsd", None, "markers")):
        st = METHOD_STYLE[m]
        kw = dict(line=dict(color=st["color"], width=2, dash=dash)) if mode == "lines" else \
            dict(marker=dict(color=st["color"], size=8, line=dict(color=SURFACE, width=2)))
        fig.add_trace(go.Scatter(x=r, y=c[m], mode=mode, name=st["name"], legendgroup=m,
                                 hovertemplate="%{y:.6f} Ha", **kw), row=1, col=1)
    s = c["summary"]["fci"]
    fig.add_annotation(x=s["r_e"], y=s["E_min"], text=f"minimum r<sub>e</sub> = {s['r_e']:.3f} Å",
                       showarrow=True, arrowcolor=TEXT_2, ay=25, ax=90, font=dict(color=TEXT_2),
                       row=1, col=1)
    # (b)
    fci = np.array(c["fci"])
    floor = 1e-15
    fig.add_hrect(y0=floor, y1=CHEMICAL_ACCURACY, fillcolor=SERIES[2], opacity=0.12, line_width=0,
                  row=2, col=1)
    fig.add_annotation(x=4.15, y=np.log10(CHEMICAL_ACCURACY), text="chemical accuracy: below 1.6 mHa",
                       showarrow=False, xanchor="right", yanchor="top", font=dict(color=TEXT_2, size=12),
                       row=2, col=1)
    fig.add_annotation(x=4.15, y=-14, text="VQE-UCCSD: at numerical precision (≈10⁻¹⁴ Ha)",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=TEXT_2, size=12),
                       row=2, col=1)
    for m in ("hf", "vqe_uccsd"):
        st = METHOD_STYLE[m]
        err = np.maximum(np.abs(np.array(c[m]) - fci), floor)
        fig.add_trace(go.Scatter(x=r, y=err, mode="lines+markers", name=st["name"], legendgroup=m,
                                 showlegend=False, line=dict(color=st["color"], width=2),
                                 marker=dict(size=5), hovertemplate="%{y:.2e} Ha"), row=2, col=1)
    fig.update_yaxes(type="log", range=[-15.3, 0], title_text="|ΔE| (Ha)", exponentformat="power",
                     dtick=3, row=2, col=1)
    # (c)
    full = [(b, cb) for b, cb in curves.items() if cb.get("active") is None]
    # Basis quality is ordinal -> one-hue sequential ramp (light = small basis).
    # Plotted relative to each curve's own minimum, in eV, so shape (r_e, D_e) is comparable.
    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"][-len(full):]
    for i, (b, cb) in enumerate(full):
        rb, eb = np.array(cb["r"]), np.array(cb["fci"])
        lab = BASIS_LABEL.get(b, b)
        sm = cb["summary"]["fci"]
        fig.add_trace(go.Scatter(x=rb, y=(eb - sm["E_min"]) * HARTREE_TO_EV, mode="lines",
                                 name=f"FCI / {lab}  (r<sub>e</sub> {sm['r_e']:.3f} Å, D<sub>e</sub> {sm['D_e_eV']:.2f} eV)",
                                 legendgroup="basis", legendgrouptitle_text="Panel (c)",
                                 line=dict(color=ramp[i], width=2.5 if b == "aug-cc-pvqz" else 2),
                                 hovertemplate=f"{lab}: %{{y:.4f}} eV"), row=3, col=1)
    fig.update_yaxes(title_text="E (Ha)", row=1, col=1)
    fig.update_yaxes(title_text="E − E<sub>min</sub> (eV)", range=[-0.1, 2.6], row=3, col=1)
    for row in (1, 2, 3):
        fig.update_xaxes(title_text="He–H distance r (Å)", range=[0.4, 4.2],
                         row=row, col=1)
    return _layout(fig, "HeH⁺ potential energy curve", 1450)


def summary_table_html(data: dict) -> str:
    rows = []
    for b, cb in data["curves"].items():
        for m, sm in cb["summary"].items():
            if m == "hf" and b != "aug-cc-pvqz":
                continue
            rows.append(f"<tr><td>{BASIS_LABEL.get(b, b)}</td><td>{METHOD_STYLE[m]['name']}</td>"
                        f"<td>{cb['n_qubits_jw'] if m == 'vqe_uccsd' else '–'}</td>"
                        f"<td>{sm['r_e']:.4f}</td><td>{sm['E_min']:.6f}</td>"
                        f"<td>{sm['D_e_eV']:.3f}</td><td>{sm['omega_e_cm']:.0f}</td></tr>")
    return ("<table><thead><tr><th>Basis</th><th>Method</th><th>Qubits (JW)</th><th>r<sub>e</sub> (Å)</th>"
            "<th>E<sub>min</sub> (Ha)</th><th>D<sub>e</sub> (eV)</th><th>ω<sub>e</sub> (cm⁻¹)</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")
