"""Render the page (../docs/ising/index.html, served by GitHub Pages) from data/*.json.

The page loads Plotly and three.js from a CDN. With --inline the page goes to
dist/index.html with both libraries embedded (offline demo); run scripts/fetch_vendor.sh first.
"""

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

CDN = {
    '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>': "plotly.min.js",
    '<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>': "three.min.js",
}


def opt(name):
    p = ROOT / "data" / name
    return p.read_text().replace("NaN", "null") if p.exists() else "null"


def device_info():
    from tfim import noisy as nz
    from tfim.kicked import device_lattice
    from tfim.layout import heavy_hex_coords
    from tfim.models import coupling_graph

    kyiv, king = nz.load_backend("FakeKyiv"), nz.load_backend("FakeKingston")
    lat = device_lattice(kyiv)
    all_k = sorted(tuple(sorted(e)) for e in coupling_graph(kyiv).edge_list())
    broken = [e for e in all_k if e not in set(lat.edges)]
    return {
        "kyiv": {"coords": heavy_hex_coords(kyiv), "edges": lat.edges, "broken": broken},
        "kingston": {"coords": heavy_hex_coords(king), "edges": sorted(tuple(sorted(e)) for e in coupling_graph(king).edge_list()),
                     "readout": [round(nz.readout_error(king, q), 5) for q in range(king.num_qubits)]},
    }


def main():
    html = (ROOT / "web" / "site.template.html").read_text()
    subs = {"L1": opt("level1.json"), "L2CHAIN": opt("level2_chain.json"), "L2BUDGET": opt("level2_budget.json"),
            "L2DD": opt("level2_dd.json"), "L3Z": opt("level3_z62.json"), "L3MZ": opt("level3_mz.json"),
            "L3MAPS": opt("level3_maps.json"), "CHECKS": opt("checks.json"), "DEV": json.dumps(device_info())}
    for k, v in subs.items():
        html = html.replace(f"__{k}__", v)
    inline = "--inline" in sys.argv
    if inline:
        import base64
        faces = []
        for w in (300, 400, 500):
            b64 = base64.b64encode((ROOT / "web" / "vendor" / f"poppins-latin-{w}-normal.woff2").read_bytes()).decode()
            faces.append(f"@font-face{{font-family:Poppins;font-style:normal;font-weight:{w};font-display:swap;"
                         f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
        a, b = html.index("<!--FONTS-->"), html.index("<!--/FONTS-->") + len("<!--/FONTS-->")
        html = html[:a] + "<style>" + "".join(faces) + "</style>" + html[b:]
        for tag, f in CDN.items():
            js = (ROOT / "web" / "vendor" / f).read_text().replace("</script>", "<\\/script>")
            html = html.replace(tag, "<script>" + js + "</script>")
    out = (ROOT / "dist" / "index.html") if inline else (ROOT.parent / "docs" / "ising" / "index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
