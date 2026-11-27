"""Render every interactive page from the data files.

docs/*.html load Plotly/3Dmol from a CDN (small, versioned in git);
with --inline the pages go to dist/ with the libraries embedded (offline demo).
Run scripts/fetch_vendor.sh once before using --inline.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CDN = {
    '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>': "plotly.min.js",
    '<script src="https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"></script>': "3Dmol-min.js",
}


def render(template: str, out_name: str, **subs) -> Path:
    html = (ROOT / "web" / template).read_text()
    for key, value in subs.items():
        html = html.replace(f"__{key}__", value)
    inline = "--inline" in sys.argv
    if inline:
        for tag, f in CDN.items():
            if tag in html:
                js = (ROOT / "web" / "vendor" / f).read_text().replace("</script>", "<\\/script>")
                html = html.replace(tag, "<script>" + js + "</script>")
    out = ROOT / ("dist" if inline else "docs") / out_name
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print("wrote", out)
    return out


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_explorer import METHODS, from_shards  # noqa: PLC0415

    surface = json.loads((ROOT / "data" / "beh2_surface.json").read_text()) \
        if "--partial" not in sys.argv else from_shards()
    methods = [m for m in METHODS if m["key"] in surface["energies"]]
    render("pes_explorer.template.html", "beh2_explorer.html",
           DATA=json.dumps(surface).replace("NaN", "null"), METHODS=json.dumps(methods))
    render("resources.template.html", "resources.html",
           DATA=(ROOT / "data" / "resources.json").read_text())
    noisy = ROOT / "data" / "noisy.json"
    if noisy.exists():
        d = json.loads(noisy.read_text())
        heh = json.loads((ROOT / "data" / "heh_plus_pes.json").read_text())["curves"]["sto-3g"]
        keep = [i for i, x in enumerate(heh["r"]) if 0.5 <= x <= 3.6]
        d["fci_curve"] = {"r": [heh["r"][i] for i in keep], "e": [heh["fci"][i] for i in keep]}
        render("noise.template.html", "noise.html", DATA=json.dumps(d), SHOTS=f"{d['shots_per_group']:,}",
               RZ="0.9")


if __name__ == "__main__":
    main()
