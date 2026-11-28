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


def _inline_fonts(html: str) -> str:
    import base64
    faces = []
    for w in (300, 400, 500):
        f = ROOT / "web" / "vendor" / f"poppins-latin-{w}-normal.woff2"
        b64 = base64.b64encode(f.read_bytes()).decode()
        faces.append(f"@font-face{{font-family:Poppins;font-style:normal;font-weight:{w};font-display:swap;"
                     f"src:url(data:font/woff2;base64,{b64}) format('woff2')}}")
    start, end = html.index("<!--FONTS-->"), html.index("<!--/FONTS-->") + len("<!--/FONTS-->")
    return html[:start] + "<style>" + "".join(faces) + "</style>" + html[end:]


def render(template: str, out_name: str, **subs) -> Path:
    html = (ROOT / "web" / template).read_text()
    for key, value in subs.items():
        html = html.replace(f"__{key}__", value)
    inline = "--inline" in sys.argv
    if inline and "<!--FONTS-->" in html:
        html = _inline_fonts(html)
    if inline:
        for tag, f in CDN.items():
            if tag in html:
                js = (ROOT / "web" / "vendor" / f).read_text().replace("</script>", "<\\/script>").replace("\ufffd", "\\ufffd")
                html = html.replace(tag, "<script>" + js + "</script>")
    out = ROOT / ("dist" if inline else "docs") / out_name
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print("wrote", out)
    return out


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_explorer import from_shards  # noqa: PLC0415

    surface = json.loads((ROOT / "data" / "beh2_surface.json").read_text()) \
        if "--partial" not in sys.argv else from_shards()
    resources = (ROOT / "data" / "resources.json").read_text()
    noisy = ROOT / "data" / "noisy.json"
    nd = "null"
    if noisy.exists():
        d = json.loads(noisy.read_text())
        heh = json.loads((ROOT / "data" / "heh_plus_pes.json").read_text())["curves"]["sto-3g"]
        keep = [i for i, x in enumerate(heh["r"]) if 0.5 <= x <= 3.6]
        d["fci_curve"] = {"r": [heh["r"][i] for i in keep], "e": [heh["fci"][i] for i in keep]}
        nd = json.dumps(d)
    heh = (ROOT / "data" / "heh_plus_pes.json").read_text()
    chain = ROOT / "data" / "h6_chain.json"
    cd = chain.read_text().replace("NaN", "null") if chain.exists() else "null"
    opt = lambda n: (ROOT / "data" / n).read_text().replace("NaN", "null") if (ROOT / "data" / n).exists() else "null"
    render("site.template.html", "index.html", SURFACE=json.dumps(surface).replace("NaN", "null"),
           HEH=heh, RESOURCES=resources, NOISY=nd, CHAIN=cd, SQD=opt("sqd_h10.json"), DIMSCAN=opt("sqd_h10_dimscan.json"),
           CIRCUITS=opt("circuits.json"))


if __name__ == "__main__":
    main()
