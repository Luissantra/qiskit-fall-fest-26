#!/usr/bin/env bash
# Download Plotly.js, three.js and Poppins into web/vendor so the page can be built fully offline (--inline).
set -euo pipefail
cd "$(dirname "$0")/../web" && mkdir -p vendor && tmp=$(mktemp -d)
(cd "$tmp" && npm pack --silent plotly.js-dist-min@2.35.2 three@0.160.0 @fontsource/poppins@5 >/dev/null && for f in *.tgz; do mkdir "${f%.tgz}" && tar xzf "$f" -C "${f%.tgz}"; done)
cp "$tmp"/plotly.js-dist-min-2.35.2/package/plotly.min.js "$tmp"/three-0.160.0/package/build/three.min.js vendor/
for w in 300 400 500; do cp "$tmp"/fontsource-poppins-*/package/files/poppins-latin-$w-normal.woff2 vendor/; done
echo "vendor files in web/vendor"
