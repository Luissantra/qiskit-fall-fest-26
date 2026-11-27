#!/usr/bin/env bash
# Download Plotly.js and 3Dmol.js into web/vendor so pages can be built fully offline (--inline).
set -euo pipefail
cd "$(dirname "$0")/../web" && mkdir -p vendor && tmp=$(mktemp -d)
(cd "$tmp" && npm pack --silent plotly.js-dist-min@2.35.2 3dmol@2.4.2 >/dev/null && for f in *.tgz; do tar xzf "$f" && mv package "${f%.tgz}"; done)
cp "$tmp"/plotly.js-dist-min-2.35.2/plotly.min.js "$tmp"/3dmol-2.4.2/build/3Dmol-min.js vendor/
echo "vendor files in web/vendor"
