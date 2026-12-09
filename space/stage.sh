#!/usr/bin/env bash
# Assemble the Hugging Face Space repository in a folder (default build/hf-space): the demo
# code (app.py, src/, configs/, .streamlit/, requirements.txt) plus space/Dockerfile and
# space/README.md. No data, models, results or notebooks. Then: hf upload --type space ...
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/build/hf-space}"
rm -rf "$out"
mkdir -p "$out"
cp "$root/app.py" "$root/requirements.txt" "$root/space/Dockerfile" "$root/space/README.md" "$out/"
cp -R "$root/configs" "$root/src" "$root/.streamlit" "$out/"
find "$out" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "Space files in $out:"
(cd "$out" && find . -type f | sort)
