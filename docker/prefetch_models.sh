#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
models=${BIOMATRIX_EXT_MODELS:-"$PWD/models"}
mkdir -p "$models"
rm -f "$models/.hf-space-models-ready"

python scripts/download_models.py --include-upstream --dest "$models" \
    --revision f1378afdfae98f7dac7d5d14b886d3f4a5f5d26c

runtime_url=https://huggingface.co/whale2186/BioMatrix-runtime/resolve/170ab1ddb9ec8dac7ad863478e1d01d2f60256f7
runtime=$(mktemp -d "$models/.runtime-download.XXXXXX")
trap 'rm -rf "$runtime"' EXIT
curl -fsSL --retry 3 --connect-timeout 15 "$runtime_url/SHA256SUMS.txt" -o "$runtime/SHA256SUMS.txt"
if ! (cd "$models" && sha256sum --strict --status --check "$runtime/SHA256SUMS.txt"); then
    curl -fsSL --retry 3 --connect-timeout 15 "$runtime_url/bioclip2_visual.pt" -o "$runtime/bioclip2_visual.pt"
    (cd "$runtime" && sha256sum --strict --check SHA256SUMS.txt)
    mv "$runtime/bioclip2_visual.pt" "$models/"
fi
touch "$models/.hf-space-models-ready"
