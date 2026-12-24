#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
models=${BIOMATRIX_EXT_MODELS:-"$PWD/models"}
if [ ! -f "$models/.hf-space-models-ready" ] \
    || [ ! -s "$models/audio.pt" ] \
    || [ ! -s "$models/vision.joblib" ] \
    || [ ! -s "$models/bioclip2_visual.pt" ] \
    || [ ! -s "$models/bioclip2_v2/classifier.joblib" ] \
    || [ ! -s "$models/perch_v2/perch_v2.onnx" ] \
    || [ ! -s "$models/birdnet/acoustic-models/v3.0/pt/model-fp32-c9bb4b9a9626.pt" ]; then
    ./docker/prefetch_models.sh
fi

exec uvicorn src.api:app --host 0.0.0.0 --port "${PORT:-7860}"
