# Run BioMatrix

Run commands from the repository root. The [README](../README.md#run-locally) has the two server commands. See [model credits](credits.md) and [data preparation](../data/README.md#local-collection-and-reproducibility) before collecting media.

## Setup

Use Python 3.13, uv and Node.js 22 with npm. Install FFmpeg for formats that libsndfile cannot read. The recorded development environment used an RTX 4060 with CUDA 12.8. For a CPU installation use the PyTorch CPU index instead of `cu128`.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r requirements.txt onnxruntime==1.32.0
```

## Local files

Source-only checkouts can run tests that have no data dependencies. Inference needs matching local files. The [training guide](training.md) covers data preparation and model exports.

| Feature | Inputs |
| --- | --- |
| Audio | `models/audio.pt`, `birdnet_transfer.joblib`, `birdnet_metrics.json` and cached BirdNET 3.0 under `models/birdnet/` |
| Images | `models/vision_selection.json` selecting `bioclip2`, `models/bioclip2_visual.pt`, `models/megadetector_larch.onnx` and the selected head |
| Atlas and ecology | `frontend/public/data/`, GBIF and Weather CSVs under `data/`, Western Ghats annotations, `data/processed/manifest.jsonl`, audit and original sample media |
| Local reports | `models/audio_production/`, `models/ghost_population/` and `models/species_confidence.json` for eligible audio estimates |

Download team-trained artifacts (`~92 MiB`) from [whale2186/BioMatrix-models](https://huggingface.co/whale2186/BioMatrix-models) with `.venv/bin/python scripts/download_models.py` (add `--dry-run` to preview, `--include-upstream` for Perch v2 and BirdNET 3.0, `--include-lora` for `adaption_lora_v2/`, `--include-animalclap` for optional AnimalCLAP, or `--dest DIR` to override `models/`). By default the v2 loader checks `models/bioclip2_v2/` first, then `BIOMATRIX_VISION_V2` or `BIOMATRIX_EXT_MODELS/bioclip2_v2/` (falling back to the desktop default path in [src/config.py](../src/config.py)). If either `classifier.joblib` or `metrics.json` is absent, BioCLIP-2 selects v1, which requires `models/bioclip2.joblib` and `models/bioclip2_metrics.json`.

## Servers

```sh
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Vite proxies `/api` to port 8000. In another terminal install dependencies with `npm --prefix frontend install`, then run `npm --prefix frontend run dev`. For a production preview, run `npm --prefix frontend run build` followed by `npm --prefix frontend run preview`. Only one of these frontend modes can use port 4173 at a time. FastAPI also serves the earlier dashboard on port 8000.

For a CPU-only v1 rollback, use this command in place of the normal backend command.

```sh
BIOMATRIX_VISION_VERSION=v1 BIOMATRIX_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Check `vision_version`, `vision_class_count` and `audio_local_class_count` in [the summary](http://127.0.0.1:8000/api/summary). The atlas has older reference badges. Use the API's `vision.classes` to check current membership.

### Analyze an observation

`POST /api/analyze` accepts `audio` and `image` files up to 35 MiB each, or `audio_sample` and `image_sample` catalog IDs. File audio uses up to 60 seconds. Two catalog samples form a simulated pair.

- Set `use_adaption=false` for local explanations. The UI and API enable the hosted option by default. With a private `ADAPTION_API_KEY` in the environment or root `.env`, this sends prediction evidence to Adaption Labs and can consume credits. The app checks hosted text against local evidence and falls back to local rules. The Qwen adapters run in offline experiments.
- Set `use_pretrained_global=false` to skip global suggestions. The vision text index and Perch files live under `bioclip2_zero_shot/` and `perch_v2/` in the expansion model directory. Optional `BIOMATRIX_ENABLE_ANIMALCLAP=1` needs the [AnimalCLAP runtime](training.md#animalclap-validation), its checkpoint and `pretrained_global/animalclap_atlas_text.npz`.
- Set `sensitivity=true` to measure score changes when the model masks sound intervals or image patches. Background features can influence these scores. The `investigation` field explains sensor decisions, geographic support and review priority. The earlier dashboard offers JSON export.

Eligible single audio windows show calibration estimates only when model fingerprints match. Clean Hybrid uses temperature scaling. The baseline has a separate calibration and Guarded BirdNET has none. Accuracy can change at new sites.

See the [Adaption audit and export commands](training.md#adaption-audit-and-export) and [saved comparison](../evaluation.md#adaption-labs-verification). The hosted path leaves adapted examples disabled by default.

## Offline JSONL batch

Save one observation per line in `input.jsonl`. Use a unique string or integer ID. A catalog sample needs its manifest and media.

```jsonl
{"id":"audio","sample_id":"ghats:WGH_0003_001_20181128_071000.flac:0.0"}
{"id":"image","image_path":"photo.jpg"}
{"id":3,"audio_path":"clip.wav","image_path":"photo.jpg","latitude":10.3,"longitude":77.2,"timestamp":"2020-01-01"}
```

```sh
.venv/bin/python -m src.batch --input input.jsonl --output predictions.jsonl
```

Each line returns its ID with the decision, candidates, scores, sensor evidence, conflict, review priority and explanation, or a structured error. Timing and peak memory go to stderr.

| Option | Effect |
| --- | --- |
| `--device auto`, `cpu` or `cuda` | Choose an inference device. The default is `auto`. |
| `--investigate`, `--sensitivity` | Add decision evidence or include masking checks as well. |
| `--use-adaption` | Opt into hosted explanations for batch runs. |
| `--audio-variant` | Default `clean_hybrid`. Earlier policies include `baseline` and `guarded_birdnet`. Experiments include `margin_review`, `noise_review`, `screened_full`, `reference_rank` and `reference_review`. |

The guarded and reference policies require a [reference bank](training.md#reference-call-ranking). Ranking changes candidate order. Review defers uncertain calls. These variants use their own results files.

```sh
.venv/bin/python -m src.batch --audio-variant reference_rank --input input.jsonl --output ranked.jsonl
.venv/bin/python -m src.batch --audio-variant reference_review --investigate --input input.jsonl --output reviewed.jsonl
```

## Recurring call review

Use `audio_path` or an audio `sample_id`. Give files from the same survey the same `session_id`. The scan checks up to 180 seconds per file. Shared neighbors require four independent sessions. The optional `--scan-encoder` choices are `birdnet`, `perch` and `combined`. The latter two require local Perch files.

```sh
.venv/bin/python -m src.discover_calls --input input.jsonl --output models/call_review.json
.venv/bin/python -m src.discover_calls --scan-field --input input.jsonl --output models/field_review.json
.venv/bin/python -m src.discover_calls --scan-field --shared-neighbors --input input.jsonl --output models/field_groups.json
.venv/bin/python -m src.discover_calls --input input.jsonl --output models/matches.json --query-id audio --query-window 0
```

Query windows are zero-based four-second intervals. Listen at both timestamps before interpreting a cross-session match. Repeated background noise can group unrelated calls.

To regenerate the saved discovery views from prepared score archives, run both commands. Omit `--production` only for the legacy reports.

```sh
.venv/bin/python -m src.discovery --production
.venv/bin/python -m src.discovery --production --shared-neighbors
```

The frontend starts on Shared SVD4 at `/api/discovery?shared_neighbors=true`. Plain `/api/discovery` returns HDBSCAN. Both use the same visual groups. The queue shows selected examples from the larger evaluation pool.

## Ghost Population

Place the [six organizer CSVs](../data/README.md#ghost-population-inputs) in `data/ghost_population/`. This workflow runs offline independently of the wildlife checkpoints.

```sh
.venv/bin/python -m src.ghost_population
.venv/bin/python -m pytest -q tests/test_ghost_population.py
```

The API serves `summary.json` and `field_plan.json` from `models/ghost_population/` at `GET /api/ghost-population`. Until both exist, it returns 503. The two prediction CSVs each contain 2,400 site, species and wave estimates. Count the repeated loss probability once per site and species. `field_plan.csv` lists BLIND visits. The JSON compares optimal and greedy plans for all three pools. Model spread describes variation across fits.

## Tests

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q -rs
```

The second command lists skip reasons for missing prerequisites. The v5.2 check covered the following selection.

```sh
.venv/bin/python -m pytest -q tests/test_pretrained_global.py tests/test_bioclip2_v2.py tests/test_vision_zero_shot.py tests/test_fusion_v2.py tests/test_api.py tests/test_pipeline.py tests/test_audio_production.py tests/test_clean_pipeline.py tests/test_acoustic.py tests/test_audio_transfer.py tests/test_audio_review.py tests/test_audio_rank.py tests/test_noise_review.py tests/test_reference_review.py
```

## Offline experiments

Batch benchmarks need validation media and checkpoints. The decision experiment reads local Adaption exports and scores. The sensor stress test uses the bonus CSVs.

```sh
.venv/bin/python -m src.benchmark_batch --read-prefix
.venv/bin/python -m src.benchmark_batch
.venv/bin/python -m src.decision_experiment
.venv/bin/python -m src.ghost_stress
```

### Visual hints and fusion replay

With the cached BioCLIP-2 model, CUDA and OpenCLIP 4.3.0, build the atlas text index before launching a new backend process. The visual review and fusion replay use frozen evidence. Preserve the original BLAS settings for byte-level comparisons.

```sh
export B=/mnt/hdd2/BioMatrix
export PYTHONPATH="$B/runtime/vision" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$B/runtime" XDG_CACHE_HOME="$B/cache" NUMBA_CACHE_DIR="$B/cache/numba"
.venv/bin/python -m src.vision_zero_shot
.venv/bin/python -m src.evaluate_visual_review
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m src.evaluate_fusion_v2
.venv/bin/python -m pytest -o cache_dir="$B/cache/pytest" tests/test_vision_zero_shot.py tests/test_fusion_v2.py
```

The reports in `$B/experiments/fusion_v2` reuse saved audio scores and weights. Keep separate caches for different checkpoints. For experimental replay pass `audio_weight` and `disagreement_floor` from a report row to `src.fusion.fuse`. The deployment keeps the original fusion settings.

### Vision v2

The recorded extension used OpenCLIP 4.3.0, ONNX Runtime GPU 1.24.4, PyTorch 2.9.1+cu128, scikit-learn 1.10.0, requests 2.34.2, SciPy 1.18.1, Pillow 13.0.0 and NumPy 2.5.5. It needs the original index, model exports, observer metadata, local probe photos and vision and trail-camera caches. The collector uses iNaturalist query snapshots. New queries can change the sample.

```sh
source .venv/bin/activate
export B=/mnt/hdd2/BioMatrix
export E="$B/experiments/vision_v2"
mkdir -p "$E"
export TMPDIR="$E" XDG_CACHE_HOME="$E/cache" HF_HOME="$E/hf" TORCH_HOME="$E/torch"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python -m src.curate_vision_v2
PYTHONPATH="$B/runtime/vision:$B/runtime/ort_gpu" python -m src.extract_vision_v2
python -m src.train_bioclip2_v2
python -m pytest -o cache_dir="$E/pytest" tests/test_bioclip2_v2.py tests/test_vision_zero_shot.py tests/test_fusion_v2.py tests/test_api.py
```

The trainer writes the v2 head to `$B/models/bioclip2_v2`. Its validation and test indices address the original index followed by `$B/datasets/vision_v2/manifest.jsonl` in file order. The run used seed 2026 and five observer or site folds. Keep the photo rights manifest with the private cache.
