# BioMatrix · Beyond the Canopy

BioMatrix analyzes wildlife recordings and camera-trap images for Ooty Hacks 2026 Mission 02. It ranks species, flags unfamiliar patterns for review and uses regional occurrence and weather records to explain the evidence. The **Ghost Population** bonus estimates local population loss from repeated surveys and chooses sites for field verification.

[Evaluation](evaluation.md) · [Data and licenses](data/README.md) · [Training](docs/training.md) · [Offline inference](#offline-jsonl-batch) · [Ghost Population](#ghost-population)

## How it works

| Task | Approach | Local result |
| --- | --- | --- |
| [Audio recognition](evaluation.md#recognition-noise-and-novelty-detection) | BirdNET 3.0 and a local classifier for 23 species | 16.5% top-1 on 756 known windows, 66.2% unfamiliar recall |
| [Image recognition](evaluation.md#recognition-noise-and-novelty-detection) | DINOv2 and a local classifier for 40 species | 82.3% top-1 on 299 known images, 51.6% unfamiliar recall |
| [Multimodal fusion](evaluation.md#multimodal-and-degraded-input-evaluation) | Weight evidence by validation reliability and the gap between top candidates | 56/68 simulated pairs correct, all 24 decisive conflicts deferred |
| [Overlapping calls](evaluation.md#mixed-call-review) | Retain known candidates while clustering unfamiliar sounds | A known co-call appeared among the top four in 124/144 flagged mixed windows |
| [Ghost Population](evaluation.md#ghost-population) | Estimate occupancy and detectability separately, then optimize field visits | 0.0561 Brier score and 0.9576 local-loss AUC on held-out CAL sites |

**Audio recognition is the main limitation.** A [recording audit](evaluation.md#same-annotations-across-two-audio-releases) found substantially different waveforms in 33 of 36 pairs with shared annotations. On [39 reserved sessions](evaluation.md#reserved-western-ghats-sessions), default BirdNET ranked 141/379 known calls correctly but accepted only seven correct identifications. It remains the default because the experimental refit ranked only 64/379 correctly.

## Run locally

The repository includes source, tests and documentation. Datasets, credentials, trained weights and generated reports stay local. The development environment used Python 3.13, an RTX 4060 and CUDA 12.8. Install FFmpeg for audio formats that libsndfile cannot read.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
```

Choose the workflow that matches your local files.

| Available files | Start here |
| --- | --- |
| Source only | Run the [tests](#tests), then follow [data collection](data/README.md#local-collection-and-reproducibility) and [training](docs/training.md). |
| Six organizer CSVs | Run the [bonus analysis](#ghost-population) independently of wildlife checkpoints. |
| Prepared data and [model files](docs/training.md#local-artifacts) | Run the offline batch or start the dashboard below. |

```sh
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) to inspect catalog samples, upload observations, explore clusters and review field plans. Uploads are limited to 35 MB per file. Disable **Generate Adaption AI explanation** for local-only analysis. The [optional training workbench](docs/team-lab.md) uses a separate server.

## Offline JSONL batch

Save one observation per line in `input.jsonl`. Use a unique string or integer ID. Replace the example paths with your own files. A catalog `sample_id` requires the prepared manifest and its media.

```jsonl
{"id":"audio","sample_id":"ghats:WGH_0003_001_20181128_071000.flac:0.0"}
{"id":"image","image_path":"photo.jpg"}
{"id":3,"audio_path":"clip.wav","image_path":"photo.jpg","latitude":10.3,"longitude":77.2,"timestamp":"2020-01-01"}
```

```sh
.venv/bin/python -m src.batch --input input.jsonl --output predictions.jsonl
```

Each output line preserves the ID and returns a classification, ranked candidates, confidence, novelty, noise, priority, conflict status, modality evidence and explanation. Invalid rows return a structured error. File audio uses up to 60 seconds. Runtime and peak process memory go to stderr.

The default device is `auto`. Use `--device cpu` to reduce memory use or `--device cuda` for the GPU. The [1,000-row benchmark](evaluation.md#validation-media-benchmark) measured about 30 observations per second after warm-up. This JSONL format is local. The judging portal's input and resource requirements remain unconfirmed.

### Recurring call review

Use audio rows with `audio_path` or an audio `sample_id`. Assign a shared `session_id` string to files from the same survey. Catalog samples use their original groups.

```sh
.venv/bin/python -m src.discover_calls --input input.jsonl --output models/call_review.json
```

This experimental command scans up to 180 seconds per file, keeps one window per unfamiliar recording and removes exact duplicate windows. It returns timestamps, groups and pairs of calls that are each other's closest match across sessions. Species decisions stay unchanged.

[Pair F1](evaluation.md#recurring-unfamiliar-calls) rose from 0.338 to 0.652 on 106 external alerts and fell from 0.160 to 0.151 on the original test. Removing the 12 target species scores from the global BirdNET profile reduced external F1 to 0.317. Discovery of species absent from BirdNET's vocabulary remains unverified.

## Ghost Population

Place the [six organizer CSVs](data/README.md#ghost-population-inputs) in `data/ghost_population/`. The analysis runs offline without wildlife checkpoints or an API key.

```sh
.venv/bin/python -m src.ghost_population
.venv/bin/python -m pytest -q tests/test_ghost_population.py
```

The [dynamic model](evaluation.md#held-out-cal-results) reduced Brier error by 78% relative to raw detection. The [BLIND field plan](evaluation.md#field-allocation) covers 19 sites across all three regions at a cost of 30 with zero solver gap. One full run took 3.44 seconds and 449 MiB peak process memory. BLIND accuracy remains unknown.

Find the outputs in `models/ghost_population/`.

- `summary.json` records quality flags, cross-validation metrics and decline estimates under fixed monitoring conditions.
- `predictions_cal.csv` and `predictions_blind.csv` hold 2,400 presence estimates each. Count the repeated W0-to-W3 loss probability once per site and species.
- `field_plan.csv` lists optimal BLIND visits. `field_plan.json` compares optimal and greedy plans for BLIND, CAL and combined sites.

A running API serves the results at `GET /api/ghost-population` and returns 503 until the reports exist.

## Adaption AI integration

Adaptive Data processed 1,650 evidence-review examples. A separate AutoScientist run trained a Qwen 3.5 2B LoRA adapter on the original instructions. The [audit](evaluation.md#adaption-labs-verification) found that 787 enhanced examples preserved classification. Hosted Gemma preserved the decision in 8/8 cases without examples and 5/8 with them. Examples remain disabled in normal use. Base-versus-LoRA inference remains unverified.

The batch uses local explanations by default. For hosted explanations, set `ADAPTION_API_KEY` in a private `.env` file or environment variable and pass `--use-adaption`. This sends prediction evidence to Adaption Labs and may consume credits. See [audit and export commands](docs/training.md#adaption-audit-and-export).

## Offline experiments

Use separate outputs for [experimental audio policies](docs/training.md#audio-review-and-transfer-checks). The batch supports `--audio-variant margin_review`, `noise_review` and `screened_full`. Review [noise false alarms](evaluation.md#recovering-unfamiliar-calls-from-noise) and [field performance](evaluation.md#reserved-western-ghats-sessions) before changing the default.

```sh
.venv/bin/python -m src.benchmark_batch --read-prefix
.venv/bin/python -m src.benchmark_batch
.venv/bin/python -m src.decision_experiment
.venv/bin/python -m src.ghost_stress
```

The benchmarks require prepared validation media and checkpoints. The [decision experiment](evaluation.md#adaption-priority-experiment) uses local Adaption exports and model scores. The [sensor stress test](evaluation.md#sensor-stress-tests) uses the bonus CSVs and writes a separate report.

## Tests

Run `.venv/bin/python -m pytest -q` from the repository root. Use `-rs` to list missing prerequisites for skipped tests. The [verification report](evaluation.md#verification) separates a source-only checkout from the full local suite.

## Interpretation and current limitations

- An unfamiliar call is a review candidate. A cluster alone cannot establish a new species.
- Paired reference observations simulate multimodal input. The two sensors recorded independent events.
- Regional weather and occurrence data provide supporting context. Uneven sampling can affect apparent trends.
- General-purpose image detection can miss obscured wildlife. Camera traps and reference photographs have different failure modes.

## Model sources

- [BirdNET 3.0](https://birdnet-team.github.io/birdnet/) and [official checkpoint](https://zenodo.org/records/24362980), Apache 2.0 model license and published acceptable-use terms.
- [DINOv2](https://github.com/facebookresearch/dinov2), pretrained weights via [timm DINOv2 small](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m), Apache 2.0.
- TorchVision ResNet18 and Faster R-CNN MobileNet V3 pretrained models.
- [Adaption documentation](https://docs.adaptionlabs.ai/) for cloud dataset adaptation, training and inference.
- Individual dataset licenses and acquisition details are recorded in [data/README.md](data/README.md).
