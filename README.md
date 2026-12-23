# BioMatrix · Beyond the Canopy

BioMatrix analyzes wildlife recordings and camera-trap images for Ooty Hacks 2026 Mission 02. It ranks species, flags unfamiliar patterns for review and uses regional occurrence and weather records to explain the evidence. The **Ghost Population** bonus estimates local population loss from repeated surveys and chooses sites for field verification.

[Evaluation](evaluation.md) · [Data and licenses](data/README.md) · [Training](docs/training.md) · [Offline inference](#offline-jsonl-batch) · [Ghost Population](#ghost-population)

## Project status

All six Mission 02 technical areas and the interactive dashboard have working implementations. The Ghost Population bonus produces 4,800 occupancy estimates and a 19-site field plan within the 30-unit budget. BLIND accuracy remains unknown.

The local API and batch CLI now default to **Clean Hybrid BirdNET** (`clean_hybrid`, with gate-frozen multi-view secondary overlap boosting and `clean_cal` zero-intercept temperature calibration), **BioCLIP-2 + MegaDetector v1000-larch ONNX** (`bioclip2` with `eb_knn_hybrid` multimodal exemplar kNN + Empirical-Bayes open-set scoring), and upgraded production visual discovery (`empty_svd4_union_knn_k5_c055`), while the dashboard initializes audio discovery to baseline **HDBSCAN** (`useShared: false`, `models/audio_production/discovery.json`) with a promoted toggle to session-disjoint **`known_svd4_shared`** (`?shared_neighbors=true`, `models/audio_production/shared_neighbors.json`) — post-cutoff local updates; the pre-cutoff public commit `9329be2` predates these changes. Historical Default BirdNET (`--audio-variant baseline`), Guarded BirdNET (`--audio-variant guarded_birdnet`), DINOv2-Small (`models/dino.*`), and legacy HDBSCAN discovery (`models/discovery.json`) remain preserved for side-by-side comparison. [Evaluation and side-by-side results](evaluation.md).

## How it works

| Task | Approach | Local result |
| --- | --- | --- |
| [Audio recognition](evaluation.md#clean-hybrid-birdnet-production-update) | Clean Hybrid BirdNET (`clean_hybrid`) + `clean_cal` temperature calibration (`T=1.472`) for 23 local species | Raw original test: 16.4% top-1, 56 corr accepts (0 empty), 64.6% unfam recall (`71.2%` timing-passing); 41-file clean aligned: **81.5% top-1**, 544 corr accepts, ECE `0.122 → 0.091`; Timed India: **95.8% top-1**, ECE `0.138 → 0.076`; WABAD unfam: **87.4%** (EFFOR `98.7%`, `0` FK); GPS frogs: **87.8%** (`0` FK); AnuraSet frogs: **91.1%** (`93.3%` overlap, `0` FK) |
| [Image recognition](evaluation.md#vision-recognition-and-open-set-upgrade-bioclip-2--megadetector-v1000-larch) | Pure-PyTorch `BioCLIP-2` (ViT-L/14, TreeOfLife-200M) + `MegaDetector v1000-larch` ONNX + `eb_knn_hybrid` open-set for 40 species | Original 377 test: **92.3% top-1**, **0.901 macro F1**, **0.896 unk AUROC** (WCS `0.927`), **67.2% unk recall** (WCS `11.8% → 41.2%`), **6.7% false-unk**, **0.929 noise F1** (`92.9%` rec), **88.3% degraded top-1**; Disjoint `wcs_holdout` (`264` imgs, `188` unseen sites): **`60.6%` unk recall** (up from `32.8%`), **`0.890` AUROC**, **`0.810` noise F1** (IR caveat `26.7%`) |
| [Multimodal fusion](evaluation.md#vision-recognition-and-open-set-upgrade-bioclip-2--megadetector-v1000-larch) | Weight evidence by validation reliability and passive-acoustic-aware decisive quality gates | **66/68 (97.1%)** simulated clean pairs correct (`0%` accepted error), **91.2%** degraded-image fusion, **97.1%** 5 dB noisy-audio fusion, 21/60 (35.0%) live mismatch abstentions (`100%` decisive conflicts deferred) |
| [Overlapping calls](evaluation.md#clean-hybrid-birdnet-production-update) | Gate-frozen, margin-preserving 5-view secondary sub-window boosting (`2×3s + 3×2s` Hann) + retained review candidates | Exact prod `bn_5view_prod`: **77.9%** clean `0.7×` (`36` recs, CI `[0.0, +6.9]`), **73.8%** `0.5×` (`36` recs, CI `[0.0, +6.7]`), **63.9%** WABAD Dong Nai mixed (`50` recs, CI `[+0.6, +3.8]`), **91.0%** 41-file aligned multi-label (`5` recs / `4` site-day groups), **32.7%** raw 14-pair (`14` recs) |
| [Cross-session discovery](evaluation.md#discovery-and-clustering-upgrades-acoustic-and-visual) | Baseline `hdbscan_density` vs promoted session-disjoint `known_svd4_shared` (audio) + `empty_svd4_union_knn_k5_c055` on BioCLIP-2 (visual) | Audio (`known_svd4_shared`, `0` shared sessions): **61.2% purity**, **0.491 pair F1**, **66.3% coverage**, `16` clusters (`95` `clean_hybrid` alerts; `0.596` F1 on 119 external birds; `0.149` F1 on 180 AnuraSet frogs). Visual: **91.1% purity**, **0.631 pair F1** on fixed 81 alerts (**87.8% purity**, **0.531 pair F1**, **77.8% coverage**, `16` clusters on live 63 `bioclip2` alerts). |
| [Field call search](evaluation.md#automatic-field-call-search) | Find a recurring four-second segment without a query timestamp | 26/32 matching recordings ranked first across sites. Both timestamps matched annotations in 19/32 first results. |
| [Ghost Population](evaluation.md#ghost-population) | Estimate occupancy and detectability separately, then optimize field visits | 0.0561 Brier score and 0.9576 local-loss AUC on held-out CAL sites |

**Audio benchmark audit:** An exhaustive audit of all 88 unique same-date box matches between Western Ghats (`1,115` files) and India Ecoacoustics Type A found different waveforms in `83/88 (94.3%)` pairs (`13/88` Western Ghats vs `84/88` Type A passing spectral timing). Raw original metrics remain completely untouched and reported side by side with the clean aligned cohort and independent field benchmarks. [Full audit](evaluation.md#clean-hybrid-birdnet-production-update).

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

Open [the dashboard](http://127.0.0.1:8000) to inspect catalog samples, upload observations, explore clusters and review field plans. Uploads are limited to 35 MB per file. Disable **Generate Adaption AI explanation** for local-only analysis.

### Investigate an observation

Under **Analyze observation**, choose a recording, an image or both. The **Field investigation** panel shows why the system accepted or deferred identification, how location affected the ranking and what to check next. For paired observations it also shows each sensor's decision in isolation. **Export JSON** saves these details.

Enable **Check score sensitivity** before running analysis to play short audio intervals or inspect the classifier's image crop. The displayed change measures how far the target score fell when that interval was muted or that patch was covered. A background sound or object can also influence the result.

Accepted single-window predictions from both `clean_hybrid` (`clean_cal` zero-intercept temperature scaling, `T = 1.472`, omitting a base-rate intercept shift) and historical `baseline` display calibrated accuracy estimates in the investigation panel when their stored SHA-256 hashes match, alongside explicit unseen-site shift warnings. `guarded_birdnet` remains uncalibrated.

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

The default `clean_hybrid` audio path requires only BirdNET 3.0 and `models/birdnet_transfer.joblib` (no reference bank). Pass `--audio-variant baseline` or `--audio-variant guarded_birdnet` to compare earlier policies.

Each output line preserves the ID and returns a classification, ranked candidates, confidence, novelty, noise, priority, conflict status, modality evidence and explanation. Invalid rows return a structured error. File audio uses up to 60 seconds. Runtime and peak process memory go to stderr.

Add `--investigate` for the offline report. Use `--sensitivity` to include the report and run the extra masking checks. The API returns the report under `investigation` and accepts `sensitivity=true` on `POST /api/analyze`.

The default device is `auto`. Use `--device cpu` to reduce memory use or `--device cuda` for the GPU. The [1,000-row benchmark](evaluation.md#validation-media-benchmark) measured about 30 observations per second after warm-up. JSONL is the local batch interface. The announced final portal accepts project details and repository links.

### Optional reference ranking

Keep the default for routine inference. To compare accepted audio calls against 118 training recordings, build the [reference bank](docs/training.md#reference-call-ranking) and run the experimental mode.

```sh
.venv/bin/python -m src.batch --audio-variant reference_rank --input input.jsonl --output ranked.jsonl
```

On the [original audio test](evaluation.md#reference-call-ranking), the CLI returned 153/756 correct first choices compared with 125/756 for default BirdNET. Validation slipped from 142 to 139 out of 386. The new scores are uncalibrated and the batch comparison covers audio alone. A catalog clip uses only its own audio. Longer files can use neighboring calls within the same input.

### Optional review of accepted calls

Use the same reference bank with `reference_review` to send uncertain identifications back for inspection. Add `--investigate` to see the score gap and supporting evidence on single clips.

```sh
.venv/bin/python -m src.batch --audio-variant reference_review --investigate --input input.jsonl --output reviewed.jsonl
```

In the [unfamiliar-call check](evaluation.md#reference-based-audio-review), this mode reduced false identifications from 51 to 4 across 657 windows. It also missed nine more correct identifications on the original test. Keep default BirdNET for routine inference.

### Recurring call review

Use audio rows with `audio_path` or an audio `sample_id`. Assign a shared `session_id` string to files from the same survey. Catalog samples use their original groups.

```sh
.venv/bin/python -m src.discover_calls --input input.jsonl --output models/call_review.json
```

This experimental command scans up to 180 seconds per file, keeps one window per unfamiliar recording and removes exact duplicate windows. It returns timestamps, groups and pairs of calls that are each other's closest match across sessions. Species decisions stay unchanged.

[Pair F1](evaluation.md#recurring-unfamiliar-calls) rose from 0.338 to 0.652 on 106 external alerts and fell from 0.160 to 0.151 on the original test. Removing the 12 target species scores from the global BirdNET profile reduced external F1 to 0.317.

**No known call time.** For a small batch of long field recordings, use the optional cross-session scan.

```sh
.venv/bin/python -m src.discover_calls --scan-field --input input.jsonl --output models/field_review.json
```

Supply a distinct `id` per row and a `session_id` per survey. The scan checks up to 180 seconds per file, excludes copied windows and low-quality or noisy segments, and returns up to five matches per recording with listening timestamps. Selection depends on the other recordings. Start with reciprocal matches and check the sound at both timestamps. Shared backgrounds can dominate clusters. Pass `--scan-encoder combined` (requires verified local Perch weights) to select and compare windows with both BirdNET and Perch; on 119 external bird files this raised top-1 from 95 to 101 and HDBSCAN F1 from 0.375 to 0.532, while BirdNET alone remained stronger on field frogs. See the [field scan evaluation](evaluation.md#automatic-field-call-search).

**Compare groups.** Add `--shared-neighbors` to `--scan-field` to prioritize fewer false matches. Provide at least four independent sessions. The scan keeps the same timestamps and nearest matches. [Pair F1](evaluation.md#shared-neighbor-review) improved on noisy recordings but fell slightly on clean frog calls.

```sh
.venv/bin/python -m src.discover_calls --scan-field --shared-neighbors --input input.jsonl --output models/field_groups.json
.venv/bin/python -m src.discovery --production
.venv/bin/python -m src.discovery --production --shared-neighbors
```

The production commands write `models/audio_production/discovery.json` (`hdbscan_density` audio) and `models/audio_production/shared_neighbors.json` (session-disjoint `known_svd4_shared` audio) over the same `95` `clean_hybrid` alerts. In **Discovery → Acoustic**, the dashboard initializes to **HDBSCAN** (`useShared: false`) and toggles to **Known-SVD4 shared** (`/api/discovery?shared_neighbors=true`) while visual grouping (`empty_svd4_union_knn_k5_c055`) and species decisions stay unchanged. Legacy 94-alert reports (`src.discovery` and `src.discovery --shared-neighbors`, see [prepared benchmark](docs/training.md#shared-neighbor-review)) remain available separately.

**Search by example.** To investigate a call the classifier may have missed, select a row by ID and a four-second window. Window 0 starts at the beginning of the row. Window 1 starts four seconds later.

```sh
.venv/bin/python -m src.discover_calls --input input.jsonl --output models/matches.json --query-id audio --query-window 0
```

Search scans all audio rows offline, including known and noise decisions. It returns up to five timestamped matches from other sessions, one per session. Supply `session_id` for related files. Cosine similarity ranks clips for listening. It cannot establish identity.

In a [28-recording frog pilot](evaluation.md#frog-call-search), 23 queries found the same species in the top five. In the [multi-site evaluation](evaluation.md#multi-site-field-frogs-outside-birdnet), BirdNET retrieved a matching species for 31/32 eligible queries with verified locations and a manually timed call. Choosing the first non-silent window yielded 27/32. These results measure retrieval for human review.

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

Adaptive Data processed 1,650 evidence-review examples. A separate AutoScientist run trained a Qwen 3.5 2B LoRA adapter (`192` tensors, rank 16, alpha 32) on the original instructions. The [audit](evaluation.md#adaption-labs-verification) found that 787 enhanced examples preserved classification. Hosted Gemma preserved the decision in 8/8 cases without examples and 5/8 with them. In an offline deterministic head-to-head evaluation against exact base weights (`Qwen/Qwen3.5-2B`, rev `15852e8c...`) on 40 strictly held-out test cases ([results](evaluation.md#adaption-qwen-35-2b-base-vs-lora-head-to-head)), LoRA improved strict JSON & exact schema compliance from `0% → 100%`, guarded acceptance from `62.5% → 87.5%`, and latency `2.54×`, while still failing `4/4` conflicting multimodal pairs and miscalibrating held-out unknown priorities (`MAE 0.266` vs `0.307`). Local deterministic fusion and `grounded_text()` remain authoritative; examples remain disabled in normal use.

The optional hosted path checks for unsupported claims and adds missing candidates and sensor caveats from local evidence. [Offline replay](evaluation.md#offline-explanation-replay) verified the added context on all 13 previously accepted texts. The original acceptance results are unchanged.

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
- [BioCLIP-2](https://huggingface.co/imageomics/bioclip-2) (`imageomics/bioclip-2`, ViT-L/14 trained on TreeOfLife-200M, MIT license) — visual tower exported to pure-PyTorch `models/bioclip2_visual.pt`.
- [MegaDetector v1000-larch](https://github.com/agentmorris/MegaDetector/releases/tag/v1000.0) (`md_v1000.0.0-larch.pt`, YOLOv11L) — exported to ONNX (`models/megadetector_larch.onnx`) for pure-`.venv` offline inference.
- [DINOv2](https://github.com/facebookresearch/dinov2), pretrained weights via [timm DINOv2 small](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) and [timm DINOv2 large reg4](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m), Apache 2.0.
- [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (rev `15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache 2.0) for offline base-vs-LoRA evaluation against the Adaption AutoScientist adapter.
- TorchVision ResNet18 and Faster R-CNN MobileNet V3 pretrained models.
- [Adaption documentation](https://docs.adaptionlabs.ai/) for cloud dataset adaptation, training and inference.
- Individual dataset licenses and acquisition details are recorded in [data/README.md](data/README.md).
