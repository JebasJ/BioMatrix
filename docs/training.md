# Reproduce data and training

Run these commands from the repository root after [setting up the environment](../README.md#run-locally).

## Local artifacts

Choose the workflow before downloading or training anything. A fresh checkout can run the [source-only tests](../README.md#tests). The [Ghost Population bonus](../README.md#ghost-population) runs directly from its six CSVs. The wildlife workflows use the following local files.

| Workflow | Important inputs |
| --- | --- |
| BirdNET audio | `models/audio.pt`, `models/birdnet_transfer.joblib` and the cached encoder under `models/birdnet/` |
| DINOv2 images | `models/vision_selection.json`, `models/dino.joblib` and `models/dino_encoder.pt`. Optional localization uses the detector under `models/torch-cache/`. |
| Fusion and context | Validation reliability from `models/birdnet_metrics.json` and `models/dino_metrics.json`, regional records in `data/GBIF/occurrences.csv` and `data/Weather/western_ghats_weather.csv` |
| Catalog and dashboard | `data/processed/manifest.jsonl`, original media, `data/processed/audit.json`, `data/Western_Ghats/collected_annotations.csv`, `models/discovery.json` and `models/application_evaluation.json` |

Keep checkpoints, reports and class lists from the same training run together. The commands below write into local model and data directories. Initial collection and uncached pretrained encoders require network access.

## Prepare and train the baseline

Follow [data collection](../data/README.md#local-collection-and-reproducibility) first. Keep the raw dataset layout intact. Run this section to build the default models. The later experiments are optional.

```sh
.venv/bin/python -m src.prepare
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.cache_audio
.venv/bin/python -m src.train_audio --ssl-epochs 3 --epochs 16
.venv/bin/python -m src.train_vision --backbone resnet18
.venv/bin/python -m src.train_vision --backbone dinov2
.venv/bin/python -m src.select_vision
```

The audio baseline contrastively pretrains an encoder on unlabelled and training windows before supervised multilabel classification and environmental-noise detection. The vision models use pretrained ResNet18 and DINOv2 representations with balanced local classification heads. The selector chooses the visual model by validation performance and records the selected prefix (`vision` or `dino`) in `models/vision_selection.json`.

The BirdNET 3.0 transfer model uses 32 kHz audio, overlapping three-second views, pretrained embeddings and known-class scores, a local classifier, and a separately calibrated open-set decision. Animal labels outside the locally trained vocabulary provide anonymous novelty evidence. It requires the official pretrained checkpoint cached by `birdnet.load` under `models/birdnet/` (approximately 345 MB).

```sh
.venv/bin/python -m src.train_birdnet
.venv/bin/python -m src.discovery
.venv/bin/python -m src.evaluate
.venv/bin/python -m src.evaluation_summary
```

`src.prepare` creates source-group-separated training, validation and test manifests. The optional `scripts/expand_training_audio.py` collects additional annotated Western Ghats training recordings while leaving the original holdout intact. After collecting additional training data, rerun preparation, feature caching and acoustic training. Waveform mixtures and image degradation are generated exclusively from training samples. `src.evaluate` assesses separate held-out simulated pairs and degraded observations.

The local model reports are JSON artifacts in `models/`. The application selects models by validation evidence, while reported test results use held-out source groups. The raw dataset metadata and unlabelled source recordings remain available for future experiments.

## Reproduce the acoustic comparison

Start with the prepared data and trained BirdNET baseline above. The experiment uses the 80 supplemental training recordings. If missing, run `.venv/bin/python scripts/expand_training_audio.py` after the initial preparation, then rerun preparation, caching and baseline training.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.train_acoustic --train-detector
.venv/bin/python scripts/collect_audio_holdout.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_acoustic
```

Training excludes Western Ghats sessions that share a site and date with validation or test recordings. Validation selected a blend of BirdNET scores and a time-frequency call detector. The hybrid uses the same species ranking and keeps the baseline's decisions about unfamiliar calls and noise. Both are experimental. The API still defaults to the baseline.

Read `models/acoustic_candidate/comparison.json` for per-species results, mixed calls and uncertainty estimates. See [evaluation.md](../evaluation.md) for the decision. To try a single recording with the trained checkpoints, use the Python API.

```python
from src.features import decode_audio
from src.inference import WildlifeModels

samples = decode_audio("recording.flac", sample_rate_target=32000)
evidence = WildlifeModels(audio_variant="hybrid").analyze_audio(samples)
print(evidence.classification, evidence.candidates)
```

## Reproduce the targeted training run

Complete the acoustic comparison first so the 48 evaluation sessions are reserved. The downloader selects 42 more recordings from 28 other sessions. The audit and new training windows stay separate from the original manifest.

```sh
.venv/bin/python scripts/collect_targeted_audio.py
.venv/bin/python -m src.targeted_audio
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.train_acoustic --targeted --train-detector
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_acoustic --targeted
.venv/bin/python -m src.audit_timing
.venv/bin/python -m src.validate_targeted --timing
.venv/bin/python -m src.weight_acoustic
.venv/bin/python -m src.review_calls
```

Use `WildlifeModels(audio_variant="targeted")` for this checkpoint. Under `models/acoustic_targeted/`, `comparison.json` evaluates the full model and `site_validation.json` compares simpler classifiers on five held-out site groups. See the [results and limitations](../evaluation.md#targeted-training-expansion).

`timing.json` compares each recording's annotation times with shifted times. `weighting.json` tests training weights with the rest of the targeted model frozen. These diagnostics leave the model files and source labels unchanged. See the [timing audit](../evaluation.md#annotation-timing-audit) before interpreting the scores.

For offline review, extract `data/processed/targeted/call_review.zip` and record audibility, overlap and timing for the 12 WAV clips in a copy of `review.csv`. This exercise requires no model or API access.

## External audio comparison

Prepare the [source metadata](../data/README.md#external-audio-expansion), existing audio classifiers and `models/birdnet_features_mapped.npz` from the acoustic comparison. Keep `data/expansion` on a large local volume if needed. The first two commands access public archives. The last two run locally with the existing BirdNET cache.

```sh
.venv/bin/python scripts/collect_india_audio.py
.venv/bin/python scripts/collect_focal_audio.py
.venv/bin/python -m src.audio_expansion
.venv/bin/python -m src.audio_transfer
```

The India collector needs `type_A_metadata.csv`, `type_A_annotations.csv` and the two existing collected metadata files. It verifies ZIP member size and CRC. The focal collector reuses its frozen inventory when present. Preserve both inventories and the local split for repeatable comparisons.

Inspect `data/expansion/experiments/audio_transfer/`. The split file locks audio hashes and assignments before feature extraction. The coverage report counts source files and species. Four out-of-fold archives store training features and fold membership. The experimental heads and validation cutoffs are in `heads.joblib`. The [evaluation](../evaluation.md#external-audio-transfer) summarizes `comparison.json`. These commands leave the active BirdNET classifier and primary manifest unchanged.

After training, use `WildlifeModels(audio_variant="expanded").analyze_audio(samples, sample_rate=32000)` from `src.inference` with mono samples. The model changes candidate rankings and retains the default noise and novelty decisions. Use the same batch size and warm-up procedure when comparing scores on GPU. The batch CLI and dashboard still use the default. Fusion performance and runtime for the expanded variant remain unmeasured.

## Compare Perch and BirdNET

Prepare the [external audio comparison](#external-audio-comparison), the 48 additional sessions and `models/acoustic_targeted/timing.json`. Keep the original and targeted Western Ghats files present for the duplicate scan. The previous expanded model is a historical control. Its training split predates waveform screening.

[Google Perch 2.0](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2/2) takes 32 kHz mono audio. The [pinned ONNX conversion](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480) by Justin Chu is distributed under Apache 2.0. The collector verifies the 409,148,616-byte model and both label lists by size and SHA-256. Run the first two commands with network access. They keep the GPU runtime separate from the application environment.

```sh
.venv/bin/python scripts/collect_perch.py
uv pip install --python .venv/bin/python --target data/expansion/runtime/ort_gpu --no-deps onnxruntime-gpu==1.24.4
PYTHONPATH=data/expansion/runtime/ort_gpu .venv/bin/python -m src.perch --device cuda
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.benchmark_encoders
for device in cuda cpu
do
    for encoder in bird perch
    do
        PYTHONPATH=data/expansion/runtime/ort_gpu .venv/bin/python -m src.time_encoders "$encoder" --device "$device"
    done
done
```

CPU-only extraction works with `onnxruntime==1.32.0` and `.venv/bin/python -m src.perch`. Use a separate target for the CPU package if needed. Extraction reuses existing caches across devices. Move the cached NPZ files before comparing fresh extractions or changing audio in place. The cache checks paths, offsets, label order, model checksums and preprocessing version.

Inspect `data/expansion/experiments/perch/`. The [benchmark](../evaluation.md#perch-and-birdnet-comparison) writes `integrity.json`, `site_scores.npz`, `heads.joblib` and `comparison.json`. Each timing process writes a separate JSON file. The screened BirdNET head runs locally via `WildlifeModels(audio_variant="screened")` from `src.inference`. It uses the original rejection policy and needs no Perch runtime after training. Production and the previous `expanded` option are unchanged.

## Screened BirdNET and independent checks

Complete the encoder comparison above using the original inventory. Keep the cached BirdNET and DINOv2 models, the original acoustic candidate and the site scores. The following commands work offline. The priority comparison also needs the existing `models/adaption_source.jsonl` and `models/adapted_dataset.jsonl` exports.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.train_screened
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.oof_decision
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.ablate_detector
```

- `src.train_screened` refits ranking and rejection under `models/birdnet_screened/`. Inspect `comparison.json` for validation choices and matched fusion IDs. Use `WildlifeModels(audio_variant="screened_full")` to try it locally. Default BirdNET stays active.
- `src.oof_decision` refits classifiers and rejection models by group and writes `models/decision_experiment/oof_report.json`. The [priority comparison](../evaluation.md#out-of-fold-decision-input-check) uses the existing Adaption export without hosted calls.
- `src.ablate_detector` reuses `models/detector_ablation/call_detector_no_pv.pt` or trains the local detector for 24 epochs if missing. Inspect `report.json` in that directory for the barbet comparison.

After freezing the models, collect the [reserved recordings](../data/README.md#reserved-session-check) once with network access. The second command runs offline and writes `models/birdnet_screened/session_check.json`. Keep these sessions out of calibration and training.

```sh
.venv/bin/python scripts/collect_audio_check.py
.venv/bin/python -m src.check_audio_sessions
```

## Audio review and transfer checks

Complete the [screened model and session checks](#screened-birdnet-and-independent-checks) first. The following commands use cached media and checkpoints offline.

```sh
.venv/bin/python -m src.audit_alignment
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_audio_review
```

The first command tests whether a shared clock adjustment aligns labelled calls with spectrogram peaks. It leaves the labels unchanged. The second selects an accept/review rule on validation and verifies it matches the frozen configuration before evaluating any comparison cohorts. Reports go to `models/audio_review/alignment.json` and `comparison.json`.

To try the experimental rule locally, call `WildlifeModels(audio_variant="margin_review").analyze_audio(samples, sample_rate=32000)` from `src.inference`. Provide mono samples. This policy shares the production weights. The API and batch defaults remain unchanged.

Benchmark each variant in a fresh process on the same validation workload. The explicit variant flag writes separate reports under `models/audio_review/<variant>/batch_seek.json`. Compare the warm 1,000-row results and peak process RSS.

```sh
.venv/bin/python -m src.benchmark_batch --audio-variant baseline
.venv/bin/python -m src.benchmark_batch --audio-variant margin_review
```

For the [additional audio checks](../data/README.md#independent-audio-checks), the two collectors need network access, the earlier source inventories, cached GBIF search results and FFmpeg for AAC audio. Run the evaluators offline after collection.

```sh
.venv/bin/python scripts/collect_focal_check.py
.venv/bin/python scripts/collect_verified_calls.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.check_focal_calls
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_audio_review --verified
```

Read `focal.json` for whole-recording scores and `verified.json` for decisions on time-labelled unfamiliar calls. Both evaluations check decoded audio for exact duplicates against prior local media. Full-recording decoding can take a few minutes. Keep both cohorts outside training and threshold selection.

## Noise rejection checks

Complete the [audio review checks](#audio-review-and-transfer-checks) first. Collect [evaluation backgrounds and bird presence labels](../data/README.md#noise-and-bird-presence-controls) once with network access. The optional Warblr reader used PyArrow 26.0.1. Batch inference has no PyArrow dependency.

```sh
.venv/bin/python scripts/collect_backgrounds.py
mkdir -p data/expansion/datasets/warblr
curl --fail --location --retry 2 \
  https://huggingface.co/datasets/DynamicSuperb/BirdSoundDetection_Warblrb10k/resolve/956e6de86a7593c23ce7544416494bb49631c6e1/data/test-00000-of-00001-cc43b90bf8a0dd34.parquet \
  --output data/expansion/datasets/warblr/test.parquet
```

Run these commands offline with the original BirdNET checkpoint and audio caches.

```sh
.venv/bin/python -m src.evaluate_noise
.venv/bin/python -m src.evaluate_warblr
.venv/bin/python -m src.check_focal_calls
.venv/bin/python -m src.benchmark_batch --audio-variant noise_review
```

Read `noise.json`, `warblr.json`, `focal.json` and `noise_review/batch_seek.json` under `models/audio_review/`. The first command selects a rule on validation and stops before testing if the frozen rule differs. Outside-vocabulary species names in the diagnostic report identify the largest model scores. Only the `unknown` flag reaches review. Use [the batch CLI](../README.md#offline-jsonl-batch) with `--audio-variant noise_review` to try it on a separate output file. This experiment runs independently of margin review.

## Call-centered audio comparison

Start with the [screened BirdNET run](#screened-birdnet-and-independent-checks), `models/acoustic_targeted/timing.json`, [focal recordings](#audio-review-and-transfer-checks) and [DEMAND backgrounds](#noise-rejection-checks). Run both steps offline from the repository root using the cached BirdNET weights.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -m src.evaluate_call_views
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -m src.stress_call_views
```

The [comparison](../src/evaluate_call_views.py) fits ridge classifiers with alpha 1 and blends 65% mapped BirdNET scores with 35% local scores. [Short views](../src/call_views.py) start at 0, 1 and 2 seconds. Each contains two seconds of audio padded by half a second on either side. During inference, take the maximum BirdNET scores and mean embeddings across views. Only training uses call times.

Read the outputs in `models/call_views/` in this order.

1. `comparison.json` records the five site folds, crop coverage, validation choice and [known-species scores](../evaluation.md#call-centered-training-and-shorter-views). Secondary cutoffs maximize species F1 on training predictions held out by site, searching 0.05 through 0.50 in steps of 0.01. Ties favor the value closest to 0.31.
2. `heads.joblib` stores the experimental classifiers and encoder hash for the stress test. It leaves the deployed model intact.
3. `stress.json` records the seeded background assignment hash and [recording results](../evaluation.md#noisy-focal-recordings). Experimental rankings share the production rejection decisions. The separate `screened_full` entry uses its own rejection model.

The short-view cache occupied 107 MiB in `data/expansion/experiments/call_views/`. Its key covers the audio bytes, offsets, class mapping, crop version and encoder weights. Keep the cache and fitted models local.

## Paired audio audit

Use the [screened checkpoints and reserved sessions](#screened-birdnet-and-independent-checks), Western Ghats annotations and [India Ecoacoustics metadata](../data/README.md#paired-tamil-nadu-audio). The collector needs network access and streams selected archive members. Run it once. The last two commands run offline.

```sh
.venv/bin/python scripts/collect_paired_audio.py
.venv/bin/python -m src.audit_audio_pairs
.venv/bin/python -m src.review_audio_pairs
```

Read `models/audio_review/paired_audio.json` for hashes, duplicate checks, timing ranks and model scores. The audit decodes both sources at 32 kHz, keeps the same Western Ghats windows and labels, and compares both frozen models. It reports the [six new sessions](../evaluation.md#same-annotations-across-two-audio-releases) separately. The five earlier evaluation recordings are a subset of the existing 30.

For the listening exercise, extract `data/processed/targeted/paired_review.zip`. Each reviewer can listen to all 12 pairs independently in under two minutes of audio per pass. Rate A and B separately in a copy of `review.csv`. The indicated interval is in seconds. Both files can contain calls. Compare ratings before opening `models/audio_review/listening_key.json`.

The generator chooses one shared event per eligible training session, preferring less overlap and a duration near 0.75 seconds. It excludes quarantined recordings and shuffles the two sources with seed 2026. Only the review clips receive peak normalization. These ratings concern audibility and timing. Species confirmation requires expert review.

## Recurring unfamiliar calls

Prepare the [reserved sessions](#screened-birdnet-and-independent-checks), [focal and verified recordings](#audio-review-and-transfer-checks), original BirdNET validation and test predictions, and cached BirdNET 3.0 weights. Run the collector once with network access. Retain its search cache and inventories because public listings can change. The evaluation runs offline.

```sh
.venv/bin/python scripts/collect_discovery_check.py
.venv/bin/python -m src.evaluate_discovery
```

The [evaluator](../src/evaluate_discovery.py) checks split separation, recomputed window embeddings, contributor selection and decoded audio hashes. Each four-second input has three candidate two-second views at offsets 0, 1 and 2. Choose the largest logit margin over local species, human and equipment scores. For the profile variants, concatenate unit embeddings with outside-animal probabilities divided by their L2 norm floored at 0.1, then normalize again.

Compare production HDBSCAN with average linkage at cosine cutoffs 0.20 to 0.95 in steps of 0.05. Average linkage requires two distinct sessions per group. Select on validation pair F1, breaking ties by precision and then the stricter cutoff for each representation. The run stops if the selected method differs from the [offline review command](../README.md#recurring-call-review).

Read `models/discovery_experiment/comparison.json` for all [comparisons](../evaluation.md#recurring-unfamiliar-calls) and `recurrences.json` for matches and timestamps. Use `external_flagged` for the operational subset. The `external_all` diagnostic includes missed recordings. The separate `masked_density` diagnostic removes the same 12 global label scores from every external profile after window selection. Neither diagnostic changes the classifier, calibration or production discovery report.

## Adaption audit and export

Use the existing evidence instructions, adapted export, adapter archive and saved recognition evidence under `models/`. The first command audits the dataset and checkpoint metadata. The second refreshes the local-rules comparison without a hosted request.

```sh
.venv/bin/python -m src.adaption_audit
.venv/bin/python -m src.evaluate_adaption --local
```

To refresh an existing completed run, `.venv/bin/python -m src.adaption_pipeline download` reads `models/adaption_run.json` and uses `ADAPTION_API_KEY`. It downloads the export, requests the dataset report and sends held-out evidence for two hosted comparisons. This can consume credits. It launches no training. Keep exports and credentials private. Read the [audit results](../evaluation.md#adaption-labs-verification) before reusing any generated examples.
