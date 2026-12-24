# Reproduce data and training

Run these commands from the repository root after [setting up the environment](usage.md#setup). Check the [required files](usage.md#local-files) and [vision v2 instructions](usage.md#vision-v2) for the current 50-species head.

## Local artifacts

Choose the workflow before downloading or training anything. A fresh checkout can run the [source-only tests](usage.md#tests). The [Ghost Population bonus](usage.md#ghost-population) runs directly from its six CSVs. The wildlife workflows use the following local files.

| Workflow | Important inputs |
| --- | --- |
| BirdNET audio | `models/audio.pt`, `models/birdnet_transfer.joblib`, the cached encoder under `models/birdnet/`, and the Guarded BirdNET bank at `models/audio_rank/references.npz` |
| DINOv2 images | `models/vision_selection.json`, `models/dino.joblib` and `models/dino_encoder.pt`. Optional localization uses the detector under `models/torch-cache/`. |
| Fusion and context | Validation reliability from `models/birdnet_metrics.json` and `models/dino_metrics.json`, regional records in `data/GBIF/occurrences.csv` and `data/Weather/western_ghats_weather.csv` |
| Catalog and dashboard | `data/processed/manifest.jsonl`, original media, `data/processed/audit.json`, `data/Western_Ghats/collected_annotations.csv`, `models/discovery.json` and `models/application_evaluation.json` |

Keep checkpoints, reports and class lists from the same training run together. The commands below write into local model and data directories. Initial collection and uncached pretrained encoders require network access.

For a small offline batch check on public commit `9329be2`, supply your own
`audio_path` and `image_path` inputs. Direct paths work without the catalog.
Copy the checkpoints and model selection files for the modalities you use,
along with `data/GBIF/occurrences.csv`. The public commit loads the occurrence
table even for rows without coordinates. Include
`data/Weather/western_ghats_weather.csv` for dated ecological context, and
retain the validation metrics to reproduce the fusion weights.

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

## Confidence and explanation checks

Use the original BirdNET and DINOv2 heads, their metrics, processed indices and validation and test prediction archives. Run the following commands offline.

```sh
.venv/bin/python -m src.evaluate_confidence
.venv/bin/python -m src.check_investigation
.venv/bin/python -m src.batch --input input.jsonl --output review.jsonl --sensitivity
```

The first command fits logistic calibration on validation scores from accepted observations with visible candidates. It writes `models/species_confidence_evaluation.json` for both sensors and `models/species_confidence.json` for audio. Restart the API after regenerating the mapping. Missing or mismatched audio mappings disable the estimate.

The second command also requires the original media, [additional and reserved sessions](#screened-birdnet-and-independent-checks), the expansion cache `additional.npz` and local model weights. It writes `models/investigation_check.json` with prediction replay, cross-session checks and a validation sample for masking. See the [measured results](../evaluation.md#field-investigation-and-confidence).

## Prepare Guarded BirdNET

Use the cached BirdNET 3.0 encoder and historical transfer checkpoint. The
guarded policy adds mapped species probabilities and a training-only
reference bank built from the [external audio features](#external-audio-comparison).
It continues to use the original classifier for unfamiliar and noise
decisions. Mapping converts the Yellow-browed Bulbul from `Acritillas indica`
in BirdNET to the local label `Iole indica`.

```sh
.venv/bin/python -m src.evaluate_audio_rank --bank-only
.venv/bin/python -m src.evaluate_audio_production
.venv/bin/python -m src.evaluate_audio_production --application-only
.venv/bin/python -m src.discovery --production
```

The first command is needed when the bank is missing. The evaluation commands
write `models/audio_production/metrics.json` and `application.json` for the
dashboard. The discovery command uses the separately saved guarded test
archive. The original corpus and historical BirdNET archives are preserved.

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

## Reference call ranking

Use the original BirdNET checkpoint, the screened expanded ridge classifier, the external transfer manifest and cached features. The comparison also requires the additional and reserved Western Ghats recordings. Add `--focal` when the independent 70 recording set is available. All three commands run offline.

```sh
.venv/bin/python -m src.evaluate_audio_rank --focal
.venv/bin/python -m src.check_audio_rank
.venv/bin/python -m src.batch --audio-variant reference_rank --input input.jsonl --output ranked.jsonl
```

The [evaluator](../src/evaluate_audio_rank.py) builds `models/audio_rank/references.npz` from one pooled embedding per training focal recording. It checks group, recording and path separation. Each query votes for references by cosine similarity with softmax temperature 0.02. For long recordings it averages species votes over up to 15 non-overlapping windows on either side, including unlabelled audio. Two-second evaluation offsets run on separate stride grids. The target's mapped BirdNET score and screened ridge prediction supply the clip evidence.

Only accepted windows with a visible lead can change. The [ranker](../src/audio_rank.py) caps each new peak at the original peak. It uses the existing BirdNET encoder once per input and checks the saved encoder and head hashes. Batch files use at most 60 seconds. Catalog clips do not read surrounding audio.

Inspect `comparison.json` for [cohort results](../evaluation.md#reference-call-ranking) and `batch.json` for the three CLI runs, input and output hashes, timings and memory in `models/audio_rank/`. The disposable `grid/` cache stores recording features keyed by audio bytes and encoder weights. Inference only needs the reference bank, screened head and default audio artifacts.

## Reference-based audio review

Build the [training reference bank](#reference-call-ranking) first. Review uses its embeddings and the original BirdNET model. Only the evaluation checks the bank against the external transfer cache. Run offline with the additional and reserved recordings available. The extended evaluation also requires the independent focal and unfamiliar recordings.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_reference_review --validation-only
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.evaluate_reference_review --extended
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.check_audio_rank --variant reference_review
```

The [evaluator](../src/evaluate_reference_review.py) checks group, path and recording separation and reconstructs the training bank. It compares the saved rejection model with five refits of the novelty classifier, grouping validation rows by recording or Western Ghats site and date. It stops before scoring other cohorts if selection disagrees with the frozen policy.

The [review rule](../src/audio_review.py) requires a leading score of at least 0.15. A known call also needs a gap of 0.05, mapped BirdNET support of 0.05 and a reference vote of 0.005 for its leader. An ambiguous call needs a gap of 0.10 and the same local leader in BirdNET with a score of at least 0.30 that also exceeds the strongest outside score. This second path uses no reference vote. On accepted recordings only accepted windows contribute species scores.

Compare [cohort results](../evaluation.md#reference-based-audio-review) in `models/audio_review/reference.json` with the actual CLI outputs summarized in `reference_batch.json` in the same directory. The CLI check runs the default once and review twice, checks file hashes, and rejects changes to noise decisions, unfamiliar decisions or single-clip candidate order. Run `--audio-variant reference_review --investigate` with `src.batch` to see the decision evidence. Review scores have no fitted probability calibration.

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

Read `noise.json`, `warblr.json`, `focal.json` and `noise_review/batch_seek.json` under `models/audio_review/`. The first command selects a rule on validation and stops before testing if the frozen rule differs. Outside-vocabulary species names in the diagnostic report identify the largest model scores. Only the `unknown` flag reaches review. Use [the batch CLI](usage.md#offline-jsonl-batch) with `--audio-variant noise_review` to try it on a separate output file. This experiment runs independently of margin review.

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

Compare production HDBSCAN with average linkage at cosine cutoffs 0.20 to 0.95 in steps of 0.05. Average linkage requires two distinct sessions per group. Select on validation pair F1, breaking ties by precision and then the stricter cutoff for each representation. The run stops if the selected method differs from the [offline review command](usage.md#recurring-call-review).

Read `models/discovery_experiment/comparison.json` for all [comparisons](../evaluation.md#recurring-unfamiliar-calls) and `recurrences.json` for matches and timestamps. Use `external_flagged` for the operational subset. The `external_all` diagnostic includes missed recordings. The separate `masked_density` diagnostic removes the same 12 global label scores from every external profile after window selection. Neither diagnostic changes the classifier, calibration or production discovery report.

## Frog call search

Prepare the [recurring-call inputs](#recurring-unfamiliar-calls), the Type A annotation and metadata tables, ESC-50, and the cached models for all four [audio policies](#audio-review-and-transfer-checks). The first command uses GBIF and Zenodo. The second runs offline.

```sh
.venv/bin/python -m scripts.collect_frog_check
.venv/bin/python -m src.evaluate_frogs
```

Retain the [original inventory](../data/README.md#indian-frog-discovery-check) and metadata. Public listings change. The 22 December inventory SHA-256 was `0148ce349fec4932b6eb97e35d8cae2d6e48e4cd36d6d13694be03b6eee5410d`. The evaluator checks the frozen vocabulary, previous contributor names, session exclusions and decoded audio hashes before scoring the new recordings.

Read `models/discovery_experiment/frogs.json`. The `external` section separates full recordings, timed annotations, noise controls and unfamiliar alerts. For pair review, all representations share one default-selected window per file. The [search comparison](../evaluation.md#frog-call-search) uses the first four seconds of each focal file as a query and scans all four-second windows in eligible recordings. Both pools allow one match per contributor and up to five results. Only scoring uses reference species. Use [query mode](usage.md#recurring-call-review) to inspect a particular call.

## Field soundscape check

Prepare the [frog inputs](#frog-call-search), earlier inventories and cached models for the default, margin review and full screened policies. The collectors use Zenodo. The evaluation runs offline.

```sh
.venv/bin/python -m scripts.collect_wabad
.venv/bin/python -m scripts.collect_india_b
.venv/bin/python -m src.field_audio
```

The [audit](../src/field_audio.py) re-derives both inventories, checks file hashes, decodes every file and compares waveforms with earlier local audio. It stops on repeats within new files and excludes copies of earlier audio before inference. It refits the screened head with and without single-label Kerala files and scores both on validation. Karnataka and WABAD are diagnostics. It never scores the Madhya Pradesh holdout. Read `data/expansion/experiments/field_audio/report.json` for per-window decisions and the [results](../evaluation.md#field-soundscapes-and-weak-labels).

## Monotonic open-set review

Prepare the cached BirdNET 3.0 weights, original validation and test splits, reserved Western Ghats sessions, verified unfamiliar calls, WABAD, 70 focal birds, frog pilot, DEMAND and Warblr controls. Everything runs offline.

```sh
.venv/bin/python -m src.evaluate_monotonic
```

The [evaluator](../src/evaluate_monotonic.py) checks the frozen [rules](../src/monotonic_review.py) against 1,063 validation windows. Five folds keep the 307 source groups intact. Each fold refits the novelty head and selects review thresholds on its training groups. Species and noise models stay fixed. The new rules run only in evaluation. See `data/expansion/experiments/monotonic_review/report.json` and the [comparison](../evaluation.md#monotonic-open-set-audio-review).

## Clean pretrained audio comparison

Prepare the [monotonic review inputs](#monotonic-open-set-review), the [Perch caches](#compare-perch-and-birdnet) (`data/expansion/experiments/perch/{original,expansion}.npz`), the [multi-site frog benchmark](#multi-site-birdnet-absent-frog-benchmark) and the verified [India Type B holdout](#field-soundscape-check). Both commands run offline and leave production default BirdNET untouched.

```sh
.venv/bin/python -m src.evaluate_clean_audio
.venv/bin/python -m src.evaluate_clean_audio --score-holdout
```

The [evaluator](../src/evaluate_clean_audio.py) verifies that [select_dual_policy](../src/clean_audio.py) reproduces the frozen validation thresholds on the 1,063-row validation split before comparing six frozen policies (`baseline`, `screened_full`, `default_bn_mono`, `mapped_bn_mono`, `default_dual_mono` and `mapped_bn_dual_mono`) across nine diagnostic cohorts (`data/expansion/experiments/clean_audio/diagnostics.json`). Passing `--score-holdout` runs the one-shot frozen comparison on the 171 unseen Madhya Pradesh Type B recordings (`madhya_pradesh_holdout.json`) with 21-site paired bootstrap intervals; do not retune any threshold after inspecting that report. See the [results](../evaluation.md#clean-pretrained-audio-and-sealed-madhya-pradesh-holdout).

## Clean alignment audit and Clean Hybrid audio

Complete the [paired audio audit](#paired-audio-audit) and [clean pretrained audio comparison](#clean-pretrained-audio-comparison) prerequisites. The first command collects the remaining unique Western Ghats ↔ Type A pairs (88 total, reusing already-downloaded files); the remaining commands run offline.

```sh
.venv/bin/python -m scripts.collect_clean_cohort
.venv/bin/python -m src.clean_alignment
.venv/bin/python -m src.evaluate_clean_pipeline
.venv/bin/python -m src.evaluate_audio_production
.venv/bin/python -m src.evaluate_audio_production --application-only
.venv/bin/python -m src.discovery --production
.venv/bin/python -m src.discovery --production --shared-neighbors
```

`src.clean_alignment` runs the exhaustive 88-pair spectral timing audit, cross-file duplicate waveform scan, and rotated-file negative controls, writing `audit.json`, `clean_pool.jsonl`, `paired_raw.jsonl`, and `paired_aligned.jsonl` under `data/expansion/experiments/clean_aligned/` without altering the original benchmark. `src.evaluate_clean_pipeline` calibrates all clean candidates strictly on `clean_train`/`clean_cal` (310 disjoint timing-verified groups) and writes `pipeline_comparison.json` across all 12 cohorts. Production default `clean_hybrid` uses only BirdNET 3.0 and `models/birdnet_transfer.joblib` (no `references.npz` or Perch ONNX). See [evaluation results](../evaluation.md#clean-hybrid-birdnet-production-update).

## Multi-site BirdNET-absent frog benchmark

Prepare the [field soundscape inputs](#field-soundscape-check), cached BirdNET 3.0 and Perch 2.0 weights, ESC-50, Warblr and DEMAND controls. The collector uses GBIF and Zenodo; the evaluator runs offline.

```sh
.venv/bin/python -m scripts.collect_field_frogs
.venv/bin/python -m src.evaluate_field_frogs
```

Retain `data/expansion/datasets/field_frogs/synonyms.json`, `plan.json` and `inventory.json` (SHA-256 `5cd3c65e30a1c324c4890e00fc345e629fdedba30822eec20ef652dd81ac457f`). The [evaluator](../src/evaluate_field_frogs.py) verifies zero PCM overlap against 2,994 prior files, runs spectral timing checks on all 34 recordings, evaluates six frozen detection policies on annotated and unannotated windows, compares retrieval against 105 background controls and tests automatic discovery. Use `gps_verified` for site comparisons. It excludes unlocated recordings from both queries and gallery. Read `models/discovery_experiment/field_frogs.json` and the [results](../evaluation.md#multi-site-field-frogs-outside-birdnet).

## Automatic field call search

Prepare the [multi-site frog benchmark](#multi-site-birdnet-absent-frog-benchmark), ESC-50, Warblr, the 119 external bird recordings, default BirdNET and its mapped feature index. Run `.venv/bin/python -m src.evaluate_call_scan` offline. The script verifies the field inventory and session IDs, encodes recordings and compares first-window, recurrence and noise-filtered selection, as well as BirdNET, Perch, combined and two-stage encoders on identical noise-masked windows. It writes caches, `report.json` and `encoders.json` under `models/discovery_experiment/call_scan/`. Repeated session IDs in real surveys are supported by the [review CLI](usage.md#recurring-call-review) (`--scan-field` and optional `--scan-encoder combined`). This benchmark requires one file per session.

## Shared-neighbor review

Prepare the [original discovery inputs](#recurring-unfamiliar-calls), the audio expansion manifest and features, `birdnet_train.npz` and the [field scan caches](#automatic-field-call-search). Run locally with the default BirdNET model.

```sh
.venv/bin/python -m src.evaluate_neighbors
.venv/bin/python -m src.discovery --shared-neighbors
```

The evaluator compares 96 settings by cross-session pair F1. The objective gives 25% to 118 training recordings with their species identities hidden from clustering, 25% to the same recordings plus 60 training backgrounds, and 50% to 72 validation alerts. The evaluator checks the selected settings before running the test and field comparisons. Read the full grid in `models/discovery_experiment/neighbors_comparison.json`.

For each window, use the third closest distinct survey to set the neighborhood radius. Give equal weight to acoustic cosine distance and cosine distance between binary neighborhood memberships. If memberships are identical, use only acoustic distance. Complete linkage at distance 0.5 keeps groups spanning at least two sessions. Fewer than four usable sessions yield no groups. Memory grows quadratically with the number of windows.

The second command writes `models/discovery_experiment/shared_neighbors.json` separately from `models/discovery.json`. See the [comparison and limitations](../evaluation.md#shared-neighbor-review).

## AnimalCLAP validation

Prepare the [Perch comparison](#compare-perch-and-birdnet), mapped BirdNET features, original validation predictions and [development sample](../data/README.md#animalclap-development-sample). The optional model directory is `data/expansion/models/animalclap/`. It holds [animalclap_epoch020.pth](https://huggingface.co/risashinoda/animalclap/tree/882c7dbf52921b2cb478c991cc3a9f4b5127b8c8) and the [CLAP configuration](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a) files `config.json`, `merges.txt`, `preprocessor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` and `vocab.json`. The SHA-256 checked checkpoint includes the backbone.

```sh
uv pip install --python .venv/bin/python --target data/expansion/runtime/animalclap --no-deps transformers==4.57.3 huggingface-hub==0.36.0 tokenizers==0.22.1 regex==2026.12.19
PYTHONPATH=data/expansion/runtime/animalclap HF_HUB_OFFLINE=1 .venv/bin/python -m src.animalclap
.venv/bin/python -m src.animalclap_transfer
```

The final command requires the screened BirdNET classifier, field audits, Perch CPU runtime and expansion archives. It pools the two highest scoring windows for the file label and refits lightweight classifiers. Both evaluations run locally and write to `data/expansion/experiments/animalclap/`. See [results](../evaluation.md#animalclap-validation).

## Adaption audit and export

Use the existing evidence instructions, adapted export, adapter archive and saved recognition evidence under `models/`. The first command audits the dataset and checkpoint metadata. The second refreshes the local-rules comparison. The third rechecks accepted text from the saved hosted runs without contacting Adaption or modifying the archived answers.

```sh
.venv/bin/python -m src.adaption_audit
.venv/bin/python -m src.evaluate_adaption --local
.venv/bin/python -m src.evaluate_adaption --replay
```

To refresh an existing completed run, `.venv/bin/python -m src.adaption_pipeline download` reads `models/adaption_run.json` and uses `ADAPTION_API_KEY`. It downloads the export, requests the dataset report and sends held-out evidence for two hosted comparisons. This can consume credits. It launches no training. Keep exports and credentials private. Read the [audit results](../evaluation.md#adaption-labs-verification) before reusing any generated examples.

## Adaption Qwen 3.5 2B base vs. LoRA evaluation

Install the isolated inference runtime under `data/expansion/runtime/qwen` (without modifying `.venv`), download `Qwen/Qwen3.5-2B` (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`) under `data/expansion/cache/hf_qwen/Qwen3.5-2B`, extract `models/adaption_checkpoint.tar.part` to `data/expansion/models/adaption_lora`, and run the deterministic 40-case untruncated comparison offline:

```sh
.venv/bin/python -m src.evaluate_adaption_lora --max-new-tokens 768
.venv/bin/python -m src.adaption_audit
```

Writes `models/adaption_lora_evaluation.json` and updates `models/adaption_audit.json`. See [evaluation results](../evaluation.md#adaption-qwen-35-2b-base-vs-lora-head-to-head).

## Discovery upgrades and BioCLIP-2 + MegaDetector v1000-larch vision

With `imageomics/bioclip-2` (`2957b322...`), `timm/vit_large_patch14_reg4_dinov2.lvd142m` (`f3c408e7...`), and `md_v1000.0.0-larch.pt` cached under `data/expansion/`, extract cached features, benchmark discovery and vision upgrades strictly on disjoint validation splits, and build the pure-`.venv` offline production artifacts (`models/bioclip2_visual.pt`, `models/megadetector_larch.onnx`, `models/bioclip2.joblib`, `models/bioclip2_metrics.json`):

```sh
.venv/bin/python -m src.evaluate_discovery_upgrade
.venv/bin/python -m src.extract_vision_features --stage all
.venv/bin/python -m src.evaluate_visual_discovery
.venv/bin/python -m src.evaluate_vision_upgrade
.venv/bin/python -m src.train_bioclip2
.venv/bin/python -m src.select_vision
.venv/bin/python -m src.discovery --production
.venv/bin/python -m src.discovery --production --shared-neighbors
.venv/bin/python -m src.evaluate_audio_production --application-only
```

Live inference (`src/inference.py`, `src/vision_bioclip.py`, `src/sensitivity.py`) runs 100% offline inside `.venv` using only PyTorch and ONNX Runtime (no `open_clip` or `ultralytics` runtime dependency). See [vision results](../evaluation.md#vision-recognition-and-open-set-upgrade-bioclip-2--megadetector-v1000-larch) and [discovery results](../evaluation.md#discovery-and-clustering-upgrades-acoustic-and-visual).

## Trail-cam unknown expansion, overlap audio, `clean_hybrid` calibration, and Adaption v2 slice

All new large external datasets stay strictly under `data/expansion/datasets/` (symlinked to `/mnt/hdd2` to preserve `/home` space):

```sh
.venv/bin/python -m scripts.collect_trailcam_holdout
.venv/bin/python -m src.evaluate_trailcam_openset
.venv/bin/python -m src.train_bioclip2
.venv/bin/python -m scripts.collect_overlap_audio
.venv/bin/python -m src.evaluate_audio_overlap_upgrade
.venv/bin/python -m src.evaluate_clean_calibration
.venv/bin/python -m src.adaption_synthetic_v2
.venv/bin/python -m src.discovery --production
.venv/bin/python -m src.discovery --production --shared-neighbors
.venv/bin/python -m src.evaluate_audio_production --application-only
```

- `collect_trailcam_holdout` + `evaluate_trailcam_openset` + `train_bioclip2` build the `471`-image LILA.science disjoint WCS trail-cam validation/holdout cohorts, deterministically reconstruct the `bc773f3` legacy `cos_energy_zs` baseline via `build_legacy_cos_energy_zs_bundle` so legacy comparisons stay reproducible even after overwriting `models/bioclip2.joblib`, and train/calibrate `eb_knn_hybrid` (`models/bioclip2.joblib`, `5.5 MB`, `models/bioclip2_metrics.json`).
- `collect_overlap_audio` + `evaluate_audio_overlap_upgrade` fetch `407` strictly disjoint CC-BY-4.0 audio windows (`362` overlapping + `45` single-species: `180` AnuraSet Neotropical frog clips and `4` WABAD `EFFOR` Indonesia soundscapes yielding `227` overlapping 4s windows) and benchmark the exact production lead- and margin-capped 5-view secondary overlap booster (`encode_overlap_subviews` + `augment_overlap_candidates` with recording- / site-day-clustered & dyadic 95% CIs) and session-disjoint `known_svd4_shared` acoustic discovery (`0` shared evaluation groups).
- `src.discovery --production` writes `models/audio_production/discovery.json` (`hdbscan_density` audio + `empty_svd4_union_knn_k5_c055` visual, plain API response), while `src.discovery --production --shared-neighbors` writes `models/audio_production/shared_neighbors.json` (`known_svd4_shared` audio + `empty_svd4_union_knn_k5_c055` visual, the atlas default via `?shared_neighbors=true`), keeping dashboard algorithm toggles distinct with matching `audio_clustering` metadata.
- `evaluate_clean_calibration` fits and promotes zero-intercept temperature scaling strictly from `clean_cal` (`models/species_confidence.json`) BEFORE scoring the four retrospective evaluation cohorts (`models/clean_hybrid_calibration_evaluation.json`, disclosing `clean_cal` OOF Brier/ECE/log-loss regressions, earlier inspection of those cohorts, 3 shared Western Ghats site-days / 2 recording IDs between raw test and paired-aligned, and external Brier CIs spanning zero).
- `adaption_synthetic_v2` generates and audits `200` strictly unique, validation-sourced training-only synthetic conflict/out-of-sample examples (`60/60` decisive & confidence-consistent conflicts, `models/adaption_synthetic_v2.jsonl`, `models/adaption_synthetic_v2_audit.json`). The [local LoRA v2 run](../src/train_adaption_lora_v2.py) later trained a fresh adapter with these examples and the original instructions. See the [evaluation and split caveats](../evaluation.md#december-24-verification).
