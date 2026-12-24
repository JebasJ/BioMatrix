# Beyond the Canopy — Local evaluation

## December 24 verification

The [README](README.md#results) describes the prepared local system, including experiments after the development cutoff. [Commit 9329be2](https://github.com/JebasJ/BioMatrix/tree/9329be214b59246a1d0c9244f1bf4aa5cc66e198) predates those experiments. The earlier reports below keep their original cohorts and model versions. Local file references under `data/expansion/` and `models/` describe artifacts excluded from Git.

| Check | Observations and evidence |
| --- | --- |
| Vision v2 | [The 50-species head](src/train_bioclip2_v2.py) ranked 278/299 original known images and 138/147 images of ten added Western Ghats species correctly. The new iNaturalist collection used India-first queries with a global fallback. The scores describe species coverage, not a geographically isolated test. On original images, correct accepted predictions fell from 253 to 251. The additional black bear cohort scored 6/12. The head rejected 10/10 validation and 4/4 test leopards. See `GET /api/summary` under `vision.v2` and `data/expansion/models/bioclip2_v2/metrics.json`. |
| Global review | In the saved v5.2 examples, both cats stayed locally unfamiliar. [BioCLIP-2](src/vision_zero_shot.py) gave cosine similarities of 0.741 for leopard and 0.714 for lion. The lion example informed a display threshold. Treat both as illustrations. Adding hints changed zero decisions on 377 frozen v1 test images in `experiments/fusion_v2/visual_test.json` under the expansion directory. This check isolates the hints, not the change of vision head. |
| Local calls | Clean Hybrid BirdNET ranked the right species first in 124/756 original and 69/379 reserved Western Ghats windows. The [alignment study](#clean-hybrid-birdnet-production-update) scored 665/816 on 41 aligned files, including 43/99 on the 13-file unseen subset. Timed India scored 274/286. The original and aligned evaluations share source material. These scores use separate denominators. |
| Global calls | The v5.2 audio benchmark used the first annotated non-local call from each of 18 recordings. BirdNET hit 10/18 at rank one and 16/18 in the top three. Perch hit 11/18 at rank one. These are raw per-model ranks including locally rejected clips. None of the three global audio models identified a frog species correctly on 60 field and focal clips. The local gate rejected 15/17 DEMAND excerpts and suppressed global suggestions on those 15. See `data/expansion/experiments/pretrained_global_v5_2/`, particularly `audio_base.jsonl`, `audio_on.jsonl`, `birdnet_v3_global.jsonl` and `perch_v2_global.jsonl`. |
| Fusion | [Validation replay](src/evaluate_fusion_v2.py) retained v1. The frozen test replay deferred 17/17 decisive conflicts and 21/60 mismatches overall. On 68 simulated same-species pairs, 66 ranked correctly and 38 were accepted, all correctly. The replay predates vision v2. See `data/expansion/experiments/fusion_v2/fusion.json`. |
| Discovery | The UI requests `/api/discovery?shared_neighbors=true` for Shared SVD4. It scores 61.2% purity, 0.491 pair F1 and 66.3% coverage on 95 audio alerts. The screenshot shows the smaller review queue. Plain `/api/discovery` supplies HDBSCAN. Both return 87.8% visual purity on 63 saved alerts. The separate [matched comparison](#discovery-and-clustering-upgrades-acoustic-and-visual) measured 91.1% purity on 81 images and reduced empty-frame pairs from 64 to 3. |
| Ghost Population | [Site-grouped CAL evaluation](#ghost-population) gave 0.958 loss AUC, 0.056 Brier and 0.012 ECE. The API returns three separate 30-unit plans with zero solver gap. BLIND has 19 sites, CAL 15 and combined 23. Each includes at least two sites in every region. The CAL screenshot shows the default tab. Hidden BLIND labels prevent a direct accuracy check. |
| Adaption AI | Adaptive Data preserved 787/1,650 classifications in the export. After AutoScientist v1, a [fresh local Qwen adapter](src/train_adaption_lora_v2.py) used the original instructions and 200 synthetic examples. On the same 40 retrospective cases, 40 outputs were valid JSON, 39 passed the explanation guard and 34 met all unassisted strict checks. The guard augmented 24 accepted texts. Internal validation shared original samples with training in 21/94 rows. Five test cases shared a site-day with the training pool despite zero shared sample IDs. See `models/adaption_lora_v2_evaluation.json`. This measures agreement with upstream decisions. |
| Verification | The [v5.2 pytest selection](docs/usage.md#tests) passed 124 tests. The stored run log is `data/expansion/experiments/pretrained_global_v5_2/pytest.log`. Later frontend checks covered iNaturalist playback and theme switching. |

## December 23 benchmark history

**Updated 23 December 2026.** Clean Hybrid BirdNET (`clean_hybrid`, with gate-frozen multi-view secondary overlap boosting and `clean_cal` zero-intercept temperature calibration), BioCLIP-2 + MegaDetector v1000-larch (`bioclip2`, upgraded with `eb_knn_hybrid` multimodal exemplar kNN + Empirical-Bayes per-class OOF open-set scoring), and upgraded production discovery (`empty_svd4_union_knn_k5_c055` visual; the earlier dashboard initialized to baseline `hdbscan_density` audio with `useShared: false` and toggled to promoted session-disjoint `known_svd4_shared` audio via `?shared_neighbors=true`) were active locally (post-cutoff local update; the pre-cutoff public commit `9329be2` predates these updates). Historical Default BirdNET (`baseline`), Guarded BirdNET (`guarded_birdnet`), DINOv2-Small (`models/dino.*`), and legacy HDBSCAN discovery (`models/discovery.json`) remain preserved and selectable/documented side by side. The original Western Ghats benchmark labels and audio stay completely untouched.

[Clean Hybrid audio](#clean-hybrid-birdnet-production-update) · [Vision upgrade](#vision-recognition-and-open-set-upgrade-bioclip-2--megadetector-v1000-larch) · [Discovery upgrade](#discovery-and-clustering-upgrades-acoustic-and-visual) · [Adaption Qwen LoRA](#adaption-qwen-35-2b-base-vs-lora-head-to-head) · [Recognition](#recognition-noise-and-novelty-detection) · [Fusion](#multimodal-and-degraded-input-evaluation) · [Ghost Population](#ghost-population) · [Verification](#verification)

## Performance summary

- **Current audio (`clean_hybrid`).** Calibrated strictly on 310 clean, timing-verified disjoint source groups (`clean_cal`, zero misaligned four-minute Western Ghats files), Clean Hybrid BirdNET requires only BirdNET 3.0 + `birdnet_transfer.joblib` (no `references.npz`, no Perch ONNX). Side by side: on the untouched raw original test it improves correct named accepts (`44 → 56`) with `0` empty knowns (`107 → 0`) and `64.6%` unfamiliar recall (`71.2%` vs `69.0%` on the timing-passing subset); on the exhaustive 41-file clean aligned paired cohort (`816` known / `503` unfamiliar) it jumps to `81.5%` top-1 (`+11.5 pp`, 95% CI `+3.2` to `+20.8`) and `544` vs `292` correct named accepts (`+17.8` to `+43.8` pp); on independent field cohorts it reaches `95.8%` Timed India top-1 (`228` vs `109` accepts), `87.4%` WABAD unfamiliar recall (`12` vs `175` false knowns), `100%` (`122/122`) on WABAD BERB/BRCAS, `87.8%` on 33 GPS-verified frogs (`0/576` false knowns vs `289`), `91.1%` (`93.3%` overlapping) on `180` newly collected AnuraSet Neotropical frogs (`0/180` false knowns), `98.7%` (`78/79`) on WABAD `EFFOR` Indonesia unfamiliar overlaps (`0/79` false knowns), and `93.6/hr` DEMAND outdoor events (`0` false knowns vs `98.4/hr` and `6` false knowns). Adding gate-frozen, top1- and margin-preserving 2-second Hann-tapered sub-window boosting (`encode_overlap_subviews` + `augment_overlap_candidates`, with pre-boost `decision_margin` preserving multimodal `decisive()` and conflict deferral) raises exact production overlap candidate recall on clean held-out synthetic 2-call `0.7×` (`120` mixes / `36` source recs) from `75.4% → 77.9%` (dyadic CI `0.0` to `+6.9` pp, both-found `55.0% → 59.2%`), `0.5×` (`36` recs) from `71.3% → 73.8%` (dyadic CI `0.0` to `+6.7` pp), WABAD Dong Nai real mixed (`310` windows / `50` recs) from `62.0% → 63.9%` (recording-cluster CI `+0.6` to `+3.8` pp; all-found `58.7% → 61.3%`), and untouched raw 14-pair overlap recall from `30.4% → 32.7%` (dyadic CI `0.0` to `+12.5` pp) with zero open-set gate changes. Zero-intercept temperature scaling (`T = 1.472`, fitted and promoted strictly from `clean_cal` alone in the revised code; honest `clean_cal` OOF regressions Brier `0.1874 → 0.1957`, ECE `0.1474 → 0.2093`, log loss `0.5734 → 0.5965`) improved point-estimate Brier score and ECE across all four retrospective evaluation cohorts (Timed India ECE `0.1376 → 0.0762`, 41-file aligned ECE `0.1221 → 0.0909`; the three external Brier CIs include zero and an earlier revision had already inspected them). [Production update](#clean-hybrid-birdnet-production-update).
- **Bug fixes verified.** Restored live fusion mismatch abstention from `10/59 (16.9%)` back to **`26/59 (44.1%)`** (reconciling passive-acoustic AudioMoth RMS quality in `decisive()` with saved evidence) and restored Guarded BirdNET synthetic two-call overlap recall from `18.5%` back to `25.0%` (`clean_hybrid` reaches **`32.7%`** raw 14-pair and **`77.9%`** clean held-out 120-pair `0.7×`).
- **Exhaustive audio alignment audit (`88/88` pairs).** Across all 88 unique same-date box matches between Western Ghats (`1,115` files) and India Ecoacoustics Type A, `83/88 (94.3%)` had different waveforms despite identical annotations; `13/88 (14.8%)` Western Ghats files passed spectral timing vs **`84/88 (95.5%)`** Type A (`6.3%` negative control across `4,422` rotated pairs), with `8` cross-duplicate recordings blocked.
- **Current vision (`bioclip2` with `eb_knn_hybrid`).** Pure-PyTorch `imageomics/bioclip-2` (ViT-L/14, TreeOfLife-200M) fused across full frame and ONNX Runtime MegaDetector v1000-larch (`md_v1000.0.0-larch.onnx`) animal crop with **multimodal exemplar kNN + Empirical-Bayes per-class 5-fold group-OOF z-normalization** (`eb_knn_hybrid`, zero source metadata at inference time; `models/bioclip2.joblib` `5.5 MB`, zero split leakage). On the untouched 377 held-out test images vs DINOv2-Small (and vs initial `cos_energy_zs` `bioclip2`): **known top-1 `82.3% → 92.3%`** (`+10.0 pp`, CI `+5.9` to `+14.3`), **macro F1 `0.815 → 0.901`** (`+0.086`, CI `+0.042` to `+0.137`), **unknown AUROC `0.814 → 0.887 → 0.896`** (WCS AUROC `0.927`), **unknown recall `51.6% → 57.8% → 67.2%`** (`43/64`), **WCS unknown recall `23.5% → 11.8% → 41.2%`** (`7/17`, WCS known false-unknown `4.9%` unchanged), **known false-unknown `14.0% → 8.0% → 6.7%`**, **noise/empty F1 `0.609 → 0.846 → 0.929`** (`13/14 = 92.9%` empty recall), **degraded-image top-1 `61.7% → 88.3%`**, and **same-species live multimodal fusion top-1 `82.4% → 97.1%`** (`0%` accepted error, `100%` decisive conflicts deferred). On newly collected strictly disjoint LILA.science trail-cam holdouts (`471` images across `370` unseen sites on `/mnt/hdd2`, CDLA Permissive 1.0): **`wcs_holdout`** (`264` imgs, `188` unseen SE Asia sites) unknown recall jumped **`32.8% (59/180) → 60.6% (109/180)`** (`+27.8 pp`, 95% CI `+19.5` to `+36.3`), unknown AUROC **`0.846 → 0.890`** (CI `+0.003` to `+0.096`), dark recall `40.5% → 56.8%`, partial recall `34.2% → 58.5%`, noise F1 `0.725 → 0.810` (caveat: pure-IR grayscale `n=15` stayed `26.7%`); **`wcs_cross_region_ood`** (`99` imgs, `98` LatAm/Africa unseen sites) unknown recall rose `51.3% → 53.8%` (`72.4%` IR) and noise F1 jumped **`0.357 → 0.762`** (CI `+0.202` to `+0.644`). [Vision upgrade](#vision-recognition-and-open-set-upgrade-bioclip-2--megadetector-v1000-larch).
- **Current discovery (`models/audio_production/discovery.json` & `shared_neighbors.json`).** The earlier dashboard initialized to baseline `hdbscan_density` audio (`models/audio_production/discovery.json`, `useShared: false`: `34.7%` purity, `0.325` pair F1, `4` clusters, `47.4%` coverage) with a genuinely distinct toggle (`?shared_neighbors=true`) to promoted session-disjoint **`known_svd4_shared`** (`models/audio_production/shared_neighbors.json`, projecting out the top-4 SVD basis of the 23 known-species training prototypes after excluding all `321` eval groups — `12` Western Ghats site-days plus ESC-50 and other recording groups, `0` overlap — before `shared_neighbors(cutoff=0.65)`): on `95` `clean_hybrid` alerts, purity rose `34.7% → 55.4% → 61.2%`, pair F1 `0.325 → 0.446 → 0.491`, clusters `4 → 14 → 16`, coverage **up** `47.4% → 61.1% → 66.3%` (pure-unknown coverage `87.5%`, mixed purity `100%`); on `119` external unfamiliar birds, pair F1 jumped `0.487 → 0.596` (`91.6%` cov); on `180` AnuraSet frog choruses, pair F1 jumped `0.083 → 0.149` (`95.6%` cov, `88.1%` prec). Promoted **`empty_svd4_union_knn_k5_c055`** on BioCLIP-2 for vision (fixed 81 `dino` alerts: purity `52.4% → 91.1%`, pair F1 `0.324 → 0.631`, coverage `51.9% → 69.1%`, empty pairs `64 → 3`; live 63 `eb_knn_hybrid` `bioclip2` alerts: purity `87.8%`, pair F1 **`0.531`**, precision `86.2%`, clusters `16`, coverage **`77.8%`**). [Discovery upgrade](#discovery-and-clustering-upgrades-acoustic-and-visual).
- **Adaption Qwen 3.5 2B base vs. LoRA and synthetic v2 slice.** Completed the deterministic untruncated (`max_new_tokens=768`, `bfloat16`, RTX 4060) head-to-head comparison of `Qwen/Qwen3.5-2B` (`15852e8c...`) vs. Base + AutoScientist LoRA (`192/192` tensors verified, probe max logit delta `13.99`) across 40 strictly held-out test cases (0% training overlap). LoRA lifted strict JSON & exact 4-key schema compliance from `0% → 100%`, guarded acceptance from `62.5% → 87.5%` (`+25.0 pp`, CI `+10.0` to `+40.0`), and speed `2.54×` (`6.87 s → 2.70 s`), while reducing unsupported claims (`7.5% → 2.5%`). However, LoRA still failed `4/4` conflicting multimodal pairs (`classification="known"`, `0/4` conflict caveat) and under-scored held-out unknown priorities (`MAE 0.266` vs `0.307`; train audio median confidence `0.995` vs test `0.247`), confirming deterministic local fusion and `grounded_text()` must remain authoritative. A lightweight, offline, strictly validation-sourced training-only augmentation slice (`src/adaption_synthetic_v2.py` → `models/adaption_synthetic_v2.jsonl`, `200` strictly unique prompts: `60/60` decisive & confidence-consistent conflicts, `40` noise/unk+known, `100` out-of-sample single-sensor) passed `200/200 (100%)` audit checks (`models/adaption_synthetic_v2_audit.json`, later used for [local LoRA v2](#december-24-verification)). [Adaption Qwen LoRA](#adaption-qwen-35-2b-base-vs-lora-head-to-head).
- **Recognition (historical raw baseline).** On known test observations DINOv2 achieved 82.3% top-1 and historical Default BirdNET achieved 16.5% (`125/756`). The corresponding test macro F1 scores were 0.815 and 0.168. The [validation scores](#recognition-noise-and-novelty-detection) served only for model selection.
- **New audio check.** On [39 reserved sessions](#reserved-western-ghats-sessions), default BirdNET ranked 141/379 known windows correctly but accepted only seven correct identifications. Keep the experimental model opt-in.
- **Audio alignment.** In a [cross-release audit](#same-annotations-across-two-audio-releases), only three of 36 pairs with shared annotation patterns had nearly identical waveforms. The audio source materially affected recognition scores.
- **Noise rejection.** [Experimental noise review](#recovering-unfamiliar-calls-from-noise) recovered 236/252 rejected windows with verified unfamiliar birds. A single recording group supplied 194 recoveries. Extra alerts on independent backgrounds limit deployment.
- **Field soundscapes.** On [60 timed Vietnamese soundscapes](#field-soundscapes-and-weak-labels), default flagged 272/515 non-local windows and full screened flagged 386. They accepted a local species on 67 and 70 of them. Adding 75 weakly labelled Kerala recordings lowered validation top-1 from 33.4% to 32.4%, so the training data stays unchanged.
- **Experimental audio review.** The [monotonic rule](#monotonic-open-set-audio-review) raised unfamiliar detections on WABAD from 272 to 490/515. Original-test unfamiliar recall fell from 66.2% to 56.2%. Default BirdNET stays active.
- **Frog discovery.** [Search by example](#multi-site-field-frogs-outside-birdnet) retrieved the same species in the top five for 31/32 eligible GPS-verified queries with annotated calls. Without timestamps, [automatic field search](#automatic-field-call-search) retrieved 30/32 in the top five. Requiring both returned windows to contain annotated calls gave 24/32.
- **Fusion.** The gate ranked the correct species first for 56/68 simulated clean pairs, equal to image-only. It accepted 37/68 as known, all correct. It abstained on 26/59 mismatches, including all 24 decisive conflicts.
- **Discovery.** Known candidates survived in 124/144 correctly flagged mixed windows. Default acoustic and visual cluster purity was 31.3% and 52.4%. [Shared neighbors](#shared-neighbor-review) raised acoustic purity to 58.0% and pair F1 from 0.160 to 0.487, with lower mixed-call coverage. A [separate recording review](#recurring-unfamiliar-calls) achieved pair F1 of 0.652 on 106 external alerts. F1 fell to 0.317 when all 12 target species scores were removed.
- **Adaption Labs.** The [export audit](#export-fidelity) found 787 of 1,650 classifications preserved. Hosted explanation acceptance was 8/8 without adapted examples and 5/8 with them. The baseline remains active for hosted explanations.
- **Ghost Population.** The dynamic model reduced Brier error by 78.0% relative to raw detection and 59.3% relative to effort adjustment on held-out CAL sites. The [BLIND field plan](#field-allocation) used all 30 units for 19 sites and matched greedy value at zero solver gap. BLIND accuracy remains unknown.

## Clean Hybrid BirdNET production update

**Promoted 23 December 2026 (post-cutoff local default; `baseline` and `guarded_birdnet` remain selectable via `--audio-variant`).** Before promoting a new production default, we fixed two concrete audio regressions, completed an exhaustive zero-leakage alignment audit across every matchable Western Ghats ↔ India Ecoacoustics Type A recording, and calibrated clean open-set audio pipelines strictly on timing-verified, site-disjoint audio (`clean_train` + `clean_cal`, zero misaligned four-minute Western Ghats files).

### Bug fixes verified before promotion

1. **Live fusion mismatch discrepancy (`26/59` vs `10/59`).** Historical cached evaluation (`src/evaluate.py` `split_evidence()`) hardcoded `quality = 0.8`, whereas live `audio_quality()` (`RMS / 0.015`) placed `53/106` passive-acoustic AudioMoth test clips at `0.108–0.199` (4–8× above the `0.025` silence floor, with BirdNET peak-normalizing internally and reaching up to `0.978` confidence). Because `decisive()` in `src/fusion.py` applied the `0.20` image floor to audio, live fusion dropped `17/26` confident disagreeing audio calls (`24 → 8` decisive disagreements, `26/59 → 10/59` mismatch abstentions). Setting `AUDIO_DECISIVE_QUALITY = 0.025` (matching `analyze_audio`'s silence gate while retaining `IMAGE_DECISIVE_QUALITY = 0.20`) restored exact **`26/59 (44.1%)`** live mismatch abstention (`24/24` decisive disagreements for `baseline` and `guarded_birdnet`, `22/22` for `clean_hybrid`) and `56/68 (82.4%)` clean top-1 (`0%` clean accepted error).
2. **Synthetic two-call overlap recall regression (`25.0% → 18.5%`).** In `src/audio_production.py`, `apply_policy()` previously zeroed rank `#5+` on `unknown` windows (dropping candidate `#5` from `ModalityEvidence.candidates`, `limit=5`) and divided secondary co-calling species by `3×` after single-label `T=0.02` softmax reference voting. Preserving co-occurring multilabel secondary evidence supported by both baseline and mapped BirdNET (`np.minimum(multi, baseline)` bounded without altering top-1 or any `≥ 0.10` margin) and retaining non-zero rank `#5+` below rank 4 on `unknown` windows restored `guarded_birdnet` overlap recall to **`25.0%`**; direct mapped multilabel scoring in `clean_hybrid` raised it further to **`30.4%`**.

### Exhaustive Western Ghats ↔ India Ecoacoustics Type A audit (`88/88` pairs)

Using `scripts/collect_clean_cohort.py` and `src/clean_alignment.py` (`data/expansion/experiments/clean_aligned/audit.json`), we collected and audited every unique same-date box match between Western Ghats `annotation.csv` (`1,115` files) and India Ecoacoustics Type A (`22` states): `67` high-confidence pairs (`≥ 5` shared boxes) plus `21` low-box pairs (`1–4` shared boxes) = **`88` unique pairs** (`0` ambiguous).

| Audit tier | Unique pairs | Different waveform | WG timing pass (`≥95%`) | Type A timing pass (`≥95%`) | Actions (`replace` / `retain` / `unresolved`) | Duplicate-blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All unique matches | 88 | 83 (94.3%) | 13 (14.8%) | **84 (95.5%)** | 71 / 13 / 4 | 8 |
| High confidence (`≥ 5` boxes) | 67 | 63 (94.0%) | 11 (16.4%) | **65 (97.0%)** | 54 / 11 / 2 | 6 |
| Low box (`1–4` boxes) | 21 | 20 (95.2%) | 2 (9.5%) | **19 (90.5%)** | 17 / 2 / 2 | 2 |

Rotated-file negative controls across all `67` high-confidence pairs passed `280/4,422 (6.3%)`. Partitioning strictly by site, date and timestamp against all prior splits produced:
- **`clean_train` (`767` groups, `4,182` windows):** `3,147` timing-verified known + `910` ESC-50 noise + `125` clean unfamiliar (zero misaligned four-minute files, zero overlap with `clean_cal` or any held-out cohort).
- **`clean_cal` (`310` strictly disjoint groups, `935` windows):** `444` timing-verified known + `188` clean unfamiliar + `303` ESC-50 noise (used exclusively to fit open-set thresholds and ridge blend weights).
- **Held-out clean paired cohort (`41` non-duplicate files strictly disjoint from train and validation, `816` known + `503` unfamiliar windows):** `2` original test pairs + `7` reserved/additional pairs + `19` eval-session-only pairs + `13` completely unseen site-date pairs (`34` replace, `6` retain, `1` unresolved).

### Clean-calibrated pipeline shootout and promotion (`pipeline_comparison.json`)

Seven frozen systems were calibrated strictly on `clean_train`/`clean_cal` (`max_false_unknown = 0.20`) and compared across all 12 cohorts plus live fusion and robustness. On `clean_cal`, `clean_hybrid` (`CleanHybridPolicy(tau_local=0.02, tau_gap=2.0, tau_rescue=0.10, tau_rescue_gap=-0.5, amb_local=0.05, amb_gap=0.5, min_species=0.15, min_margin=0.10, use_dual=False)`) ranks directly from mapped BirdNET 3.0 probabilities, enforces the monotonic outside-animal and negligible-local unknown guard, preserves legacy prototype unknown flags on weak windows, rescues clear uncontested local calls (`local ≥ 0.10`, `gap ≤ −0.5`, `score ≥ 0.15`, `margin ≥ 0.10`), and eliminates empty-candidate `known` decisions — using **only** BirdNET 3.0 and `birdnet_transfer.joblib` (no `references.npz`, no Perch CPU ONNX overhead).

| Cohort (Metric) | Historical `baseline` | Fixed `guarded_birdnet` | Clean `mapped_mono` | **Promoted `clean_hybrid`** | Clean `dual_hybrid` (BN+Perch) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Raw Original Test (`756`k / `539`u)** Top-1 · Corr named · Empty · Unf rec | 125 · 44 · 107 · 66.2% | 139 · 52 · 107 · 66.2% | 124 · 76 · 0 · 43.6% | **124 · 56 · 0 · 64.6%** | 124 · 56 · 0 · 62.9% |
| **Original Test Timing-Passing Subset** Top-1 · Corr named · Unf rec | 102 · 33 (46 emp) · 69.0% | 112 · 42 (46 emp) · 69.0% | 98 · 65 · 52.2% | **98 · 47 (0 emp) · 71.2%** | 98 · 47 · 68.0% |
| **41-File Paired Raw WG (`816`k / `503`u)** Top-1 · Corr named · Unf rec | 153 (18.8%) · 77 · 60.6% | 145 (17.8%) · 73 · 60.6% | 136 · 125 · 14.3% | 136 · 115 · 41.6% | 136 · 118 · 43.9% |
| **41-File Paired Clean Aligned (`816`k / `503`u)** Top-1 · Corr named · Unf rec | 571 (70.0%) · 292 · 70.2% | 666 (81.6%) · 319 · 70.2% | 665 · 567 · 37.0% | **665 (81.5%) · 544 · 68.6%** | 665 · 536 · 67.6% |
| **39 Reserved WG (`379`k / `464`u)** Top-1 · Corr named · Unf rec · Unf acc | 141 · 6 · 32.5% · 251 | 140 · 6 · 32.5% · 251 | 69 · 53 · 41.6% · 207 | **69 · 35 · 55.6% · 169** | 69 · 24 · 54.5% · 168 |
| **Timed External India (`286`k / `655`u)** Top-1 · Corr named · Unf rec · Unf acc | 247 · 109 · 63.7% · 187 | 251 · 110 · 63.7% · 187 | 274 · 256 · 71.8% · 139 | **274 (95.8%) · 228 · 82.9% · 95** | 274 · 242 · 77.6% · 104 |
| **70 Focal Known Birds** Hits · Corr / Wrong · Unk | 55 · 25 / 3 · 31 | 58 · 26 / 2 · 31 | 62 · 44 / 2 · 12 | **62 · 35 / 1 · 24** | 62 · 32 / 1 · 24 |
| **657 Verified Unfamiliar** Unf rec · False known | 50.5% · 51 | 50.5% · 51 | 57.5% · 18 | **59.7% · 8** | 58.9% · 10 |
| **60 WABAD Dong Nai Unf (`515`)** Unf rec · Named FK · Empty | 52.8% · 67 · 108 | 52.8% · 67 · 108 | 75.7% · 29 · 0 | **87.4% · 12 · 0** | 78.3% · 11 · 0 |
| **60 WABAD Dong Nai Mixed (`310`)** Top-1 · Corr / Wrong / Empty · Flag+Ret | 148 · 50 / 28 / 53 · 112 | 164 · 55 / 23 / 53 · 112 | 195 · 81 / 8 / 0 · 126 | **195 (62.9%) · 61 / 3 / 0 · 170** | 195 · 56 / 4 / 0 · 143 |
| **10 WABAD BERB+BRCAS (`122` unf)** Unf rec · Named FK · Empty | 92.6% · 2 · 3 | 92.6% · 2 · 3 | 100.0% · 0 · 0 | **100.0% · 0 · 0** | 100.0% · 0 · 0 |
| **33 GPS-Verified Frogs (`576`)** Unf rec · False known | 34.4% · 289 | 34.4% · 289 | 87.7% · 0 | **87.8% · 0** | 82.3% · 0 |
| **Madhya Pradesh Secondary (`66` loc / `105` unf)** Hits · Wrong · Unf · FK | 17 · 16 · 73 · 21 | 18 · 16 · 73 · 21 | 28 · 1 · 99 · 4 | **28 · 0 · 101 (96.2%) · 2** | 28 · 0 · 99 · 3 |
| **Synthetic 2-Call Overlap Recall (`14` pairs)** | 25.0% | 25.0% | 30.4% | **30.4%** | 30.4% |
| **Live Fusion (`68` clean / `59` mismatch)** Clean top-1 · Err · Mismatch abst | 82.4% · 0% · 26/59 (44.1%) | 82.4% · 0% · 26/59 (44.1%) | — | **82.4% · 0% · 26/59 (44.1%)** | — |
| **Background Controls** ESC-50 · DEMAND out ev/hr (known) · Warblr abs known · Freefield abs runs | 36/38 · 98.4 (6) · 3 · 10 | 36/38 · 98.4 (6) · 3 · 10 | 36/38 · 93.6 (0) · 0 · 11 | **36/38 · 93.6 (0) · 0 · 11** | 36/38 · 93.6 (0) · 0 · 11 |

Paired 95% group-bootstrap intervals for **`clean_hybrid` vs `baseline`** confirm simultaneous gains in known recognition and open-set safety: **+3.2 to +20.8 pp** top-1 and **+17.8 to +43.8 pp** correct named accepts on the 41-file clean aligned cohort; **+20.5 to +51.2 pp** correct named accepts on Timed India; **+7.3 to +24.0 pp** top-1 on WABAD mixed; **+2.6 to +21.3 pp** unfamiliar recall (`−15.6` to `−1.6` pp false knowns) on verified unfamiliar calls; **+27.7 to +41.4 pp** unfamiliar recall (`−38.1` to `−24.8` pp false knowns) on WABAD unfamiliar; and **+39.2 to +66.7 pp** unfamiliar recall (`−63.7` to `−35.4` pp false knowns) on the 33 GPS-verified frog recordings. On production discovery (`src.discovery --production`), default HDBSCAN acoustic purity rose from `31.3%` to **`34.7%`** (`100%` mixed subgroup purity, `75.0%` pure unknown purity; shared neighbors `55.4%` overall, `88.5%` pure unknown purity).

Adding a clean-aligned ridge head trained strictly on `clean_train` (`clean_ridge_hybrid_bn`, selected `alpha = 0.50`) raised synthetic overlap recall to `45.8%`, but widened false accepts on aligned unfamiliar windows (`163` vs `127`) and timed India (`116` vs `95`); adding Perch (`clean_dual_hybrid`) reduced unfamiliar recall across every independent field cohort while adding CPU ONNX overhead. `clean_hybrid` therefore won promotion cleanly. Note the remaining minor tradeoffs: on raw original test, `clean_hybrid` traded `124 → 110` mixed-call top-4 review hits (rescuing 9 mixed calls to `known`) and `−1.6 pp` unfamiliar recall (`66.2% → 64.6%`, CI `−9.8` to `+6.2` pp), while DEMAND indoor events moved `27 → 30/hr` (converting 3 false knowns) and Freefield1010 bird-absent excerpts moved `10 → 11` runs (`60 → 66/hr`). See [reproduction steps](docs/training.md#clean-alignment-audit-and-clean-hybrid-audio).

### Multi-view overlap boosting, external overlap audio, and unseen-site calibration (`audio_overlap_upgrade/report.json`, `clean_hybrid_calibration_evaluation.json`)

**Updated 23 December 2026 (`src/evaluate_audio_overlap_upgrade.py`, `src/evaluate_clean_calibration.py`, `scripts/collect_overlap_audio.py`).** Diagnosing the `30.4%` raw synthetic overlap recall showed that `13/14` test clips drawn by `robustness_evaluation()` are raw four-minute Western Ghats `.flac` recordings (single-call top-1 `21.4%`; `2` of those `13` recordings appear in the saved 88-pair waveform audit, while alignment of the other `11` is not directly established by that audit), whereas clean alignment-verified 2-call mixes already achieved `75.4%` candidate recall (`91.0%` on 93 real multi-label aligned clips). To boost brief secondary overlapping callers without altering `clean_hybrid`'s open-set gate, top-1 lead, calibration, or multimodal conflict gating, we promoted **gate-frozen, top1- and margin-preserving 2-second Hann-tapered sub-window pooling** (`BirdnetEncoder.encode_overlap_subviews` + `augment_overlap_candidates` + pre-boost `ModalityEvidence.decision_margin`): secondary species scores from `[0:2s]`, `[1:3s]`, and `[2:4s]` are capped strictly below the 2-view lead score, the `0.10` `decisive()` margin, and the `max(0.25, 0.65 * lead)` fusion credible-set cutoff on known-eligible windows, leaving `outcomes`, `first.confidence`, `decisive()`, and multimodal conflict deferral **100% identical** to 2-view `clean_hybrid` (`0` false-positive inflation on validation unknowns `max≥0.15 = 0.033` and noise `0.000`). The table below benchmarks the **exact production `augment_overlap_candidates` scorer** (`bn_5view_prod`) with **recording-clustered / dyadic source-recording 95% CIs** (diagnostic-only unrestricted 5-view max is noted separately where it differs):

| Overlap / Multi-Species Audio Benchmark (`unique source recordings`) | `clean_hybrid` 2-view | **Exact Prod `bn_5view_prod`** | Clustered Paired Delta & 95% CI | Avg False Cands |
| --- | ---: | ---: | --- | ---: |
| **Clean Held-Out Synth 2-Call `0.7×` (`n=120`, `36` recs, dyadic)** Cand Rec · Both | `75.4%` · `55.0%` | **`77.9%` · `59.2%`** | `+2.5 pp` `[0.0, +6.9]` · both `+4.2 pp` `[0.0, +11.1]` | `1.73 → 1.81` |
| **Clean Held-Out Synth 2-Call `0.5×` (`n=120`, `36` recs, dyadic)** Cand Rec · Both | `71.3%` · `47.5%` | **`73.8%` · `52.5%`** | `+2.5 pp` `[0.0, +6.7]` · both `+5.0 pp` `[0.0, +13.5]` | `1.73 → 1.85` |
| **WABAD Dong Nai Real Mixed (`n=310`, `50` recs)** Cand Rec · All Found | `62.0%` · `58.7%` | **`63.9%` · `61.3%`** _(diag unrestricted: `66.3%` · `63.6%`)_ | **`+1.9 pp` [`+0.6, +3.8`]** · all **`+2.6 pp` [`+1.0, +4.6`]** | `1.01 → 1.09` |
| **41-File Clean Aligned Real Multi-Label Known (`n=93`, `5` recs across `4` site-day groups)** Cand Rec · All | `91.0%` · `78.5%` | `91.0%` · `78.5%` (`91.4%` top-1; _diag `92.5%`_) | `0.0 pp` `[0.0, 0.0]` | `1.70 → 1.80` |
| **Raw Untouched 14-Pair Robustness (`n=14`, `14` recs, dyadic)** Cand Rec | `30.4%` | **`32.7%`** | `+2.4 pp` `[0.0, +12.5]` | `2.79 → 2.79` |
| **NEW AnuraSet Frogs (`180` clips: `135` overlap / `45` single, 3 sites, CC-BY-4.0)** | `91.1%` unk (`93.3%` overlap), **`0/180` FK** | **Identical (`0/180` FK)** | Gate frozen on 2-view | — |
| **NEW WABAD `EFFOR` Indonesia (`227` overlap 4s: `148` mix / `2` recs, `79` unf, CC-BY-4.0)** | `98.7%` (`78/79`) unf, **`0/79` FK**; mix `8.1%` rec | **`0/79` FK**; mix **`8.8%`** rec (`43.9%` top-1; _diag `9.5%` / `46.6%`_) | `+0.7 pp` `[0.0, +1.3]` (distant chorus caveat) | `0.13 → 0.13` |

**Unseen-site `clean_hybrid` probability calibration (`models/clean_hybrid_calibration_evaluation.json`, `models/species_confidence.json`).** In the revised script, method selection and promotion (`promotion_decoupled_from_heldout: true`) are determined strictly from `clean_cal` alone (`341` accepted known predictions across `13` disjoint groups, observed accuracy `82.1%`) before evaluating the four audit cohorts: 1-parameter **zero-intercept temperature scaling** (`slope = 0.6792, intercept = 0.0`, `T = 1.472`) omits an intercept to avoid fitting a positive shift to `clean_cal`'s `82.1%` accepted base rate (unlike 2-parameter Platt `intercept = +1.318` or isotonic regression). **Honest caveats:** (1) On `clean_cal` 5-fold group OOF itself, zero-intercept temperature scaling regressed all three metrics — **OOF Brier `0.18742 → 0.19573`**, **OOF ECE `0.14736 → 0.20925`**, and **OOF log loss `0.57342 → 0.59648`** — because it intentionally omits a base-rate intercept. (2) Because an earlier revision had already inspected Timed External India, 41-file paired-aligned, and WABAD Dong Nai when deciding deployment, those cohorts are **retrospective evaluation checks** rather than prospectively pre-registered independent verification; additionally, original raw test and 41-file paired-aligned share `3` Western Ghats site-days and `2` original recording IDs. (3) While point estimates improved Brier score and ECE on all four evaluation cohorts (whereas Platt degraded Timed India and raw test), the **95% group-bootstrap Brier CIs for the three clean external cohorts all include zero** (encouraging point estimates, limited statistical certainty). Wired into `src/confidence.py`, API, and dashboard with `policy_sha256` verification and explicit unseen-site shift warnings:

| Retrospective Evaluation Cohort (Accepted Known Decisions) | `n` (`groups`) · Acc | Raw Brier → **Temp Brier** (95% CI) | Raw ECE → **Temp ECE** | Mean Pred Raw → **Temp** | Platt Brier (Overfit) |
| --- | --- | --- | --- | --- | --- |
| **Timed External India** | `324` (`10`) · `70.4%` | `0.2141` → **`0.2002`** (`[−0.040, +0.006]`) | `0.1376` → **`0.0762`** | `0.810` → **`0.745`** | `0.2200` (worse) |
| **41-File Clean Aligned** | `734` (`34`) · `74.1%` | `0.2059` → **`0.1956`** (`[−0.035, +0.005]`) | `0.1221` → **`0.0909`** | `0.768` → **`0.711`** | `0.1959` |
| **WABAD Dong Nai (Mixed + Unfamiliar)** | `76` (`29`) · `80.3%` | `0.2365` → **`0.2303`** (`[−0.028, +0.009]`) | `0.3116` → **`0.3090`** | `0.491` → **`0.494`** | `0.1503` |
| **Original Raw WG Test** (waveform mismatch) | `361` (`13`) · `15.5%` | `0.4553` → **`0.3940`** (`[−0.085, −0.036]`) | `0.5198` → **`0.4811`** | `0.675` → **`0.636`** | `0.5636` (worse) |

## Adaption Qwen 3.5 2B base vs. LoRA head-to-head

**Evaluated 23 December 2026 (`src/evaluate_adaption_lora.py` → `models/adaption_lora_evaluation.json`).** We verified all `192/192` LoRA tensors (`rank=16`, `lora_alpha=32`, `lora_dropout=0.0`, `96/96` language-model linear projections, archive SHA-256 `65d5b16a...`) from `models/adaption_checkpoint.tar.part` against the exact matching base weights **`Qwen/Qwen3.5-2B`** (HuggingFace revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, `Qwen3_5ForConditionalGeneration`, all `text_config` dimensions exact match). Attaching the adapter produced a verified forward-pass logit shift (`probe max_abs_logit_delta = 13.9863`, `mean = 1.8512`). Both arms ran deterministically (`do_sample=False`, `enable_thinking=False`, `max_new_tokens=768`, `bfloat16`, `use_kernels=False`, `transformers==5.27.1`, `peft==0.22.0`) on an **NVIDIA GeForce RTX 4060 (8 GB VRAM)** — zero truncation on either arm (`max_generated_tokens`: `643` Base, `169` LoRA). Peak VRAM was `4,373.6 MiB` allocated (`4,676 MiB` reserved, `1,333 MiB` RSS) for Base and `4,415.2 MiB` allocated (`4,712 MiB` reserved, `1,360 MiB` RSS) for Base + LoRA.

**Held-out design and confidence-shift audit.** `models/adaption_source.jsonl` was built from in-sample training predictions where known audio confidence averaged `0.9887` (median `0.9952`), whereas held-out test known audio confidence averages `0.3692` (median `0.2471`). To measure genuine generalization without training-confidence inflation, we constructed **40 strictly held-out test cases** (0% prompt or group overlap with `adaption_source.jsonl`): the `8` canonical single-modality cases (`canonical_8`), `20` stratified out-of-sample single-modality test cases (`heldout_single_20`), and `12` simulated multimodal test pairs (`heldout_multimodal_12`: 4 agreeing, 4 conflicting, 4 mixed/uncertain).

| Metric (40 strictly held-out test cases) | `Qwen/Qwen3.5-2B` Base | Base + Adaption LoRA | Paired Delta (LoRA − Base) | 95% Bootstrap CI | Local Rules Ref |
| --- | ---: | ---: | ---: | --- | ---: |
| Strict standalone JSON valid | `0/40 (0.0%)` | **`40/40 (100.0%)`** | `+100.0 pp` | `[+100.0, +100.0]` | `100.0%` |
| Recoverable JSON valid (fences stripped) | `40/40 (100.0%)` | `40/40 (100.0%)` | `0.0 pp` | `[0.0, 0.0]` | `100.0%` |
| Exact 4-key schema match | `0/40 (0.0%)` | **`40/40 (100.0%)`** | `+100.0 pp` | `[+100.0, +100.0]` | `100.0%` |
| Classification preserved (overall / 28 single-sensor) | `77.5%` / `85.7%` | **`87.5%`** / **`100.0%`** | `+10.0 pp` | `[0.0, +22.5]` | `100.0%` |
| Exact species list & no foreign names | `67.5%` | **`77.5%`** | `+10.0 pp` | `[0.0, +22.5]` | `100.0%` |
| Uncertainty caveat on uncertain cases (`n=19`) | `84.2%` | **`94.7%`** | — | — | `100.0%` |
| Missing-sensor caveat on single-sensor (`n=28`) | `3.6%` (`1/28`) | `17.9%` (`5/28`) | — | — | `100.0%` |
| Conflict caveat on conflicting pairs (`n=4`) | `0.0%` (`0/4`) | `0.0%` (`0/4`) | `0.0 pp` | `[0.0, 0.0]` | `100.0%` |
| Unsupported claims / modality contradictions | `7.5%` / `2.5%` | **`2.5%`** / **`0.0%`** | `−5.0 pp` | `[−12.5, 0.0]` | `0.0%` / `0.0%` |
| All strict checks unassisted | `0/40 (0.0%)` | **`9/40 (22.5%)`** | `+22.5 pp` | `[+10.0, +35.1]` | `100.0%` |
| Accepted by `grounded_text()` local guard | `25/40 (62.5%)` | **`35/40 (87.5%)`** | `+25.0 pp` | `[+10.0, +40.0]` | `100.0%` |
| Priority valid count / MAE / Pearson `r` | `38` / `0.3066` / `0.226` | `40` / `0.2659` / **`0.600`** | `−0.0356` (paired `n=38`) | `[−0.105, +0.028]` | `40` / `0.000` / `1.000` |
| Priority within `±0.05` / `±0.10` | `22.5%` / `27.5%` | `10.0%` / `22.5%` | `−12.5 pp` / `−5.0 pp` | `[−30.0, +5.0]` | `100.0%` |
| Mean latency / generated tokens / Jaccard to template | `6.87 s` / `341.5` / `0.090` | **`2.70 s`** / **`100.0`** / `0.236` | `2.54×` faster | — | `0.000 s` / `0` / `1.000` |

**Concrete failure examples and honest verdict:**
1. **Multimodal conflict override (`4/4` failures):** On `pair_conflict:0..3` (e.g., `Psilopogon viridis` audio vs `Muntiacus muntjak` camera trap, true `ambiguous` with `conflict=True`), LoRA overrode `classification` to `"known"` and assigned priority `0.210–0.213` on all four pairs without mentioning disagreement (`0/4` for both Base and LoRA); on `pair_conflict:1`, LoRA also contradicted itself on GBIF record counts in consecutive clauses.
2. **Noise + known fusion collapse (`pair_mixed:noise_audio+known_image`):** Given ESC-50 noise audio + high-confidence `Panthera tigris` image (`expected="known"`), LoRA emitted `classification="noise", candidates=[]`, discarding the tiger detection.
3. **Out-of-sample priority miscalibration:** On held-out unknowns (`canonical:WGH_0102`, true priority `0.746`; `canonical:wcs:607e1ba0`, true `0.850`), LoRA copied the raw classifier confidence (`0.278`, `0.241`) as `investigation_priority` instead of escalating priority, and defaulted to `0.21` (memorized from high-confidence training rows) on knowns.
4. **Verdict:** LoRA genuinely improves schema compliance (`0% → 100%`), latency (`2.54×` faster), single-modality preservation (`28/28` decisions, `100%` guarded acceptance without verbatim template collapse: `0/40` exact template matches), and reduces hallucinations (`7.5% → 2.5%`). However, it is **not safe as an unguarded decision or priority engine** (fails multimodal conflicts, miscalibrates priorities under train→test confidence shift, and still relies on `grounded_text()` to append missing caveats on `67.5%` of cases). Deterministic local fusion (`src/fusion.py`) and `grounded_text()` remain authoritative, and core PS2 / Ghost Population pipelines stay 100% offline.
5. **Training-only synthetic conflict & out-of-sample confidence slice (`src/adaption_synthetic_v2.py` → `models/adaption_synthetic_v2.jsonl`, `models/adaption_synthetic_v2_audit.json`):** The generator left `models/adaption_lora_evaluation.json` untouched and audited `200` strictly validation-sourced (`0` test rows, `200/200` unique prompts) training-only synthetic examples targeting every failure above: `60/60` explicit decisive multimodal conflicts (both modality and lead-candidate confidences aligned and passing `decisive()`), `40` noise/unknown+known multimodal pairs, `50` out-of-sample single-sensor knowns (audio mean confidence `0.503`, median `0.520` vs legacy `0.989`/`0.995`), and `50` out-of-sample unknowns/ambiguous cases (mean priorities: `known 0.387`, `ambiguous 0.516`, `unknown 0.722`). All **`200/200 (100.0%)`** passed every `adaption_audit.checks` and conflict-caveat rule.

## Discovery and clustering upgrades (acoustic and visual)

**Promoted 23 December 2026 (`src/evaluate_discovery_upgrade.py`, `src/evaluate_visual_discovery.py`, `src/discovery.py --production`).** Legacy `models/discovery.json` preserves baseline HDBSCAN clustering (`31.3%` audio on `94` legacy alerts; **`79.2%` image HDBSCAN on `63` current `bioclip2` alerts**, whereas the historical `52.4%` visual HDBSCAN figure was measured separately on the `81` legacy DINOv2 alerts). In production (`models/audio_production/`), `discovery.json` holds baseline `hdbscan_density` audio (`34.7%` purity) + promoted `empty_svd4_union_knn_k5_c055` visual, while `shared_neighbors.json` holds promoted session-disjoint `known_svd4_shared` audio + the same visual clusters so the dashboard toggle compares genuinely distinct acoustic algorithms with matching `audio_clustering` metadata. All unsupervised transforms (background/known SVD bases fitted strictly on disjoint training sessions/empty-camera sites) and clustering settings were selected strictly on disjoint dev/validation sets (`coverage ≥ 0.40` floor to prevent coverage collapse) and evaluated frozen on held-out test and independent field cohorts.

### Acoustic discovery (`data/expansion/experiments/discovery_upgrade/acoustic_report.json`, `audio_overlap_upgrade/report.json`)

Dev/validation selection (`focal_train` 118 recordings, `noise_train` 178 recordings, `validation` 72 alerts) showed that bird-domain PCA whitening overfit frogs (`0.540` / `0.293` F1) and `clean_hybrid_test` (`0.303` F1), whereas **`shared_neighbors`** generalized across cohorts (`55.4%` purity, `0.446` F1, `61.1%` cov on 95 `clean_hybrid` alerts). Follow-up validation diagnosis showed that projecting out the **top-4 SVD basis of the 23 known-species training prototypes** (`audio_known_basis`, fitted strictly on `birdnet_train.npz` after excluding ALL evaluation groups — `307` validation groups including `9` Western Ghats site-days plus ESC-50/other groups, and `321` test groups including `12` Western Ghats site-days plus ESC-50/other groups; `0` shared evaluation-group overlap, zero unknown labels) before `shared_neighbors(cutoff=0.65)` (**`known_svd4_shared`**) removed dominant known co-caller directions on mixed windows and lifted validation purity `52.2% → 71.4%` (`+19.2 pp`) and pair F1 `0.354 → 0.447` (`+0.093`). Promoted to `src/discovery.py --production --shared-neighbors` (`models/audio_production/shared_neighbors.json`, toggled via `?shared_neighbors=true`), while `src/discovery.py --production` (`models/audio_production/discovery.json`, earlier dashboard default with `useShared: false`) keeps baseline `hdbscan_density` for side-by-side dashboard toggling and legacy `models/discovery.json` / `models/discovery_experiment/shared_neighbors.json` remain intact:

| Acoustic Cohort | Default (`BirdNET + HDBSCAN`) | Earlier (`BirdNET + shared_neighbors 0.50`) | **Promoted Session-Disjoint (`known_svd4_shared 0.65`)** | Optional `Perch 2.0` / Hybrid |
| --- | --- | --- | --- | --- |
| **`clean_hybrid` Test (`95` alerts, `0` shared sessions)** Purity · Pair F1 · Cl · Cov (Uncl) | `34.7%` · `0.325` · `4` · `47.4%` (`52.6%`) | `55.4%` · `0.446` · `14` · `61.1%` (`38.9%`) | **`61.2%` · `0.491` · `16` · `66.3%` (`33.7%`)** | `62.3%` · `0.552` · `12` · `50.5%` |
| `clean_hybrid` Pure-unknown Purity · Coverage | `75.0%` · `18.8%` | `88.5%` · `75.0%` | `83.3%` · **`87.5%`** (mixed purity `100%`) | `88.9%` · `78.1%` |
| **119 External Unfamiliar Birds** Purity · Pair F1 · Cl · Cov | `40.0%` · `0.375` · `5` · `81.2%` | `93.0%` · `0.487` · `29` · `84.0%` | **`91.7%` · `0.596` · `28` · `91.6%`** (`95.4%` P) | `94.9%` · `0.310` · `24` · `66.7%` |
| **NEW AnuraSet All Frogs w/ Overlaps (`180`)** Purity · Pair F1 · Prec · Cov | — | `34.8%` · `0.083` · `84.5%` · `82.8%` | **`34.3%` · `0.149` · `88.1%` · `95.6%`** | **`0.166` · `94.0%` · `92.8%`** (Perch) |
| **NEW AnuraSet Single Frogs (`45`)** Purity · Pair F1 · Cov | — | `73.8%` · `0.472` · `93.3%` | `73.2%` · `0.467` · `91.1%` | **`78.1%` · `0.540` · `91.1%`** (Perch) |
| **Legacy `birdnet_test` (`94` alerts, kept on `0.50`)** Purity · F1 · Cov | `31.3%` · `0.160` · `54.3%` | **`58.0%` · `0.487` · `62.8%`** | `54.7%` · `0.460` · `66.0%` | `63.6%` · `0.590` · `40.4%` |
| **33 GPS-Verified Field Frogs** Purity · Pair F1 · Cl · Cov | `78.6%` · `0.658` · `4` · `84.9%` | `90.0%` · `0.634` · `8` · `90.9%` | — | **`93.3%` · `0.661` · `8` · `90.9%`** |
| **121 Field Frogs + 88 Controls** Pair F1 · Cl · Cov | `0.216` · `2` · `83.1%` | `0.451` · `18` · `89.8%` | — | **`0.609` · `14` · `74.6%`** |

### Visual discovery (`data/expansion/experiments/discovery_upgrade/visual_report.json`)

On the fixed 81 validation visual alerts (`23` disjoint training empty WCS camera sites for the rank-4 SVD background basis), **`bioclip2_full_bg4 + knn_union_k5_c055`** won strictly on validation (`val_F1 = 0.745`, `val_purity = 86.8%`, `18` clusters, `65.4%` coverage, `0` empty pairs) and was promoted to `src/discovery.py --production` (`visual_knn_clusters`).

| Visual Discovery Method (Fixed 81 `dino_test` alerts unless noted) | Purity | Pair F1 | Pair Prec / Rec | Clusters | Coverage (Uncl) | Empty-Frame Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`DINOv2-Small full + HDBSCAN`)** | `52.4%` | `0.324` | `21.4%` / `66.7%` | `3` | `51.9%` (`48.1%`) | `64` |
| `DINOv2-Small full + shared_neighbors` | `71.9%` | `0.346` | `45.0%` / `28.1%` | `21` | `70.4%` (`29.6%`) | `10` |
| `DINOv2-Large MD-crop + shared_neighbors` | `79.3%` | `0.408` | `52.5%` / `33.3%` | `21` | `71.6%` (`28.4%`) | `5` |
| `BioCLIP-2 MD-crop + shared_neighbors` (no SVD basis) | `73.0%` | `0.552` | `50.9%` / `60.4%` | `21` | `91.4%` (`8.6%`) | `7` |
| **Promoted (`BioCLIP-2 full + empty SVD4 + union-kNN k=5 c=0.55`) on fixed 81 alerts** | **`91.1%`** | **`0.631`** | **`73.6%`** / `55.2%` | **`19`** | **`69.1%` (`30.9%`)** | **`3`** |
| **Live production (`models/audio_production/discovery.json`) on 63 `eb_knn_hybrid` `bioclip2` alerts** | **`87.8%`** | **`0.531`** | **`86.2%`** / `38.4%` | **`16`** | **`77.8%` (`22.2%`)** | — |

## Vision recognition and open-set upgrade (BioCLIP-2 + MegaDetector v1000-larch)

**Promoted 23 December 2026 (`src/extract_vision_features.py`, `src/evaluate_vision_upgrade.py`, `src/train_bioclip2.py`, `src/vision_bioclip.py` → `models/bioclip2_metrics.json`).** Zero split leakage was verified across all `1,877` images (`0` groups, `0` paths, `0` source IDs crossing `train` `1,126` / `validation` `374` / `test` `377`). We benchmarked ten backbone + cropping combinations (`DINOv2-Small`, `DINOv2-Large-reg4`, `BioCLIP-2` TreeOfLife-200M ViT-L/14, and ensembles, with/without MegaDetector v1000-larch animal cropping) and eleven open-set novelty scorers (prototype+entropy, MSP, max-logit, free energy `T=1/2`, cosine prototype distance, Ledoit-Wolf Mahalanobis, BioCLIP-2 zero-shot generic-wildlife gap using zero held-out species names, and regularized validation-OOF combinations) calibrated strictly on disjoint validation camera sites/observations.

### Backbone & open-set benchmark (`data/expansion/experiments/vision_upgrade/benchmark_report.json`)

| Candidate (classifiers, noise blend & open-set calibrated strictly on validation) | Val Top-1 / Macro F1 / Unk AUROC | Test Top-1 | Test Macro F1 | Test Unk AUROC | Test Unk Recall | Test Known False-Unk | Test Noise F1 (Rec) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (`DINOv2-Small full`, `models/dino_metrics.json`)** | `—` / `0.768` / `—` | `82.3%` | `0.815` | `0.814` | `51.6%` | `14.0%` | `0.609` (`50.0%`) |
| `DINOv2-Small` + MD crop (`energy_t1`) | `83.2%` / `0.807` / `0.777` | `85.0%` | `0.825` | `0.810` | `43.8%` | `12.0%` | `0.963` (`92.9%`) |
| `DINOv2-Large-reg4` fused `[full, MD crop]` (`msp_inv`) | `93.2%` / `0.902` / `0.741` | `93.3%` | `0.916` | `0.824` | `46.9%` | `7.0%` | `0.923` (`85.7%`) |
| `BioCLIP-2` zero-shot MD crop (0 training) | `75.7%` / `—` / `—` | `76.3%` | — | — | — | — | — |
| `BioCLIP-2` full (`cosine_dist`) | `86.7%` / `0.878` / `0.800` | `90.0%` | `0.891` | `0.893` | `50.0%` | `1.3%` | `0.833` (`71.4%`) |
| `Ensemble` (`BioCLIP-2 + DINOv2-Large` fused, `msp_inv`) | `94.2%` / `0.917` / `0.784` | `94.7%` | `0.933` | `0.841` | `35.9%` | `4.4%` | `0.923` (`85.7%`) |
| **Validation Winner (`BioCLIP-2` fused `[full, MD crop]`, `cos_energy_zs`)** | `89.0%` / `0.881` / **`0.825`** | `92.0%` | `0.899` | **`0.888`** | **`59.4%`** | **`8.0%`** | **`0.923`** (`85.7%`) |
| **Promoted Pure-`.venv` Production (`BioCLIP-2 fp16` + `MDv1000-larch ONNX`)** | `88.7%` / `0.877` / `0.825` | **`92.3%`** | **`0.901`** | **`0.887`** | **`57.8%`** | **`8.0%`** | **`0.846`** (`78.6%`) |

Why `BioCLIP-2` fused beat `DINOv2-Large` and `Ensemble`: DINOv2-Large achieved higher closed-set accuracy (`93.3%–94.7%`), but its non-taxonomic features dragged open-set `unknown_auroc` down (`0.824–0.841`) and regressed `unknown_recall` (`35.9%–46.9%` vs `51.6%` baseline). `BioCLIP-2` fused won strict validation selection and improved **all six metrics simultaneously** while running completely offline in pure `.venv` (608 MB fp16 visual-only `models/bioclip2_visual.pt` + 101 MB `models/megadetector_larch.onnx`, verified `min_cos = 0.9997` vs `open_clip`, zero `open_clip` or `ultralytics` runtime dependencies).

### Paired 95% group-clustered CIs, trail-cam `eb_knn_hybrid` upgrade, and caveats (`models/bioclip2_metrics.json`, `trailcam_upgrade/openset_report.json`)

Validation diagnosis of the initial `11.8%` (`2/17`) WCS camera-trap unknown recall revealed that BioCLIP-2 already separated WCS unknowns strongly (WCS-only AUROC `0.908`), but single-centroid prototypes averaged daytime color and nighttime IR modes while global z-scoring shifted WCS scores `~0.20` below iNaturalist photos. Replacing global centroids with **multimodal exemplar kNN (`knn3_crop` + `knn3_fused`, stored as fp16 training exemplars; `bioclip2.joblib` shrank `14 MB → 5.5 MB`) + Empirical-Bayes per-class 5-fold group-OOF z-normalization** (`eb_knn_hybrid`: `0.35 knn3_crop + 0.25 knn3_fused + 0.25 energy + 0.15 zs_pred_dist`, `prior_m = 5.0`, zero source metadata at inference time), calibrated strictly on `orig_val` + `108` disjoint WCS validation frames (`wcs_extra_val`, `84` unseen sites), substantially narrowed the WCS recall gap (WCS `11.8% → 41.2%` vs iNaturalist `76.6%`) across both the untouched 377-image test and `363` held-out unseen-site trail-cam frames (`scripts/collect_trailcam_holdout.py`, `471` total LILA.science WCS images across `370` unseen sites, `291 MB` on `/mnt/hdd2`, CDLA Permissive 1.0, `0` overlap with the `1,877`-image manifest; legacy `cos_energy_zs` comparisons reproduce deterministically via `build_legacy_cos_energy_zs_bundle`):

| Metric (Held-Out Test `377` images & Disjoint LILA.science Trail-Cam Holdouts) | DINOv2-Small | Legacy `bioclip2` (`cos_energy_zs`) | **Promoted `bioclip2` (`eb_knn_hybrid`)** | Paired 95% CI vs Legacy `bioclip2` |
| --- | ---: | ---: | ---: | --- |
| **Original Test (`377`) — Known Top-1 (`299`) / Macro F1 (`40`)** | `82.3%` / `0.815` | `92.3%` / `0.901` | **`92.3%` / `0.901`** | `0.0` (vs DINO: `[+5.9, +14.3]` / `[+0.042, +0.137]`) |
| **Original Test — Unknown AUROC (`64`u / `299`k)** | `0.814` | `0.887` | **`0.896`** (WCS `0.927`, iNat `0.884`) | `+0.009` (`[−0.014, +0.029]`) |
| **Original Test — Unknown Recall (`64`)** | `51.6%` (`33/64`) | `57.8%` (`37/64`) | **`67.2%` (`43/64`)** | `+9.4 pp` (`[−1.7, +19.2]`) |
| **Original Test — WCS Unknown Recall (`17`) / Known FUK (`143`)** | `23.5%` / `10.5%` | `11.8%` (`2/17`) / `4.9%` | **`41.2%` (`7/17`) / `4.9%`** | **`+29.4 pp`** (`[0.0, +53.3]`) |
| **Original Test — iNat Unknown Recall (`47`) / Known FUK (`156`)** | `61.7%` / `17.3%` | `74.5%` / `10.9%` | **`76.6%` / `8.3%`** | — |
| **Original Test — Known False-Unknown (`299`)** | `14.0%` | `8.0%` | **`6.7%`** | `−1.3 pp` (`[−4.0, +1.0]`) |
| **Original Test — Noise / Empty F1 (`14` empty)** | `0.609` (`50.0%` rec) | `0.846` (`78.6%` rec) | **`0.929` (`92.9%` rec)** | `+0.082` (`[0.0, +0.260]`) |
| **Disjoint `wcs_holdout` (`264` imgs, `188` unseen SE Asia sites) — Unk Recall (`180`)** | — | `32.8%` (`59/180`) | **`60.6%` (`109/180`)** | **`+27.8 pp` (`[+19.5, +36.3]`)** |
| `wcs_holdout` Dark/Night (`74`) · Pure-IR (`15`) · Partial/Low-Conf (`123`) | — | `40.5%` · `26.7%` · `34.2%` | **`56.8%`** · `26.7%` · **`58.5%`** | — |
| `wcs_holdout` Unknown AUROC (`180`u / `45`k) · Unseen Known Top-1 / FUK | — | `0.846` · `88.9%` / `11.1%` | **`0.890`** · `88.9%` / `11.1%` | **`+0.044` (`[+0.003, +0.096]`)** |
| `wcs_holdout` Empty/Noise F1 (`39` empty) | — | `0.725` (`64.1%` rec) | **`0.810` (`82.1%` rec)** | `+0.086` (`[−0.009, +0.193]`) |
| **Disjoint `wcs_cross_region_ood` (`99` imgs, `98` LatAm/Africa sites) — Unk Rec (`80`)** | — | `51.3%` (`41/80`) (`65.9%` dark, `75.9%` IR) | **`53.8%` (`43/80`)** (`63.4%` dark, `72.4%` IR) | `+2.5 pp` (`[−6.0, +11.5]`) |
| `wcs_cross_region_ood` Empty/Noise F1 (`19` empty) | — | `0.357` (`26.3%` rec) | **`0.762` (`84.2%` rec)** | **`+0.405` (`[+0.202, +0.644]`)** |
| **Degraded Image Top-1 (`60`) & Live Fusion Clean / Degraded / 5 dB Noisy (`68`)** | `61.7%` · `82.4%` | `88.3%` · `97.1%` / `91.2%` / `97.1%` | **`88.3%` · `97.1%` (`0/38` err) / `91.2%` (`1/35 = 2.86%` err) / `97.1%` (`0/40` err)** | `100%` decisive conflicts deferred (`17/17` `clean_hybrid`) |

- **Honest trail-cam caveats:** (1) Pure-IR grayscale unknown recall on SE Asian `wcs_holdout` (`n=15`) remained **`26.7%` (`4/15`)** (diagnostic `ImageOps.autocontrast` lifted IR to `40.0%`, dark to `62.2%`, and AUROC to `0.895` while lowering unseen known FUK to `6.7%`; production keeps standard crops until dark-only contrast normalization is validated across daytime iNaturalist scenes). (2) On `wcs_cross_region_ood`, overall unknown recall rose `51.3% → 53.8%` and empty/noise F1 jumped `0.357 → 0.762`, but pure-IR unknown recall dipped **`75.9% → 72.4%`** (`22/29 → 21/29`) and dark unknown recall dipped **`65.9% → 63.4%`** (`27/41 → 26/41`).
- **Frozen fusion gate preserved:** Keeping `GATE = (0.35, 0.1, 0.55, 0.3)` preserves `clean_hybrid`'s audio decisive margin untouched while achieving `97.1%` clean fusion top-1 (`0%` accepted error) and `100%` abstention on all decisive disagreements (`17/17` `clean_hybrid`, `19/19` `baseline`/`guarded_birdnet`; `21/60` = `35.0%` overall mismatch abstention for `clean_hybrid`, `23/60` = `38.3%` for `baseline`/`guarded_birdnet`).

## Guarded BirdNET production update (superseded by Clean Hybrid BirdNET)

The live API and batch CLI combine mapped BirdNET 3.0 species scores, the
historical local classifier and 118 training-only reference recordings. The
local label `Iole indica` now receives direct BirdNET evidence from
`Acritillas indica`. The original classifier continues to determine
unfamiliar and noise decisions. Every pre-existing four-species review list
on an unfamiliar segment retains its members. Ranking retains the original
peak score and the app omits the historical probability calibration.

The validation search compared mapped weights, reference gain and optional
known-only vetoes. It required non-decreasing known top-1, correct named
accepts and mixed-call retention, without more wrong names or missed
unfamiliar alerts. The selected policy uses a maximum mapped weight of 0.35,
softens that weight when mapped scores are weak, and uses reference gain 2.
The selected veto is disabled. The original audio and labels were preserved.

| Same audio windows in both runs | Historical BirdNET | Guarded BirdNET |
| --- | ---: | ---: |
| Validation known top-1 | 141/386 | 154/386 |
| Original known top-1 | 125/756 | 139/756 |
| Original correct named accepts | 55 | 66 |
| Original wrong named accepts across all 1,598 windows | 350 | 339 |
| Original unfamiliar flagged | 357/539 | 357/539 |
| Original unfamiliar accepted as known | 77/539 | 77/539 |
| Original mixed windows with correct known review candidate | 124/144 | 124/144 |
| Reserved Western Ghats known top-1 | 141/379 | 140/379 |
| Timed India known top-1 | 247/286 | 251/286 |
| Timed India correct named accepts | 111 | 114 |
| Independently verified unfamiliar flagged | 332/657 | 332/657 |

The original paired, session-bootstrap 95% interval for the top-1 change was
−0.8 to +5.7 percentage points. False accepts on unfamiliar clips and
background alerts were preserved, including 27.0 indoor and 98.4 outdoor
DEMAND alert events per hour. Warblr bird-absence decisions matched on all
50 files. The historical gate still produces substantial false accepts on
some sites. The alias is now available to the ranker, though the original
benchmark contained zero first-place Yellow-browed Bulbul hits in either run.

For the live fusion comparison, both arms re-encoded the same test audio
files and used the same visual evidence and fusion settings. Both ranked
56/68 clean pairs correctly, accepted 47 correct clean pairs without a
wrong clean accept and abstained on 10/59 true mismatches. The older
cached-evidence comparison below used different audio evidence. On a small
synthetic two-call test, candidate recall fell from 25.0% to 18.5%. This
differs from the review-list preservation guarantee on already-flagged
unfamiliar windows.

The source-substitution study remains a separate diagnostic. On its 554 known
windows, guarded ranking changed 170 to 166 hits with the released audio
and 416 to 463 hits with the 15 proposed substitutions. On the substituted
audio, correct named accepts rose from 222 to 246, wrong named accepts fell
from 118 to 94, and unfamiliar alerts remained 205/305. These hypotheses
still need independent confirmation of the species and call times.

The local suite passed 274 tests with 20 existing scikit-learn warnings.
The reference bank rebuilt byte for byte. Two offline CPU CLI runs on
audio, image and paired inputs produced identical output with zero errors.
The API smoke check covered the dashboard routes, guarded discovery,
analysis and audio sensitivity. See the
[training and reproduction instructions](docs/training.md#prepare-guarded-birdnet).

## Remaining validation

| Question | Evidence still needed |
| --- | --- |
| How well does audio recognition transfer? | Independently timed calls and animal-absent controls at new sites. Report known hits, unfamiliar recall and false alerts per hour together. |
| Do unfamiliar clusters represent related calls? | Independent labels for overlapping and isolated calls. Compare purity, pair F1 and the fraction left unclustered. |
| Does fusion work on live captures? | Simultaneous camera and microphone records, including empty frames, conflicting evidence and missing sensors. |
| Are explanations faithful? | Compare highlighted intervals and image regions with expert annotations. Audit adapted examples for altered classifications and unsupported claims. |
| Does the bonus generalize? | BLIND labels are unavailable. Report held-out CAL performance separately from field-plan feasibility. |
| Can another machine reproduce the run? | Repeat the full workload on a clean installation with local weights and record CPU, GPU and memory use. |

Retain the original 125/756 known-audio top-1 result for comparison. Changing the recording paired with a label changes the benchmark. Verify proposed replacements independently before using them to evaluate model improvements.

## Runtime and memory

| Local workload | Elapsed time | Linux peak process RSS |
| --- | ---: | ---: |
| Offline batch, three observations, run 1 | 13.123 s | 2,577,084 KiB |
| Same inputs, fresh process, run 2 | 7.268 s | 2,551,640 KiB |
| Ghost Population, full pipeline, one timed run | 3.435 s | 459,856 KiB |

The [batch check](#offline-batch-verification) excludes interpreter and Torch startup. The bonus timer started before importing the pipeline and covered CSV ingestion, site-grouped fitting, 4,800 estimates, field optimization and temporary report writes. Peak RSS comes from `resource.getrusage` and excludes GPU memory. The workloads use different inputs and timing boundaries. Three observations establish repeatability only.

### Validation media benchmark

On an RTX 4060, `src.benchmark_batch` timed two fresh processes using the same seeded validation records. A separate cold pair included Torch import and model loading after manifest selection. Warm runs process JSONL serially, including decoding, inference, serialization and output hashing. They exclude output file writes. Each 20-row block contains 14 audio windows, five images and one simulated pair. Pairings serve timing only. The 100-row set is a prefix of the 1,000.

| Audio reading method | Cold pair | Warm 100 | Warm 1,000 | Rows/s at 1,000 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode from start, then slice | 6.05 s | 7.15 s | 54.82 s | 18.24 | 2,645,984 KiB |
| Seek to native-rate FLAC/WAV window | 6.00 s | 5.00 s | 33.55 s | 29.81 | 2,622,192 KiB |

Both workloads had zero errors and matching SHA-256 prediction hashes across methods. CPU time on 1,000 rows fell from 83.78 to 62.68 seconds. Peak PyTorch CUDA allocation and reservation were 591.4 and 656 MiB respectively in both runs. Process RSS still exceeds the internal 2 GiB target. PyTorch statistics exclude other GPU allocations.

| Warm latency on 1,000 rows | Previous median / p95 | Direct seek median / p95 |
| --- | ---: | ---: |
| Audio (700) | 35.4 / 119.3 ms | 16.1 / 71.6 ms |
| Image (250) | 36.3 / 141.3 ms | 35.6 / 142.6 ms |
| Paired (50) | 116.6 / 191.7 ms | 57.8 / 151.9 ms |

See `models/batch_prefix.json` and `models/batch_seek.json` for individual model timings. This comparison used one process per method in fixed order. Media caches and machine load can affect timing. Resampled recordings retain the original prefix to preserve filter context. Gains depend on clip offset, file format and sample rate.

**Lazy loading and device parity.** A fresh warm 1,000-row CUDA run after lazy loading reproduced the direct-seek prediction hash with zero errors in 33.86 s (29.53 rows/s, 2,409,792 KiB peak RSS). In separate 100-row CLI runs, CPU took 15.21 s and 1,747,372 KiB, CUDA took 10.69 s and 2,396,772 KiB. Both had zero errors and identical classifications and first choices. Confidence differed by up to 0.001563. These timings include model initialization in the CLI runs. Only the tested CPU workload came in below 2 GiB.

**Audio review overhead.** In [separate processes](docs/training.md#audio-review-and-transfer-checks) on the RTX 4060, default took 33.376 s with 2,410,428 KiB peak RSS and margin review took 33.381 s with 2,409,484 KiB. Both processed 29.96 rows/s with zero errors and 590.1 MiB peak allocated by PyTorch. The warm workload had 700 audio, 250 image and 50 paired inputs. The default prediction hash matched the previous direct-seek run. The review policy changes decisions and has a distinct hash. The small timing difference is within normal run variation.

**Noise review overhead.** A repeat of the default benchmark processed 1,000 rows in 33.320 s at 2,408,252 KiB peak RSS. The [noise experiment](#recovering-unfamiliar-calls-from-noise) processed the same rows in 33.425 s (29.92 rows/s) at 2,409,052 KiB peak RSS. Both had zero errors. Each variant reproduced its own 100-row and 1,000-row output hashes. Two separate CLI runs with the experimental flag gave byte-identical results on the cat and human laughter validation examples.

## Perch and BirdNET comparison

**Keep default BirdNET active.** Perch ranked more calls correctly on the original test. BirdNET performed better across held-out sites and ran faster on the RTX 4060. Default had the highest validation macro F1 in the initial encoder comparison. The [later refit](#screened-full-baseline-and-rejection-policy) exceeded it on validation but regressed on reserved sessions.

### Recording integrity

We screened 242 local Western Ghats files by comparing six distributed blocks of decoded audio, then checked candidates over their full duration. Six pairs with different site IDs and matching timestamps had correlations of 0.999956 or higher. Their largest sample differences were two 16-bit quantization steps. Exact hashes missed these pairs. The screen covers time-aligned recordings of the same length and sample rate. It can miss cropped or shifted copies.

The original test file `WGH_0320` and supplemental training file `WGH_0420` share near-identical audio with different species labels. We removed all 287 matching training windows across six files from the new fits. We preserved every evaluation row, the original labels and existing checkpoints. The default, CNN and rejection policy retain their historical training data. The older [transfer comparison](#external-audio-transfer) predates this check.

### Matched recognition results

| Ranking method | Site CV top-1 | Validation macro F1 | Original /756 | Additional /565 | Timed /286 | Focal /44 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | — | 0.218 | 125 | 187 | 247 | 31 |
| Log-mel CNN | — | 0.098 | 84 | 1 | 113 | 5 |
| Mapped BirdNET | 21.8% | 0.192 | 124 | 192 | 274 | 38 |
| Mapped Perch | 19.4% | 0.189 | 112 | 194 | 258 | 28 |
| BirdNET embeddings, ridge only | 11.6% | 0.157 | 110 | 36 | 169 | 16 |
| Perch embeddings, ridge only | 9.0% | 0.171 | 120 | 34 | 172 | 15 |
| Expanded BirdNET after screening | 22.2% | 0.193 | 168 | 196 | 266 | 36 |
| Expanded Perch after screening | 18.0% | 0.199 | 187 | 189 | 261 | 32 |
| Joint classifier | 21.1% | 0.198 | 161 | 193 | 265 | 37 |

The last four columns count correct first choices. The focal benchmark uses whole recordings. The others use known windows. The five outer folds held out 4,777 Western Ghats windows across 32 sites. The remaining 72 India Ecoacoustics training windows stayed in the fitting pool. Frozen production models have no site CV estimate. A paired bootstrap over sites put the expanded BirdNET advantage over expanded Perch at +1.1 to +7.7 percentage points (95% interval). Against mapped BirdNET, the expanded BirdNET change was −0.4 to +1.0 points.

The ridge comparisons use identical original training windows. Expanded classifiers also use [external training audio](#external-audio-transfer), with five inner group folds to learn how to combine local and pretrained scores. The joint classifier uses both sets of scores. Validation macro F1 plus group-balanced top-1 selected expanded BirdNET among the mapped, expanded and joint options. We chose multilabel thresholds on validation, using score quantiles for mapped and ridge outputs. These cutoffs differ from the earlier transfer run. Perch saw the same four seconds of signal with half a second of silence on either side. Overlap with pretrained corpora remains possible, particularly for focal recordings.

**Effect of repeated audio.** Excluding flagged files only for sensitivity analysis gives 114/648 (17.6%) original and 88/466 (18.9%) additional for default BirdNET. Screened BirdNET gets 144/648 (22.2%) and 97/466 (20.8%). A single additional recording, `WGH_0290`, contributed 99 correct default predictions. Its counterpart had already been removed from new training by the session check. These smaller sets have a different species mix. They cannot isolate a causal effect of leakage.

**Rejection.** Correct first choices accepted as known rose from 55 to 85 on the original benchmark and from 106 to 109 on additional sessions with screened BirdNET. The fixed policy retained 66.2% unfamiliar recall and 97.0% noise recall on the original set. On validation, requiring both encoders to agree with the selected species and exceed outside-class scores by two logit units recovered six correct calls but falsely accepted four more unfamiliar windows. No tested margin improved correct acceptance while preserving unfamiliar recall, false accepts and accepted precision. Keep this override disabled.

### Screened full baseline and rejection policy

[Screened training](docs/training.md#screened-birdnet-and-independent-checks) excluded 297 same-session windows and 287 more from near-duplicate files. The remaining 5,759 training windows included 4,849 known and 910 noise windows. The experimental model refits the classifier, class prototypes and rejection policy with all 23 species mapped. Production files remain unchanged.

Validation selected the blend and multilabel cutoff for each candidate. The original ridge head had slightly higher validation macro F1 (0.225 vs 0.222). We chose the expanded ridge head by five-fold site top-1 (1,145 vs 1,045 correct among 4,777 windows at 32 sites). Its score combines 65% mapped BirdNET prior and 35% local ridge score, with a 0.31 cutoff. The logistic control scored 0.195 validation F1. The site comparison informed selection. Its 95% bootstrap interval against the earlier screened head was −1.0 to +5.1 percentage points.

| Metric | Default BirdNET | Earlier screened head | Full screened model |
| --- | ---: | ---: | ---: |
| Original test macro F1 | 0.168 | 0.198 | 0.218 |
| Original test top-1 /756 | 125 | 168 | 183 |
| Correct and accepted / unfamiliar accepted as known | 55 / 77 | 85 / 77 | 86 / 82 |
| Original unfamiliar recall | 66.2% | 66.2% | 64.9% |
| Additional top-1 /565 | 187 | 196 | 189 |
| Additional correct and accepted / unfamiliar accepted as known | 106 / 229 | 109 / 229 | 152 / 202 |
| Timed external correct and accepted / unfamiliar accepted as known | 112 / 188 | 114 / 188 | 192 / 103 |
| Focal top-1 /44 recordings | 31 | 36 | 37 |

The full screened model reached 0.773 original unknown AUROC. After excluding flagged recordings, top-1 was 159/648 original and 90/466 additional. The default retains historical training overlap. See `models/birdnet_screened/comparison.json` for the paired comparisons.

**Fusion correction.** The previous 44/60 mismatch result sampled a different set of observations for the experimental model. Replaying identical IDs gave 33/59 abstentions (55.9%) versus 26/59 (44.1%) for default. Both ranked 56/68 clean pairs correctly. Screened accepted 36 and default 37, with no accepted errors. The simulated mismatches were drawn from pairs accepted by both default modalities. These rates depend on that selection.

### Reference call ranking

**22 December 2026.** The optional [reference ranker](docs/training.md#reference-call-ranking) compares each clip with 118 focal training recordings. It combines that evidence with mapped BirdNET scores and the screened ridge classifier. Only windows already classified as known can change. The production model, its rejection rules and its historical training overlap remain unchanged.

**Actual CLI output.** We ran the same 1,598 original audio test IDs through the default and experimental modes without metadata hints. Each catalog item supplied a single four-second clip. Across the 756 known windows, the first displayed candidate was correct **125 → 153 times (16.5% → 20.2%)**. The first three displayed candidates included a correct species 210 → 247 times. Missing candidates count as misses. The paired 95% interval for the top-1 change was −0.13 to +9.46 percentage points across 13 source or site/date groups.

Of 412 accepted predictions, 55 → 83 had a correct known label first (13.3% → 20.1%). Seven accepted rows had empty candidate lists in both runs. All decisions stayed fixed, including 357/539 unfamiliar flags, 77/539 unfamiliar calls accepted as known and 294/303 noise rejections. This experiment leaves substantial false acceptance unresolved.

**Repeatability.** Two [batch runs](src/check_audio_rank.py) gave byte-identical experimental outputs with zero errors. They took 32.326 and 28.599 seconds, with peak process RSS of 1,684,780 KiB or less. Default took 29.009 seconds. The GPU was shared with other checks, so these timings are indicative.

**Matched window replay.** The table counts correct first choices among all 23 scores before display filtering. The context column uses up to 60 seconds on each side of the target from the same file. Live inference only uses audio provided in the request. Both experimental columns preserve the original window decisions.

| Known windows | Default | Four-second clip | With context | Macro F1, default / clip / context |
| --- | ---: | ---: | ---: | ---: |
| Validation /386 | 142 | 139 | 141 | 0.218 / 0.207 / 0.215 |
| Original /756 | 125 | 153 | 151 | 0.168 / 0.179 / 0.182 |
| Additional /565 | 187 | 187 | 188 | 0.175 / 0.192 / 0.193 |
| Reserved Western Ghats /379 | 141 | 148 | 154 | 0.187 / 0.202 / 0.212 |
| Timed India /286 | 247 | 250 | 252 | 0.442 / 0.451 / 0.423 |

On 70 independent focal recordings evaluated end to end, top-1 rose from 55 to 57. Both accepted 28, with 25 → 26 correct and 3 → 2 wrong. The recording bootstrap interval for the top-1 change was 0 to +7.1 percentage points. The earlier full screened model reached 61/70.

**Selection and limitations.** We explored retrieval, score combinations and context on validation and training sites. Before gating, five-fold training-site accuracy rose from 1,145/4,777 for screened BirdNET to 1,253/4,777 with reference context. Sixteen sites improved, seven regressed and one accounted for 61 extra hits. Applying this change to every window cut reserved accuracy from 141 to 93 hits. We added the accepted-only restriction after seeing that regression. These reused cohorts provide development evidence. Validation slipped, and the original interval includes zero. Keep the new mode opt-in pending a fresh evaluation. The 171-file Madhya Pradesh set remains untouched.

### Reserved Western Ghats sessions

We froze both models before scoring [39 additional recordings](data/README.md#reserved-session-check). No near-duplicate audio was detected against the previous 242 files or within the new selection. All site/date combinations were new, but just one site was absent from the previous inventory. That site contributed two windows. This check offers little evidence about new locations. Of 843 labelled windows, 379 covered 11 known species across 22 sessions. The other 464 included 23 mixed windows. There were no noise-only controls.

| Measure | Default BirdNET | Full screened model |
| --- | ---: | ---: |
| Known top-1 | 141/379 (37.2%) | 64/379 (16.9%) |
| Mean top-1 giving each known session equal weight | 21.3% | 15.0% |
| Known macro F1 | 0.187 | 0.121 |
| Correct first choice among all reported known | 7/355 (2.0%) | 16/342 (4.7%) |
| Unfamiliar recall | 151/464 (32.5%) | 150/464 (32.3%) |
| Unfamiliar windows accepted as known | 251 | 270 |

The paired session bootstrap gave a 95% interval of −49.5 to −1.0 percentage points for the screened top-1 change and −10.8 to +10.6 points for unfamiliar recall. One Yellow-browed Bulbul recording (`WGH_1115`) accounts for 70 of the 77 lost hits. Default ranked 70/75 correctly and accepted none of those hits. Screened ranked 0/75 correctly. Excluding this recording for sensitivity gives 71/304 vs 64/304.

Only four known windows came from files meeting the [timing heuristic](#annotation-timing-audit). Both methods ranked all four correctly. The bulbul file scored at the 88.7th percentile, below the 95th percentile cutoff. This check cannot establish whether labels are correct. Keep default active and verify annotations independently before changing rejection thresholds. The local `models/birdnet_screened/session_check.json` includes model hashes and per-recording counts.

### Audio review decisions

**Keep default BirdNET active.** The optional `margin_review` policy sends a known call to review if the two highest species scores differ by less than 0.10. An ambiguous window becomes known only when the gap is at least 0.10, the first score is at least 0.50 and the mapped pretrained model ranks that species first above every outside biological class. The pretrained scores also contribute to the production ranking, so these signals are correlated.

We compared 315 settings on 1,063 validation rows. Of those, 141 preserved or improved correct accepts without increasing wrong accepts, unfamiliar accepts, mixed accepts or noise accepts. Selection maximized twice the correct accepted count divided by the sum of accepted and reference-known counts. We froze the thresholds before running the comparisons. The existing rejection model was also fitted on validation. The older benchmarks have informed development.

| Window cohort | Known / unfamiliar | Correct accepts, default → review | Unfamiliar accepted as known | Total accepted as known |
| --- | ---: | ---: | ---: | ---: |
| Validation | 386 / 374 | 77 → 87 | 78 → 66 | 322 → 282 |
| Original test | 756 / 539 | 55 → 49 | 77 → 56 | 412 → 276 |
| 48 additional sessions | 565 / 455 | 106 → 136 | 229 → 145 | 516 → 416 |
| Timed India holdout | 286 / 655 | 112 → 128 | 188 → 77 | 305 → 206 |
| 39 reserved sessions | 379 / 464 | 7 → 7 | 251 → 171 | 355 → 219 |

Validation and original test each include 303 noise windows. Species rankings and the original unknown and noise flags stayed fixed at window level. Review sends doubtful cases to ambiguous. Unknown recall therefore stayed unchanged. The original false acceptance change had a paired 95% group bootstrap interval of −13.4 to +1.4 percentage points. Intervals on additional, timed and reserved sets were −26.6 to −10.5, −25.0 to −4.2 and −29.1 to −1.9 points. These measure sampling variation under the existing annotations. Mixed windows accepted as known increased from 3 to 6 of 23 on reserved sessions and 41 to 43 of 157 on timed India. Simulated matched pairs retained 56/68 clean top-1, 37 correct accepts and 26/59 mismatch abstentions.

**Why the original gate struggles.** Three reserved recordings accounted for 174/251 false accepts. Removing those still left 77/272. Among 441 purely unfamiliar windows, 248 were accepted as known. The original novelty score had AUC 0.243 when separating those 441 windows from the 141 correctly ranked known windows. On 70 correctly ranked Yellow-browed Bulbul windows, the species was never the strongest out-of-vocabulary signal. Its missing synonym alone cannot explain the 38 ambiguous and 32 unknown decisions. See [reproduction steps](docs/training.md#audio-review-and-transfer-checks).

### Reference-based audio review

**Keep this mode optional.** The [review rule](docs/training.md#reference-based-audio-review) checks whether the leading species resembles any of 118 training recordings. Weak matches can move from known to ambiguous. Clear agreement between the local classifier and pretrained BirdNET can resolve an ambiguous call. Both use the same encoder, so agreement provides correlated evidence.

We explored agreement rules on validation and froze a final grid of 300 settings. Of these, 83 met the constraints on both saved decisions and five grouped novelty refits across 307 validation groups. We required at least 80% retention of previously correct accepts, no net loss of correct accepts and no increase in wrong, unfamiliar, mixed or noise accepts. Selection maximized mean identification F1 as defined [above](#audio-review-decisions). Both validation rows below informed selection. The other cohorts have been examined in previous experiments.

| Four-second windows | Correct accepts | Wrong accepts | Unfamiliar accepted | 95% interval for change in unfamiliar acceptance |
| --- | ---: | ---: | ---: | ---: |
| Validation | 77 → 83 | 245 → 182 | 78 → 64 of 374 | Selection |
| Validation with grouped novelty refits | 47 → 64 | 292 → 163 | 144 → 59 of 374 | Selection |
| Original test, cached | 55 → 46 | 357 → 190 | 77 → 51 of 539 | −13.3 to +0.7 pp |
| 48 additional sessions | 106 → 133 | 410 → 182 | 229 → 88 of 455 | −46.0 to −16.4 pp |
| Timed India | 112 → 128 | 193 → 53 | 188 → 53 of 655 | −30.5 to −5.1 pp |
| 39 reserved sessions | 7 → 7 | 348 → 115 | 251 → 99 of 464 | −56.6 to −5.8 pp |
| Verified unfamiliar calls | 0 → 0 | 51 → 4 | 51 → 4 of 657 | −17.3 to −1.8 pp |

Each comparison runs from default BirdNET to reference review. Wrong accepts include every known decision without a correct first identification, including mixed unfamiliar rows. Intervals use 2,000 paired group bootstrap draws in percentage points. Window-level unknown and noise flags stayed fixed. On the verified unfamiliar calls, explicit detections stayed at 333/657 and ambiguous cases rose from 21 to 68. Mixed false accepts increased from 3 to 7 of 23 on reserved sessions and from 41 to 43 of 157 on timed India.

**Actual JSONL results.** On 1,598 original test clips, the default CLI accepted 55 correct and 357 wrong, including seven empty predictions. Review accepted 46 correct and 189 wrong, with no empty predictions. Precision rose from 13.3% to 19.6% while coverage fell from 25.8% to 14.7%. First-choice accuracy stayed at 125/756 on known windows. A borderline clip at 94 seconds in `WGH_0464` had a cached gap of 0.05025 and a live gap of 0.04977, explaining the extra cached acceptance. A silent warm-up in review mode prevents TorchScript specialization from changing that decision when the clip comes first. We verified both input orders.

The two review runs produced byte-identical JSONL in 29.479 and 31.141 seconds with zero errors and a peak process RSS of 1,684,944 KiB. The default took 31.439 seconds and matched the prior output hash. These overlapping local workloads establish repeatability. Use an isolated workload to benchmark speed.

**Other effects.** Simulated clean pairs retained 56/68 first choices and 37 correct accepts. Mismatch abstentions fell from 26 to 25 of 59. On 70 full focal recordings, first choices rose from 55 to 56 while correct accepts fell from 25 to 23 and wrong accepts from three to one. Only accepted windows name a recording classified as known, so recording rankings can change. The 171-file Madhya Pradesh holdout remains unused.

### Independent recordings and unfamiliar calls

After freezing the review policy, we evaluated [70 focal recordings](data/README.md#independent-audio-checks) from 70 new contributor names across 19 species. Of these, 44 were from India. Each recording counted once. The live model saw the full recording, including two longer than the batch CLI's 60-second limit.

| Audio variant | First choice | Top three | Correct accepts | Wrong accepts | Reported unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | 55/70 (78.6%) | 63 | 25 | 3 | 31 |
| Margin review | 55/70 (78.6%) | 63 | 22 | 3 | 33 |
| Full screened | 61/70 (87.1%) | 64 | 33 | 2 | 23 |

The screened change in top-1 had a paired recording bootstrap interval of +2.9 to +15.7 percentage points (95%). Giving each represented species equal weight gave 77.2% default and 87.3% screened. Margin review preserved the top three for every recording but changed how window votes combined. A window-level guarantee about unknown flags does not extend to the recording decision. Focal labels identify a target bird in the recording and do not rule out other species. These easier recordings differ substantially from field soundscapes. Overlap with upstream pretraining remains possible.

We then checked 473 validated events from 21 species outside the local vocabulary. The [unfamiliar recordings](data/README.md#independent-audio-checks) cover 18 files in 16 previously unused state/date groups. Four-second windows at a two-second stride yielded 657 overlapping examples.

| Variant | Called known | Flagged unknown | Ambiguous | Noise | Groups with false accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | 51 (7.8%) | 333 (50.7%) | 21 | 252 | 8/16 |
| Margin review | 10 (1.5%) | 333 (50.7%) | 62 | 252 | 5/16 |
| Full screened | 21 (3.2%) | 325 (49.5%) | 19 | 292 | 5/16 |

Margin review moved 41 false accepts to ambiguous. The paired 95% group bootstrap interval for the change in false acceptance was −15.2 to −1.4 percentage points. Weighting groups equally gave 10.2% default and 2.2% review. Unlabelled overlapping species remain possible. This cohort only tests responses to unfamiliar calls. The [noise audit](#recovering-unfamiliar-calls-from-noise) examines these 252 rejections separately. The verified run reproduced every earlier result in `models/audio_review/comparison.json`.

### Recovering unfamiliar calls from noise

**Keep `noise_review` opt-in.** The original noise classifier trained on ESC-50 negatives and Indian biological recordings. All 71 unfamiliar validation windows it rejected were ESC-50 animals. The pretrained outside-vocabulary score also includes humans. On 213 of the 299 correctly rejected validation noise windows the human score exceeded every outside animal score.

The [new rule](src/audio_review.py) splits human and animal scores during the same BirdNET pass. A rejected window can become unknown when novelty clears the existing ambiguity band, the best outside animal scores at least 0.25, and its logit exceeds every local species, human and equipment score by at least 2.5. Silence still overrides the rule. It preserves the original scores and cannot promote a window to known.

Of 100 settings tried on validation, 38 added no alerts on known or noise references. We selected the setting recovering the most unfamiliar windows under this constraint, breaking ties toward stricter thresholds. Raising the noise threshold alone recovered zero at the same validation constraint. The [offline evaluation](docs/training.md#noise-rejection-checks) holds the rule fixed.

| Reference | Default | Noise review | Change |
| --- | ---: | ---: | ---: |
| Validation unfamiliar flagged | 166/374 | 215/374 | +49 |
| Original test unfamiliar flagged | 357/539 (66.2%) | 400/539 (74.2%) | +43 |
| Original test noise rejected | 294/303 | 292/303 | −2 |
| Original test noise F1 | 0.8842 | 0.9419 | +0.0577 |
| Verified unfamiliar calls flagged | 333/657 (50.7%) | 569/657 (86.6%) | +236 |
| Nonoverlapping verified subset | 163/328 | 281/328 | +118 |

**Where the gains came from.** All 43 original test recoveries were ESC-50 animals. The 445 unfamiliar Western Ghats windows had no noise rejections to recover. All 756 known decisions stayed fixed. On [70 focal files](#independent-recordings-and-unfamiliar-calls), both variants ranked 55 correctly and accepted 25 correct and three wrong identifications. Aggregating the recovered windows changed the first candidate on one file that stayed unknown.

Paired 95% group bootstrap intervals for recall gains were +3.6 to +27.1 percentage points on the original test and +4.1 to +58.7 on verified calls. Six of 16 verified state/date groups had noise rejections. All six improved. One group supplied 194/236 recoveries. Weighting groups equally gave a 12.8-point gain. The leading outside species matched an annotated name on only 68/236 recovered windows. This supports review for unfamiliar activity. It does not establish species identity. The 51 false known decisions remained unchanged.

**Cost of extra reviews.** On [DEMAND backgrounds](data/README.md#noise-and-bird-presence-controls), unknown flags rose from 36 to 48 in 900 indoor and transport windows and from 66 to 196 in 375 outdoor windows. The field and park accounted for 90 of the 130 additional outdoor flags. These recordings lack animal-absence labels. On 200 Warblr files we counted any whole-file decision other than noise as a detection. Detection rose from 130 to 147 of 150 bird-present files and from 22 to 26 of 50 bird-absent files. Other animals may be audible. Obtain independent animal-absence labels before promoting this policy.

### Call-centered training and shorter views

**Keep the existing four-second windows.** We compared 13 configurations of the screened classifier across five folds covering 32 Western Ghats training sites. Each site appeared in exactly one held fold. A replacement had to improve total correct first choices without reducing mean site accuracy or validation macro F1. None qualified. We locked the choice before scoring the other datasets. Repeated use of these datasets makes them development checks.

The [training procedure](docs/training.md#call-centered-audio-comparison) kept BirdNET frozen. Centering a two-second crop on the longest labelled interval retained 5,250 of 5,494 window–species labels. Shuffling those offsets within each file retained 3,878. With standard inference, centering still produced 14 fewer correct predictions than shuffling (paired 95% site bootstrap interval −0.65 to +0.08 percentage points). Restricting the training labels to calls inside the centered crop recovered only two predictions. Inference never used annotations.

| Training and inference | Site CV hits /4,777 | Validation macro F1 | Original /756 | Additional /565 | Reserved /379 | Timed India /286 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | — | 0.2178 | 125 | 187 | 141 | 247 |
| Screened reference | 1,145 | 0.2218 | 183 | 189 | 64 | 266 |
| Short inference only | 1,206 | 0.2054 | 176 | 184 | 61 | 257 |
| Average standard and short scores | 1,192 | 0.2169 | 182 | 189 | 65 | 261 |
| Centered training | 1,024 | 0.2190 | 179 | 191 | 57 | 269 |
| Centered training and short inference | 1,090 | 0.2069 | 177 | 185 | 72 | 254 |
| Centered training with in-crop labels | 1,026 | 0.2220 | 184 | 191 | 57 | 269 |
| Shuffled training offsets | 1,038 | 0.2183 | 186 | 192 | 55 | 268 |
| Remove four directions of site variation | 1,165 | 0.2146 | 180 | 190 | 64 | 266 |

Counts measure first-choice matches on known windows before rejection. Short inference improved one fold by 112 hits and lost 51 across the other four. The paired site interval for the change was −1.97 to +7.40 percentage points. Removing variation estimated from training-site means improved all five folds but lowered validation macro F1.

**Secondary species.** We fitted separate cutoffs on held-site training predictions for 21 species with at least three positive sites. The other two retained 0.31. Keeping the first choice fixed, validation labels rose from 597 to 2,230, correct secondary labels from 40 to 41, and macro F1 fell from 0.2218 to 0.1681. Retain the shared cutoff for the screened model.

**Timing warrants review.** Among four-minute recordings, the screened reference ranked 401/650 windows correctly in files meeting the [spectral alignment heuristic](#annotation-timing-audit), compared with 319/3,547 elsewhere. Site and species composition can explain part of the difference. Verify audible calls and timestamps independently before editing labels.

### Noisy focal recordings

We mixed [70 recordings of 19 known species](#independent-recordings-and-unfamiliar-calls) with excerpts from 12 indoor and transport [DEMAND scenes](data/README.md#noise-and-bird-presence-controls). Each recording kept the same excerpt across levels and contributed one decision per level. The decibel ratio compares the whole recording with the added background. Individual calls can be much quieter.

| Recording relative to background | Default top-1 /70 | Full screened top-1 /70 | Default accepted correct / wrong | Full screened accepted correct / wrong |
| --- | ---: | ---: | ---: | ---: |
| No added noise | 55 | 61 | 25 / 3 | 33 / 2 |
| +5 dB | 52 | 61 | 16 / 5 | 24 / 2 |
| 0 dB | 52 | 60 | 16 / 4 | 24 / 2 |
| −5 dB | 53 | 57 | 15 / 5 | 21 / 3 |

At equal levels the screened model gained 11.4 percentage points in top-1 accuracy (paired 95% interval +7.0 to +15.7 points, resampling shared background scenes). At −5 dB the interval included zero. Replaying all 280 cases through default inference reproduced the top-1 and acceptance totals at every level. The decoder reported MP3 synchronization warnings during replay. All 70 files decoded and passed the existing audio fingerprint checks.

The [stress test](src/stress_call_views.py) contains only known targets and reuses public recordings that may overlap pretraining. It cannot measure unfamiliar recall or noise-only false alarms. Keep `screened_full` opt-in given the reversal on [reserved field sessions](#reserved-western-ghats-sessions).

### Field soundscapes and weak labels

**22 December 2026. Keep default BirdNET active and leave the training data unchanged.** The [field audit](src/field_audio.py) froze all three policies before scoring 60 timed [WABAD Dong Nai soundscapes](data/README.md#field-soundscape-and-weak-label-check) from Vietnam and 16 weakly labelled Karnataka recordings. The Madhya Pradesh holdout (171 recordings, no earlier contributors) was downloaded and checked but not scored. No threshold or model was selected on these files.

**Integrity.** Decoded audio was compared against 2,658 earlier local waveforms. All 60 WABAD files and every Karnataka and Madhya Pradesh file were new. Three Kerala files matched earlier audio exactly despite carrying a different state and date: two earlier Tamil Nadu Type B files and one GBIF focal recording. We excluded them before any prediction. Two Kerala files contained AAC audio that needed FFmpeg. In WABAD, 59 of 60 files met the [timing heuristic](#annotation-timing-audit). The lowest scored at the 88th percentile and one box fell outside the recording.

**Mixed and unfamiliar windows.** WABAD contains 4,541 events from 61 species. Only four belong to the local vocabulary: *Dicrurus paradiseus*, *Pellorneum ruficeps*, *Irena puella* and *Loriculus vernalis*. Each 60-second file gave 15 four-second windows, with each short event assigned by its midpoint. A window was **mixed** when it held both local and other short events and **unfamiliar** when it held only other species with no overlapping local box. The remaining 75 windows had no scorable label. No window contained only local species or no annotation, so this set cannot measure clean known accuracy or empty-window alerts.

| Policy | Mixed: flagged, local retained /310 | Mixed: correct / wrong known | Unfamiliar flagged /515 | Unfamiliar: local species accepted | Known without a species |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 112 | 50 / 28 | 272 | 67 | 53 + 109 |
| Margin review | 112 | 51 / 22 | 272 | 56 | 4 + 1 |
| Full screened | 115 | 55 / 21 | 386 | 70 | 0 |

"Retained" requires a correct local species among the first four candidates. Default BirdNET hides candidates below 0.15, so it labelled 53 mixed and 109 unfamiliar windows as known without naming a local species. We count these separately from wrong species. Paired 95% intervals resampled the 60 recordings. Screened full flagged 17.6 to 26.8 percentage points more unfamiliar windows. Its change in local species accepted on unfamiliar windows ranged from −3.1 to +4.2 points. Margin review reduced those accepts by 1.0 to 3.4 points and wrong mixed accepts by 0.5 to 3.8 points. Neither changed the mixed retention count materially.

**What this does not test.** Only *Dicaeum agile* and *Pericrocotus speciosus* lack an exact BirdNET 3.0 name, and both may be naming differences. All other unfamiliar species have global BirdNET channels. This set tests field mixtures and rejection of non-local birds. It does not test species absent from BirdNET's vocabulary. See the [frog pilot](#frog-call-search) for that question. The recordings come from one site across 25 days.

**Weak Karnataka labels.** Sixteen single-label Karnataka recordings from 13 sessions and nine species served as a diagnostic. Fifteen share contributor names with earlier cohorts. With file-level labels, default accepted three correct and one wrong species, margin review three and one, and screened full ten and none. All three ranked at least 15 first. Sixteen files cannot support a policy change. Labels describe the whole file and cannot exclude background species.

**Kerala training addition rejected.** We refitted the screened ridge head with 75 single-label Kerala recordings added to the weak focal source at fixed total weight. Production and screened checkpoints stayed frozen. The refit without Kerala reproduced the screened head's validation probabilities. On the 1,063-row validation split, known top-1 fell from 33.4% to 32.4%, macro F1 from 0.222 to 0.214 and unknown recall from 47.1% to 46.8%. Noise F1 stayed at 0.887. All 89 retained Kerala recordings share contributor names with earlier cohorts. Do not add them to training.

Two full runs of `src.field_audio` produced identical cases, checks and validation metrics in 92 to 93 seconds each. See `data/expansion/experiments/field_audio/report.json` and the [reproduction steps](docs/training.md#field-soundscape-check).

### Monotonic open-set audio review

**Default BirdNET stays active.** The [offline evaluator](src/evaluate_monotonic.py) refits only the novelty classifier and review thresholds inside each validation fold. Its five folds keep 1,063 windows in 307 source groups, using Western Ghats site-days and the original recording groups elsewhere. Species scores and the noise gate stay frozen. These results measure the novelty stage alone.

For the same 141 correctly ranked known windows and 279 unfamiliar field windows, the logistic novelty score had AUC 0.701 in sample and **0.403 out of fold**. The fixed outside-animal minus local BirdNET logit margin scored **0.704**, and one minus the strongest local score reached 0.689. On reserved Western Ghats sessions the same comparison gave 0.257, 0.414 and 0.455. The [experimental rules](src/monotonic_review.py) use validation thresholds with a 20% false-unknown cap. They leave rankings and the noise gate unchanged. The Madhya Pradesh holdout remains unscored.

- **`monotonic_unknown`** (`tau_local = 0.02`, `tau_gap = 1.0`, `min_species = 0.15`, `min_margin = 0.10`): flags non-noise windows with `mapped_local < 0.02` or `logit_gap >= 1.0` as `unknown`, routes the boundary band or low-margin/sub-0.15 windows to `ambiguous`, and guarantees zero empty-candidate `known` outputs.
- **`monotonic_cautious`** (`tau_local = 0.15`, `tau_gap = 2.0`): flags `logit_gap >= 2.0` as `unknown` and routes low-local windows without a strong outside-animal match to `ambiguous`.

| Frozen cohort | Default BirdNET | Margin review | Monotonic unknown | Monotonic cautious |
| --- | ---: | ---: | ---: | ---: |
| Validation 5-fold OOF (hits / precision / unfamiliar recall) | 47 / 0.139 / 35.0% | — | 103 / 0.285 / 38.5% | 101 / 0.283 / 37.2% |
| Original test (correct known / unfam acc / u_rec) | 55 / 77 / 66.2% | 49 / 56 / 66.2% | 65 / 109 / 56.2% | 67 / 130 / 48.8% |
| Reserved WG /379k,464u (correct / unfam acc / u_rec) | 7 / 251 / 32.5% | 7 / 171 / 32.5% | 42 / 172 / 49.1% | 52 / 178 / 41.4% |
| Verified unfamiliar /657 (unknown / false known) | 332 / 51 | 332 / 10 | 397 / 5 | 381 / 10 |
| WABAD unfamiliar /515 (unknown / named / empty known) | 272 / 67 / 108 | 272 / 56 / 1 | 490 / 6 / 0 | 429 / 14 / 0 |
| WABAD mixed /310 (flagged+ret / named wrong / empty) | 112 / 28 / 53 | 112 / 22 / 4 | 177 / 2 / 0 | 136 / 5 / 0 |
| 70 independent focal birds (correct / wrong / unknown) | 25 / 3 / 31 | 22 / 3 / 33 | 33 / 4 / 18 | 40 / 5 / 13 |
| Frog pilot (focal unknown /28 · timed unknown /183) | 7 · 8 (167 known) | 12 · 8 (62 known) | 28 · 164 (5 known) | 28 · 148 (1 known) |
| ESC-50 noise /38 (noise / unknown) | 36 / 2 | 36 / 2 | 36 / 2 | 36 / 1 |
| DEMAND outdoor 0.42 h (unknown / alerts per hr / persist.) | 66 / 158.4 / 17 | 66 / 158.4 / 17 | 72 / 172.8 / 27 | 70 / 168.0 / 27 |
| DEMAND indoor 1.00 h (unknown / alerts per hr / persist.) | 36 / 36.0 / 9 | 36 / 36.0 / 9 | 39 / 39.0 / 9 | 38 / 38.0 / 9 |
| Warblr absence /50 (noise / unknown / known) | 28 / 17 / 3 | 28 / 18 / 1 | 28 / 21 / 0 | 28 / 20 / 0 |
| Warblr presence /150 (unknown / known / noise) | 120 / 6 / 20 | 124 / 1 / 20 | 130 / 0 / 20 | 130 / 0 / 20 |

The paired 95% bootstrap interval for the change in unfamiliar recall with `monotonic_unknown` was +3.1 to +22.6 percentage points on verified calls and +34.8 to +49.5 on WABAD. The change on reserved Western Ghats sessions was less certain at −19.1 to +43.6 points. Original-test noise F1 stayed at 0.884.

The batched replay counted 108 empty known decisions and 68 ambiguous decisions on unfamiliar WABAD windows. The [per-recording audit](#field-soundscapes-and-weak-labels) counted 109 and 67. Both counted 272 unfamiliar detections and 67 named false accepts. Use the per-recording audit for production behavior. See `data/expansion/experiments/monotonic_review/report.json` and the [reproduction steps](docs/training.md#monotonic-open-set-review).

### Clean pretrained audio and sealed Madhya Pradesh holdout

**22 December 2026. Keep default BirdNET in production while recording the clean pretrained ablation and one-shot holdout.** Because Western Ghats four-minute training files contain widespread annotation-timing discrepancies (`33/36` paired releases differed in waveform; `33/250` passed spectral timing), we evaluated removing the locally fitted Western Ghats species head completely — ranking species directly from mapped pretrained BirdNET 3.0 probabilities (`mapped_bn_mono`) — and compared single-encoder BirdNET monotonic gating against an equal-weight BirdNET + Perch 2.0 dual-encoder monotonic gate ([clean_audio.py](src/clean_audio.py), `PERCH_LOGIT_SHIFT = 7.7`).

**Validation-only checks (`1,063` rows, `307` source groups).** Testing denser 3 s hops (`0, 0.5, 1 s` → `126/386`; `0.25 s` hop → `130/386`) did not improve on the existing two-view (`0, 1 s`, `130/386`) BirdNET encoding and was rejected. Combining Perch's outside-minus-local logit gap with BirdNET's four-channel outside-animal logit gap raised zero-parameter validation field AUC on mapped BirdNET hits from `0.733` (`bn_gap`) to **`0.788`** (`dual_gap`, vs `0.403` out-of-fold default LR). Validation selected `MONOTONIC_UNKNOWN` (`tau_local = 0.02`, `tau_gap = 1.0`) for BirdNET and `DUAL_MONOTONIC_UNKNOWN` (`tau_local = 0.02`, `tau_gap = 2.0`) for dual gating under the 20% false-unknown cap. All thresholds were frozen before scoring any other cohort.

**Nine diagnostic cohorts (`data/expansion/experiments/clean_audio/diagnostics.json`).**

| Diagnostic cohort | Default BirdNET | Screened full | Default + BN mono | Mapped BN + BN mono | Mapped BN + Dual mono |
| --- | ---: | ---: | ---: | ---: | ---: |
| Timed India /286k,655u (top-1 · corr named · u_rec · unf acc) | 247 · 109 · 63.7% · 187 | 266 · 192 · 75.7% · 103 | 247 · 227 · 79.7% · 108 | **274 · 249 · 79.7% · 111** | 274 · 251 · 77.7% · 119 |
| 70 focal birds (top-1 · corr / wrong · unknown) | 55 · 25 / 3 · 31 | 62 · 33 / 2 · 23 | 55 · 33 / 4 · 18 | **62 · 39 / 1 · 17** | 62 · 42 / 2 · 16 |
| WABAD mixed /310 (top-1 · corr / wrong / empty · flag+ret) | 148 · 50 / 28 / 53 · 112 | 143 · 55 / 21 / 0 · 114 | 148 · 62 / 2 / 0 · 177 | **195 · 64 / 2 / 0 · 187** | 195 · 66 / 3 / 0 · 162 |
| WABAD unfamiliar /515 (u_rec · named / empty known) | 52.8% · 67 / 108 | 75.0% · 70 / 0 | 95.1% · 6 / 0 | **95.1% · 9 / 0** | 93.0% · 10 / 0 |
| Verified unfamiliar /657 (u_rec · false known / empty) | 50.5% · 51 / 41 | 49.3% · 21 / 0 | 60.4% · 5 / 0 | **60.4% · 7 / 0** | 58.3% · 12 / 0 |
| 33 GPS frogs /576 (u_rec · false known / empty) | 34.4% · 289 / 211 | 41.0% · 190 / 0 | 88.0% · 1 / 0 | **88.0% · 0 / 0** | 87.3% · 0 / 0 |
| 39 Reserved WG /379k,464u (top-1 · corr named · u_rec) | 141 · 6 · 32.5% | 64 · 16 · 32.1% | 141 · 42 · 49.1% | 69 · 41 · 49.1% | 69 · 40 · 48.1% |
| Original test /756k,539u (top-1 · corr named · u_rec) | 125 · 44 · 66.2% | 183 · 86 · 64.9% | 125 · 65 · 56.2% | 124 · 69 · 56.2% | 124 · 71 · 52.1% |
| ESC-50 /38 noise · DEMAND out unk/known · Warblr abs known | 36 · 66 / 6 · 3 | 36 · 43 / 4 · 1 | 36 · 72 / 0 · 0 | 36 · 72 / 0 · 0 | 36 · 71 / 0 · 0 |

Across independent field cohorts, single-encoder **`mapped_bn_mono`** led without adding Perch ONNX inference: paired 95% group bootstrap intervals vs default BirdNET were **+25.7 to +60.5 percentage points** for correct named accepts on Timed India (`95.8%` top-1), **+34.8 to +49.5 points** unfamiliar recall and **−14.4 to −8.2 points** named false accepts on WABAD unfamiliar (`97.0%` accepted precision on WABAD mixed), **+3.1 to +22.6 points** unfamiliar recall on verified Indian calls, and **+39.2 to +67.0 points** unfamiliar recall with **zero false knowns** (`−63.7` to `−35.4` points) on the 33 GPS-verified frog recordings. On 39 reserved Western Ghats sessions, `mapped_bn_mono` matched `default_bn_mono` on correct named accepts (`41` vs `42`, up from `6` for baseline) while lowering the fraction of top-1 hits marked unknown from `64.5%` to `24.6%`, confirming that nearly all `72` extra top-1 argmax hits in `baseline` lacked BirdNET acoustic support. On Warblr (`150` presence, `50` absence) and DEMAND (`1,275` windows), all monotonic policies eliminated false `known` accepts while keeping ESC-50 noise (`36/38`) and total non-noise background counts unchanged (`72` outdoor, `40` indoor). Adding Perch (`mapped_bn_dual_mono`) gave two to three extra known accepts on Timed India, focal birds and WABAD mixed, but lowered unfamiliar recall by `0.7` to `2.1` percentage points on every unfamiliar cohort.

**One-shot sealed holdout: 171 unseen Madhya Pradesh Type B recordings (`data/expansion/experiments/clean_audio/madhya_pradesh_holdout.json`).** After freezing `mapped_bn_mono` as the primary clean candidate from diagnostics alone (zero threshold changes), we scored the sealed Madhya Pradesh holdout once across all `21` unseen sites (`0` prior contributors, `0/171` prior PCM repeats): `66` multi-species recordings containing a local species and `105` recordings of congeneric unfamiliar birds. Intervals resample the `21` sites (2,000 paired draws vs baseline).

| Frozen policy | Local-species /66: first hits (95% Δ) | Local-species /66: correct / wrong / empty accepts | Local-species /66: unknown | Congeneric unfamiliar /105: unknown (95% Δ) | Congeneric unfamiliar /105: false known (named / empty; 95% Δ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | 17 (25.8%) | 1 / 16 / 0 | 41 | 73 (69.5%) | 21 (17 / 4) |
| Screened full | 24 (36.4%; 0.0 to +23.4) | 3 / 6 / 0 | 51 | 89 (84.8%; +7.0 to +27.4) | 7 (7 / 0; −20.2 to −6.2) |
| Default + BN mono | 17 (25.8%; 0.0 to 0.0) | 1 / 1 / 0 | 59 | 100 (95.2%; +15.0 to +38.7) | 2 (2 / 0; −26.3 to −9.6) |
| **Mapped BN + BN mono** | **28 (42.4%; +7.2 to +28.3)** | **1 / 0 / 0** | 59 | **100 (95.2%; +15.0 to +38.7)** | **3 (3 / 0; −25.8 to −8.2)** |
| Default + Dual mono | 17 (25.8%; 0.0 to 0.0) | 1 / 2 / 0 | 58 | 99 (94.3%; +13.8 to +38.3) | 2 (2 / 0; −26.3 to −9.6) |
| Mapped BN + Dual mono | 28 (42.4%; +7.2 to +28.3) | 1 / 1 / 0 | 58 | 99 (94.3%; +13.8 to +38.3) | 2 (2 / 0; −26.3 to −9.6) |

**Interpretation and limits.** On genuinely unseen central-India sites, removing the misaligned Western Ghats species head significantly improved local-species first-choice ranking (`17 → 28/66`, CI `+7.2` to `+28.3` pp) and eliminated wrong accepts on local files (`16 → 0`), while the BirdNET monotonic gate raised congeneric unfamiliar detection from `69.5%` to `95.2%` (`+15.0` to `+38.7` pp) and cut false knowns from `21` to `3` (`0` empty; named false known CI `−21.9` to `−4.3` pp). Because Type B files are multi-species dawn/forest soundscapes carrying file-level labels where unfamiliar central-Indian birds sing alongside a local species, the conservative whole-file aggregation rule (`known >= max(1, 2 * unknown)`) routed `59/66` local-species files to `unknown` rather than falsely certifying the entire soundscape as a single local species. Original-test unfamiliar recall (`56.2%` vs `66.2%`) and DEMAND outdoor background alerts (`172.8` vs `158.4` per hour) remain open tradeoffs, so default BirdNET stays active in production and this holdout is now spent. See [reproduction steps](docs/training.md#clean-pretrained-audio-comparison).

### Encoder efficiency

| Encoder and device | Median single window | Windows/s in batches of 12 | Peak process RSS |
| --- | ---: | ---: | ---: |
| BirdNET, RTX 4060 | 8.53 ms | 152.0 | 1,872 MiB |
| Perch, RTX 4060 | 17.86 ms | 73.2 | 1,847 MiB |
| BirdNET, i5-12400 | 94.01 ms | 13.0 | 1,659 MiB |
| Perch, i5-12400 | 51.09 ms | 18.4 | 2,186 MiB |

Each process used the same 120 validation clips with matching audio hashes. Three warm-up calls preceded each batch size. Timings include encoder input preparation and host outputs. They exclude loading, file decoding, local classification and fusion. RSS excludes device memory. ONNX Runtime reported a cuDNN plan error during CUDA timing, then returned outputs. A separate CPU check agreed on 12/12 first choices from cached GPU features. These single runs compare local implementations. [Reproduce the benchmark](docs/training.md#compare-perch-and-birdnet).

## External audio transfer

**Keep default BirdNET active.** The expanded classifier improved top-1 on both existing benchmarks. On validation its top-1 was 35.2% against 36.8% for the default and macro F1 was 0.200 against 0.218. On both external holdouts, BirdNET's own scores with all 23 names mapped ranked more calls correctly than any local classifier.

We [collected 268 recordings](data/README.md#external-audio-expansion), assigned 180 to training and 74 to holdout, and excluded 14 to separate contributors. We froze assignments before scoring. Karnataka and Tamil Nadu supplied training soundscapes. Maharashtra, Jharkhand, Kerala and Uttarakhand supplied held-out soundscapes. Focal recordings were split by recordist.

| Correct first choice | Original /756 | Additional /565 | Timed /286 | Focal /44 |
| --- | ---: | ---: | ---: | ---: |
| Default BirdNET | 125 (16.5%) | 187 (33.1%) | 247 (86.4%) | 31 (70.5%) |
| BirdNET with mapped names alone | 124 | 192 | 274 | 38 |
| Log-mel CNN | 84 | 1 | 113 | 5 |
| New classifier, original data only | 127 | 190 | 269 | 37 |
| Add timed calls only | 131 | 191 | 266 | 30 |
| Add focal recordings only | 173 | 193 | 265 | 36 |
| Add both sources | 176 (23.3%) | 195 (34.5%) | 265 (92.7%) | 36 (81.8%) |

The first three columns measure known-only windows. The last measures recording-level retrieval using each species' maximum over sampled windows. With both sources, macro F1 rose from 0.168 to 0.195 on original windows, 0.175 to 0.191 on additional windows and 0.442 to 0.681 on timed windows. Each macro average covers species present in that set.

**What changed.** The four new classifiers shared 5,136 training windows after removing sessions shared with validation or test. Five folds held out complete Western Ghats sites or other recording groups. A logistic model combined out-of-fold ridge scores, mapped BirdNET scores and their margins. Each added source received equal total weight. Timed data supplied 1,270 known windows. Each of 118 focal recordings contributed one example pooled from up to two clips with the strongest target support. Validation macro F1 plus group-balanced top-1 selected both sources, with a multilabel cutoff of 0.11. The default has a different training pool. Compare the last four rows to isolate the effect of adding data.

**Rejection still limits the benefit.** With the default noise and novelty decisions held fixed, correct first choices accepted as known increased from 55 to 85 on original windows, 106 to 109 on additional windows and 112 to 114 on timed windows. Only 117/286 external known windows passed the gate. Of 655 windows containing unfamiliar calls, the gate flagged 417 (63.7%) as unfamiliar and accepted 188 as known.

**Uncertainty.** Paired 95% intervals for the top-1 change from default to both sources used 2,000 bootstrap draws. Resampling 12 original site or source groups gave +0.4 to +15.1 percentage points. The corresponding ranges were −0.5 to +4.7 for 26 additional sessions with known calls, −3.1 to +25.8 for 11 external state/date groups and −2.6 to +25.0 for 22 focal recordists. Only five species appear in the timed benchmark, with `Pellorneum ruficeps` in 170/286 windows. Equal weighting of state/date groups reduced timed top-1 from 71.4% to 69.1% with the new classifier. Focal labels cover all 23 species but have no verified call times.

The old benchmarks have informed prior development. Reserve fresh groups for future model selection checks. [Reproduction steps](docs/training.md#external-audio-comparison) produce `data/expansion/experiments/audio_transfer/comparison.json`. Repeating the comparison with cached features reproduced the report byte-for-byte.

## Acoustic comparison on 21 December

**Keep the existing BirdNET model as the default.** The candidate recovered more correct identifications after the decision about unfamiliar calls, but its species rankings were less reliable on additional recording sessions. The hybrid uses candidate rankings and the original noise and novelty decisions.

| Test set | Version | Correct top species | Correct and accepted | Macro F1 | Unfamiliar recall | Noise F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Default | 125/756 (16.5%) | 55 | 0.168 | 66.2% | 0.884 |
| Original | Candidate | 145/756 (19.2%) | 108 | 0.171 | 52.5% | 0.876 |
| Original | Hybrid | 145/756 (19.2%) | 74 | 0.171 | 66.2% | 0.884 |
| Additional | Default | 187/565 (33.1%) | 106 | 0.175 | 37.1% | — |
| Additional | Candidate | 134/565 (23.7%) | 121 | 0.198 | 50.8% | — |
| Additional | Hybrid | 134/565 (23.7%) | 74 | 0.198 | 37.1% | — |

On the additional recordings the candidate reported a known species more often. Of all such decisions, 121/598 (20.2%) were correct, compared with 106/516 (20.5%) for the default. A correct decision requires a known-only window and a matching first-ranked species.

**Where the rankings changed.** White-cheeked Barbet accounted for 135 additional known windows across just four sessions. The default ranked it first 109 times and the candidate 52 times. On the original split, 187 windows contained both known and unfamiliar calls. The default ranked a known species correctly and flagged the unfamiliar call on 95 of these windows. The candidate did both on 31 and the hybrid on 76. This measures two window-level outputs, without locating individual calls.

**Training.** Mapping the Yellow-browed Bulbul from `Iole indica` to BirdNET's `Acritillas indica` covered all 23 species. We removed 297 training windows from five overlapping site/date groups. The noise classifier used 6,046 windows. The detector learned from 5,064 Western Ghats windows with time and frequency annotations, including shifts and mixtures during training. Validation selected epoch 3 of 24 and a blend of 80% standardized BirdNET logits and 20% detector logits. The separate local classifier received zero weight. The same validation split selected thresholds, so score calibration still needs an independent check.

**Limits.** The [48 additional sessions](data/README.md#acoustic-evaluation-recordings) provided 565 known and 455 unfamiliar windows with no noise-only controls. Only 26 sessions included known calls, covering 13 species. After the first evaluation we found zero-duration annotations affecting 117 detector training windows, fixed the preprocessing and repeated the same training and selection procedure. The table reports that rerun. Treat these sessions as a development benchmark for future experiments.

Resampling whole sessions 2,000 times gave paired 95% intervals for the change in top-1 accuracy of −3.2 to +10.8 percentage points on the original set and −22.8 to +1.8 points on the additional set. Both intervals include zero. [Reproduce the comparison](docs/training.md#reproduce-the-acoustic-comparison) to inspect `models/acoustic_candidate/comparison.json`.

## Targeted training expansion

We added [563 training windows from 28 sessions](data/README.md#targeted-training-recordings) for Southern Hill Myna, Square-tailed Bulbul and Large-billed Leaf Warbler. The same 24-epoch procedure selected epoch 14 on validation. The new blend included the local classifier, so the full-model comparison also reflects model selection. The original checkpoint and evaluation splits stayed unchanged.

| Model | Original top-1 | Additional top-1 | Original unknown recall | Additional unknown recall |
| --- | ---: | ---: | ---: | ---: |
| Default | 16.5% | 33.1% | 66.2% | 37.1% |
| Previous candidate | 19.2% | 23.7% | 52.5% | 50.8% |
| Targeted candidate | 19.8% | 16.8% | 54.0% | 50.8% |

The targeted model got 150/756 original and 95/565 additional known windows right. On the original single-species windows, myna hits rose from 2 to 12 of 127, bulbul hits fell from 7 to 0 of 94 and leaf warbler hits stayed at 0 of 107. All 107 leaf warbler windows came from one site/date. On the additional set, White-cheeked Barbet hits dropped from 52 to 13 of 135. Keep the default.

**Separate five-fold experiment.** We refit logistic classifiers on fixed BirdNET embeddings, comparing the same 5,064 original training windows across 34 Western Ghats sites. Each fold excluded all dates and new recordings at its held-out sites. The four India Ecoacoustics recording groups remained training-only. Site selection for additional data was informed by previous errors, so these are development results.

| Classifier training set | Top-1 | Mean average precision across three targets |
| --- | ---: | ---: |
| Original | 542/5,064 (10.7%) | 0.082 |
| Expanded | 583/5,064 (11.5%) | 0.093 |
| Expanded with equal total weight per session | 612/5,064 (12.1%) | 0.100 |
| Session weights adjusted for timing evidence | 672/5,064 (13.3%) | 0.140 |

Weighting improved top-1 in four of five folds against the original classifier. The weighted classifier still ranked leaf warbler first 905 times, with only 191 matches. The full model and this classifier have different training and evaluation procedures. [Reproduce both experiments](docs/training.md#reproduce-the-targeted-training-run).

### White-cheeked Barbet and call detector ablation

We replayed `src.ablate_detector` using the saved detector trained without White-cheeked Barbet (*Psilopogon viridis*) on 4,808 windows, selected at epoch 16 of 24. This historical experiment excluded shared sessions but predates waveform screening. Parentheses count windows where the **barbet itself** ranked first. A correct co-occurring species only counts toward total hits.

| Scoring method | Validation /386 (barbet /52) | Validation F1 | Original /756 (barbet /32) | Original F1 | Additional /565 (barbet /135) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mapped BirdNET prior | 130 (42) | 0.177 | 124 (5) | 0.175 | 192 (109) |
| Standardized prior | 119 (0) | 0.227 | 150 (0) | 0.152 | 112 (31) |
| Standardized prior with full detector | 126 (1) | 0.237 | 145 (0) | 0.171 | 134 (52) |
| Detector excluding barbet, retaining its prior | 122 (3) | 0.228 | 151 (0) | 0.160 | 120 (36) |
| Full screened model | 129 (36) | 0.222 | 183 (6) | 0.218 | 189 (108) |

Class-wise standardization alone reduced barbet hits from 109 to 31 on the additional sessions. The detector recovered some of that drop. For windows without the barbet, removing it from detector training changed blended hits from 124 to 119 of 334 on validation, 145 to 151 of 724 on the original test and 82 to 84 of 430 on additional sessions.

Detector-only comparisons mask the barbet channel in both arms, exclude barbet windows and use the same score transformation and 0.275 cutoff. Macro F1 across represented remaining classes changed from 0.139 to 0.142, 0.096 to 0.093 and 0.095 to 0.084 respectively. There was no consistent gain. See `models/detector_ablation/report.json`.

## Annotation timing audit

All 230 annotated FLAC files matched the CRC values in the [upstream ZIP](https://zenodo.org/records/16881041). The annotation CSV also matched its published checksum. These checks verify the downloads. They cannot confirm that an annotation describes the sound at a particular timestamp.

For each recording, we compared its annotated regions with a spectrogram after suppressing steady background energy. We shifted the entire annotation pattern in 50 ms steps around the recording. We called the timing evidence strong when the supplied times scored at or above the 95th percentile of all shifts. This exploratory cutoff passed 19/19 five-minute files and 31/211 four-minute files. The original leaf warbler recording `WGH_0500` scored at the 65.5th percentile.

| Known Western Ghats windows | Recordings | Default top-1 hits | Targeted top-1 hits |
| --- | ---: | ---: | ---: |
| Original, stronger timing evidence | 6 | 97/296 | 123/296 |
| Original, remaining recordings | 7 | 23/455 | 23/455 |
| Additional, stronger timing evidence | 6 | 183/193 | 86/193 |
| Additional, remaining recordings | 20 | 4/372 | 9/372 |

Species, site, recording equipment and audibility can all affect this comparison. The groups contain few independent recordings. Keep all windows in the benchmark and review questionable intervals before considering any label changes.

**Weighting experiment.** We multiplied the session-balanced training weights by 0.25 for recordings below the cutoff, then normalized the mean weight to one. The five-fold classifier gained 60 correct rankings over session balancing alone, with a paired 95% site bootstrap interval of +0.2 to +2.5 percentage points. Each fold used timing weights only for its training recordings.

We then refit only the full model's local classifier, freezing the detector, mixing weights, noise and novelty decisions. The effect was smaller and inconsistent across splits. These checks used the same development recordings as earlier experiments.

| Training weights | Validation | Original test | Additional sessions |
| --- | ---: | ---: | ---: |
| Targeted checkpoint | 132/386 | 150/756 | 95/565 |
| Equal per session | 131/386 | 158/756 | 96/565 |
| Session and timing | 128/386 | 156/756 | 103/565 |

The weighted variants both lost validation accuracy. The corresponding test score differences have intervals spanning zero. Keep the default model and the original labels.

### Shared clock and clip checks

The [clock audit](src/audit_alignment.py) found strong alignment on 19/19 five-minute and 33/250 four-minute recordings including the reserved sessions. It also checked the 12 training excerpts against their supplied boxes. Only `call_10` exceeded the 95th percentile of shifted spectral energy. No other annotated box overlapped the 12 marked intervals. A listening review is still needed to assess audible overlap and species identity.

A separate diagnostic compared five time scales and offsets from −30 to +30 seconds at 50 ms intervals. It used only events that fit before any shift at every scale, excluding two reserved files without usable common evidence. The five-minute control preferred the original time scale and zero offset. The highest mean alignment rank on 128 development files came from multiplying times by 1.25 and adding 27.1 seconds circularly. On the 37 usable reserved files, strong alignment fell from four files to one. Even taking the maximum count across the whole grid gave only seven. This exploratory search offers no support for a shared timestamp correction. No source labels were changed.

### Same annotations across two audio releases

**Check the audio and labels together before drawing conclusions about the model.** We matched [Western Ghats and India Ecoacoustics Type A recordings](data/README.md#paired-tamil-nadu-audio) by date and shared time-frequency boxes. Neither model scores nor sound levels entered selection. The two releases appear to share annotations, so this is a file pairing check. It cannot independently verify species identity.

The [offline audit](docs/training.md#paired-audio-audit) kept all Western Ghats labels, offsets, decision thresholds and model weights fixed. It measured how closely each source followed the annotated time-frequency pattern against all circular shifts at 50 ms intervals. A pass means at least the 95th percentile. Negative controls pair each annotation pattern with every other Type A recording in its group.

| Cohort | Western Ghats passes | Type A passes | Mismatched Type A passes |
| --- | ---: | ---: | ---: |
| Existing recordings across 18 dates | 3/30 | 29/30 | 55/870 |
| New sessions across five dates | 2/6 | 6/6 | 0/30 |

We screened 271 local four-minute recordings for repeated audio. To reduce differences from resampling, we compared waveforms at 8 kHz and checked spectrogram similarity across all circular lags. Three paired recordings had waveform correlation above 0.999. In the other 33, absolute correlation was below 0.005 and maximum spectrogram correlation was below 0.060. A constant time shift is unlikely to explain these differences. The selection required shared annotations, so the discrepancy rate applies only to these pairs.

**Recognition on the same labelled intervals.** Each cell gives the Western Ghats result followed by the Type A result. Known hits count correct first choices before rejection. Accepted hits count correct first choices classified as known. Unfamiliar windows can include a known call.

| Cohort and model | Known hits | Accepted hits | Unfamiliar flagged | Unfamiliar accepted as known |
| --- | ---: | ---: | ---: | ---: |
| Five previous evaluation files, default | 0 → 85 /130 | 0 → 49 | 40 → 40 /60 | 18 → 17 |
| Five previous evaluation files, screened | 0 → 103 /130 | 0 → 82 | 34 → 36 /60 | 22 → 22 |
| Six new sessions, default | 8 → 11 /15 | 5 → 5 | 97 → 109 /140 | 34 → 26 |
| Six new sessions, screened | 8 → 9 /15 | 5 → 5 | 78 → 102 /140 | 51 → 31 |

The five earlier evaluation files are a subset of the 30 existing recordings. They came from the additional and reserved sessions and passed the training-session and waveform overlap checks. One recording, `WGH_0909`, contributed 93/130 known windows and 68/85 default hits on Type A. On the six new sessions only three recordings contained known-only windows. Paired 95% bootstrap intervals resampling dates for the default top-1 change were +11.1 to +93.8 percentage points on the earlier five and 0 to +42.9 on the new six. Overlapping windows and few dates limit precision.

Across all 30 existing pairs, including training material, default top-1 changed from 155/1,134 to 748/1,134 and screened from 308/1,134 to 885/1,134. Use these figures only to diagnose sensitivity to the audio source. The original benchmarks and production classifier remain unchanged. Listen to the blinded training clips and obtain independently timed species labels before considering replacement audio.

## Data and splitting

- 140 annotated Western Ghats soundscapes in the original pipeline, 48 additional evaluation recordings, 42 targeted training recordings, 12 unlabelled soundscapes, 134 India Ecoacoustics audio files, 2,100 wildlife images, 2,000 ESC-50 recordings, 3,000 occurrence records, and 946 days of regional weather.
- 11,079 manifest entries. An additional 80 soundscapes contributed 3,740 training-only windows. All original 1,437 validation and 1,975 test observations remained identical after collection expansion.
- Local reference vocabularies include 23 acoustic and 40 visual classes. Eight taxa were deliberately reserved across modalities for open-set evaluation. Other poorly represented classes and generic biological sounds also appear in held-out unknown cases.
- Source recording and camera-site groups are kept together. Image reference observations remain grouped by observation ID. ESC-50 source identifiers appearing in multiple official folds are excluded. Audio and image augmentations are generated only after splitting.
- **Split limitation.** Different recordings can share a location and date. In the original Western Ghats subset, 3 of 9 validation and 2 of 12 test site/date combinations also appear in training. This affects 252 test windows. The supplemental recordings exclude these sessions. The default and candidate used different training pools, so their comparison cannot isolate the effect of the detector.

## Recognition, noise and novelty detection

| Metric | Audio CNN baseline | BirdNET transfer (selected) | ResNet18 baseline | DINOv2 (selected) |
| --- | ---: | ---: | ---: | ---: |
| Known macro F1 | 0.153 | 0.168 | 0.520 | **0.815** |
| Known top-1 accuracy | 11.1% | 16.5% | 57.9% | **82.3%** |
| Unknown AUROC | 0.482 | 0.743 | 0.665 | **0.814** |
| Unknown recall | 11.3% | 66.2% | 51.6% | 51.6% |
| Known false-unknown rate | 21.2% | 45.6% | 26.8% | 14.0% |
| Noise / empty-frame F1 | 0.847 | **0.884** | 0.500 | 0.609 |
| Noise / empty-frame recall | 92.4% | **97.0%** | 35.7% | 50.0% |

The audio test set has 756 known, 539 unfamiliar and 303 noise windows. The image test set has 299 known, 64 unfamiliar and 14 empty-frame observations. Macro F1 for known recognition measures the species head; open-set outcomes are evaluated independently.

### How often does a correct candidate survive the novelty decision?

For each known test example, match the highest-scoring class against any of its reference labels. Then require the saved open-set outcome to be `known` as well. The denominator stays fixed, so rejecting difficult examples cannot inflate this measure.

| Saved predictions | Known examples | Correct top candidate | Correct and accepted as known | Correct but marked unknown | Correct but ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: |
| BirdNET audio | 756 | 125 (16.5%) | 55 (7.3%) | 45 | 25 |
| DINOv2 image | 299 | 246 (82.3%) | 216 (72.2%) | 13 | 17 |

These counts use `indices`, `probabilities` and `outcomes` in `models/{birdnet,dino}_test.npz` with `data/processed/{audio,dino}_index.jsonl` respectively. They describe single windows or images before recording aggregation, multimodal fusion and ecological reranking.

Only 14 source groups contribute the 756 known audio windows. BirdNET marked 19.4% of known validation windows and 45.6% of known test windows as unfamiliar. The novelty model was fitted on that validation set, so the validation rate is optimistic. Also, 187 of 539 unfamiliar audio windows contain a known call alongside an unfamiliar one. Score known-call retrieval and unfamiliar-call detection separately on these mixtures.

Validation selected DINOv2 over ResNet18 (0.768 versus 0.538 macro F1) and the original-training-pool BirdNET classification head over expanded alternatives (0.218 versus 0.196 for all training). Extra training windows still contribute to the BirdNET embedding prototypes and noise head. Visual top-1 accuracy by source is 79.0% on WCS camera traps and 85.3% on iNaturalist reference photos. Western Ghats acoustic recognition remains weak at 16.0% source-specific top-1 accuracy. The India Ecoacoustics Type A test includes only five known windows and provides limited evidence.

## Field investigation and confidence

**What the estimate means.** For each single-sensor observation classified as known with a displayed species, we test whether the first species matches a known reference label. A false acceptance on an unfamiliar or noise observation counts as a mistake. Seven of 412 original audio accepts had no visible candidate and were excluded. This estimate applies before geographic reranking and fusion.

The [offline evaluation](docs/training.md#confidence-and-explanation-checks) fits logistic regression to the log odds of the first score. Five grouped validation folds gave Brier error of 0.240 → 0.202 for audio and 0.131 → 0.124 for images. The final mappings used only validation observations. The cohorts below were previously examined. ECE uses ten equal-width score bins. Lower errors are better.

| Cohort | Correct / displayed | Brier, raw → calibrated | ECE, raw → calibrated | 95% interval for Brier change |
| --- | ---: | ---: | ---: | ---: |
| Original audio | 55/405 | 0.249 → 0.136 | 0.256 → 0.090 | −0.224 to −0.033 |
| Additional audio | 106/515 | 0.175 → 0.148 | 0.178 → 0.131 | −0.121 to +0.077 |
| Reserved audio | 7/352 | 0.115 → 0.048 | 0.252 → 0.160 | −0.130 to −0.033 |
| Original images | 216/240 | 0.085 → 0.091 | 0.052 → 0.055 | −0.004 to +0.015 |

**Limits.** We resampled complete groups 2,000 times. Only 14 groups contributed 320 eligible audio validation windows. Validation and test groups were separate, although the [historical training overlap](#data-and-splitting) remains. Average estimated correctness on the reserved set was 17.9% versus 2.0% observed. This large gap warrants independent field verification. The dashboard exposes the experimental audio estimate alongside the original score. The image mapping remains evaluation-only after its held-out error increased. No calibrated probability is assigned to combined decisions.

**Evidence replay.** Across 1,975 single observations, 68 simulated same-species pairs and 59 mismatched pairs, the investigation preserved all original fusion fields. Component scores reproduced the priority. Replaying each sensor alone changed the outcome on 49/68 same-species pairs for audio and 26/68 for imagery. These are changes in classification, independent of correctness.

**Sensitivity.** We sampled five distinct validation sessions per saved outcome per modality. Muting half-second intervals produced 160 comparisons on 20 recordings. Covering one of 16 patches with the mean color of the model crop produced 304 comparisons on 19 images. One multi-region prediction was skipped. Comparing each unmodified input within the masked batch to its original score gave a maximum absolute difference of 0.0031 for audio and 0.000004 for images. Very small effects can reflect numerical variation. Larger effects can reflect background or masking artefacts. The check measures model sensitivity and cannot establish species identity.

## Multimodal and degraded-input evaluation

The same seed pairs independent recordings and images by reference species. Sampling with replacement permits repeats. These simulations cannot establish performance on simultaneous captures. Saved evidence uses quality 0.8. Degraded branches rerun local inference on noisy audio or augmented images with measured quality.

**Validation.** Only BirdNET and DINOv2 validation predictions enter the 36-setting grid. The objective adds top-1 accuracy, correct minus incorrect acceptances per pair and half the mismatch abstention rate. First maximum wins. A known prediction needs quality ≥0.2, audio score/margin ≥0.35/0.10 or image score/margin ≥0.55/0.30 to count as decisive. The margin is the difference between the two highest retained scores. On 66 validation pairs the gate scored 56 top hits and accepted 39 correct out of 41. It abstained on 30/59 validation mismatches.

**Diagnosis.** Of 29 legacy ambiguities on the clean test, 11 were candidate conflicts, 13 paired known audio with unfamiliar vision, one paired unfamiliar audio with known vision and four mixed uncertain outcomes. Legacy conflict checks ignored the runner-up margin. The first gate still ranked 55/68 correctly. After inspecting that result we separated review ranking from acceptance and repeated validation with unchanged thresholds. Vision leads disputed rankings when its validation reliability and quality dominate. This is a development comparison on a reused test set.

**Matched test results.** Each cell gives top-1 accuracy / accepted-known coverage / error among accepted predictions, in percent, on the same 68 pairs. A dash means the requested input was absent. Top-1 includes review candidates on abstentions.

| Scenario | Audio | Image | Equal weights | Legacy | Gated |
| --- | --- | --- | --- | --- | --- |
| Clean | 23.5 / 57.4 / 82.1 | 82.4 / 69.1 / 0.0 | 67.6 / 27.9 / 5.3 | 80.9 / 52.9 / 0.0 | 82.4 / 54.4 / 0.0 |
| Audio + 5 dB noise | 16.2 / 39.7 / 81.5 | 82.4 / 69.1 / 0.0 | 73.5 / 23.5 / 0.0 | 80.9 / 55.9 / 0.0 | 82.4 / 63.2 / 0.0 |
| Degraded image | 23.5 / 57.4 / 82.1 | 79.4 / 66.2 / 2.2 | 69.1 / 30.9 / 14.3 | 77.9 / 55.9 / 2.6 | 79.4 / 57.4 / 2.6 |
| Missing audio | — | 82.4 / 69.1 / 0.0 | 82.4 / 69.1 / 0.0 | 82.4 / 69.1 / 0.0 | 82.4 / 69.1 / 0.0 |
| Missing image | 23.5 / 57.4 / 82.1 | — | 23.5 / 57.4 / 82.1 | 23.5 / 57.4 / 82.1 | 23.5 / 57.4 / 82.1 |

Clean top hits rose from 55 to 56, matching vision alone. Known decisions rose from 36 to 37 with zero accepted errors. Ambiguities fell from 29 to 28 and three remained unfamiliar. With noisy audio, correct acceptances rose from 38 to 43.

**Mismatches.** Both single streams abstained on 0/59. Equal weights and legacy abstained on 30/59 (50.8%), gated on 26/59 (44.1%). All three fusion methods abstained on all 24 decisive disagreements. A mismatch has no correct shared label, so all joint acceptances here are errors. Single streams are scored against their own labels. The gate trades broad mismatch detection for greater coverage. See `models/application_evaluation.json` for every scenario and denominator.

- 14 independently grouped acoustic test samples: 14.3% clean and 14.3% top-1 accuracy after 5 dB background noise mixing. The small evaluation has limited statistical power. Candidate recall on 14 synthetic overlapping-call pairs was 25.0%.
- 60 independent visual test observations: 78.3% clean top-1 accuracy and 73.3% after controlled brightness, blur and occlusion augmentation.

The image branch currently provides stronger recognition evidence. Fusion reliability weights use validation metrics, and disagreement and low-confidence results remain available for scientific review.

## Biological pattern discovery

HDBSCAN operates on normalized embeddings of predicted unfamiliar observations, capped by source group; reference labels are used only to assess the resulting clusters.

| Modality | Unknown samples examined | Clusters | Unclustered | Reference label purity |
| --- | ---: | ---: | ---: | ---: |
| Acoustic | 94 | 3 | 43 | 0.313 |
| Visual | 81 | 3 | 39 | 0.524 |

### Mixed-call review

BirdNET decisions remain fixed. All 709 predicted unfamiliar audio windows now retain four review candidates, including those omitted by the five-per-recording clustering cap. Segment review previously required a score of 0.15. On the 144 correctly flagged mixed windows this retained a reference known call in 91 cases. Removing the display threshold recovered 124/144, with 95 correct first choices. Review scores do not promote a window to known. Unknown recall remains 357/539 (66.2%) and false-known decisions remain 77/539 (14.3%).

| Reference subset | Flagged unfamiliar | Accepted known | After cap | Clusters represented | Unclustered | Unfamiliar label purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 144/187 | 31 | 13 | 2 | 0/13 | 92.3% |
| Pure unfamiliar | 213/352 | 46 | 30 | 1 | 25/30 | 71.4% |

The remaining 51 of 94 acoustic points are false unfamiliar flags. Overall acoustic clustering stayed at three clusters, 43/94 unclustered (45.7%) and 31.25% purity. Subgroup purity counts majority unfamiliar label occurrences within each represented cluster, excluding known co-calls and unclustered points. Only five pure unfamiliar points were clustered. HDBSCAN still uses whole-window embeddings, so these results do not demonstrate physical source separation.

The investigation queue ranks candidates using novelty and recurrence across source groups. Clusters are candidates for investigation and require scientific validation.

### Recurring unfamiliar calls

**Decision on 22 December 2026.** Keep production HDBSCAN and BirdNET unchanged. The [experimental review](docs/usage.md#recurring-call-review) helps on focal bird recordings. It lost precision on the original test, where 51 of 94 windows were false unfamiliar alerts.

We compared four-second embeddings, three overlapping two-second views reduced to one peak, and both with a profile of BirdNET scores for animals outside the local vocabulary. [Validation](docs/training.md#recurring-unfamiliar-calls) selected four-second profiles with HDBSCAN over the other combinations and average linkage. Pair F1 rose from 0.046 to 0.199 on 72 validation windows. All 41 positive pairs came from four broad ESC-50 categories. On the original test, one species accounted for 40 of 76 positive pairs. These are small, correlated samples.

A predicted pair shares a cluster across different sessions. A true pair shares an unfamiliar reference label. Western Ghats recordings from the same site and day count as one session. Shared known calls earn no credit. Purity includes all annotations in assigned clusters. The table uses HDBSCAN throughout.

| Set and representation | Groups | Unclustered | Purity | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, four seconds | 3 | 43/94 | 31.25% | 40/425 | 40/76 | 0.160 |
| Original, two seconds | 4 | 27/94 | 29.8% | 51/493 | 51/76 | 0.179 |
| Original, selected profile | 3 | 41/94 | 28.9% | 41/467 | 41/76 | 0.151 |
| External flagged, four seconds | 5 | 19/106 | 50.6% | 304/1,379 | 304/421 | 0.338 |
| External flagged, two seconds | 6 | 52/106 | 90.7% | 185/219 | 185/421 | 0.578 |
| External flagged, selected profile | 7 | 38/106 | 88.2% | 237/306 | 237/421 | 0.652 |

On the original test the three methods grouped 13, 12 and 13 of the 13 mixed windows, respectively, and 5, 21 and 6 of the 30 pure unfamiliar windows. Every method reused the same rejection decisions and candidate lists. The historical 124/144 mixed-call retention result stands.

Default BirdNET flagged 106 of [119 external recordings](data/README.md#unfamiliar-recording-benchmark) as unfamiliar (89.1%). It classified six as known, five as ambiguous and two as noise. We chose one four-second window per recording, preferring unfamiliar segments and breaking ties by the largest outside-animal score. Forcing all 119 recordings into clustering raised pair F1 from 0.492 to 0.686 with profiles. This separate diagnostic bypasses file-level rejection.

**What drives the gain.** All 12 external species have output channels in pretrained BirdNET. Removing those same 12 channels from every profile after choosing the windows dropped pair F1 to 0.317 on the flagged subset and 0.280 across all files. This diagnostic keeps the pretrained embedding and the original window selection. It shows dependence on global recognition. The evidence supports finding species outside the local list. The [frog pilot](#frog-call-search) separately tests retrieval without matching global output labels.

Among the 106 flagged recordings, profiles raised mean average precision for retrieving calls from other sessions from 0.771 to 0.844. A paired bootstrap of query sessions gave a 95% interval of +0.048 to +0.100 for the change with a fixed search pool. Among 37 eligible original queries it rose from 0.686 to 0.704 (−0.038 to +0.090). Reciprocal nearest neighbors shared an unfamiliar label in 16/17 external pairs and 4/14 original pairs. These are suggestions for inspection. Only queries with a reference match in another session enter mean average precision.

Two offline CLI runs on the 119 files produced identical JSON. With only IDs and paths, the CLI reproduced the evaluation's decisions, flagged timestamps, groups, pairs and cosine scores. One run took 27.29 seconds and 1,937,880 KiB peak process RSS on the local RTX 4060 while another evaluation was running. See `models/discovery_experiment/comparison.json` for all methods and `recurrences.json` for review IDs and times.

### Shared-neighbor review

**Use when false matches are costly.** On the same 94 audio alerts, the [optional method](docs/usage.md#recurring-call-review) returned 14 groups instead of three. False cross-session pairs dropped from 385 to 39. It recovered 37 of 76 true pairs, down from 40. Reference purity rose from 31.25% to 58.02% and ungrouped windows fell from 43 to 35.

The [development search](docs/training.md#shared-neighbor-review) selected a combination of acoustic similarity and overlap among nearby windows. On 72 validation alerts, pair F1 rose from 0.046 to 0.354. The following comparisons use frozen settings on previously examined cohorts. Each cell shows correct pairs over proposed pairs, followed by F1.

| Cohort | Possible true pairs | HDBSCAN | Shared neighbors |
| --- | ---: | ---: | ---: |
| Original 94 alerts across 38 sessions | 76 | 40/425 · 0.160 | 37/76 · 0.487 |
| 106 flagged external bird recordings | 421 | 304/1,379 · 0.338 | 146/152 · 0.510 |
| 33 GPS-verified frog recordings | 76 | 53/85 · 0.658 | 39/47 · 0.634 |
| Same frogs plus 88 controls | 76 | 75/618 · 0.216 | 32/66 · 0.451 |
| All 119 external bird recordings, automatic scan | 531 | 278/950 · 0.375 | 183/217 · 0.489 |

**Limits.** Windows with unfamiliar calls and no known co-call were grouped in 23/30 cases, up from 5/30. Mixed calls fell from 13/13 to 6/13. All 709 review lists were identical, including the 124/144 known co-call hits. The original sample contains 51 false alerts and one species accounts for 40 of 76 true pairs. Pair counts are correlated. Field labels cover recordings, so a match can reflect shared background. Filtering retained 59/121 files with controls and 117/119 external birds. Missed files still count against recall. The earlier [profile method](#recurring-unfamiliar-calls) remains stronger on the 106 flagged recordings.

**Detection check.** A separate validation-only experiment tested changing ambiguous or weak known predictions to unfamiliar when an outside animal score dominated competing evidence. Nested five-fold evaluation across 307 groups refit the novelty classifier and tried 30 thresholds on the inner folds. Of 1,063 validation windows, four newly triggered an alert. Only one was unfamiliar, two were known and one was noise. Unfamiliar hits rose from 131 to 132 of 374 under refitting. We rejected the change before test evaluation.

### Frog call search

**22 December 2026.** Keep default BirdNET and production clustering unchanged. The [new offline search](docs/usage.md#recurring-call-review) lets reviewers supply an example when the unfamiliar-call filter misses a recording. The [pilot](data/README.md#indian-frog-discovery-check) covers 28 Indian recordings from 16 contributor names and 11 species without a matching BirdNET output name or screened synonym. No model was fitted or threshold selected on these files.

**Detection.** We ran four frozen policies on the same recordings. The last column comes from the [separate 70-file bird check](#independent-recordings-and-unfamiliar-calls). Each policy also marked 36 of 38 ESC-50 controls as noise and two as unfamiliar.

| Policy | Unfamiliar / 28 | Known / 28 | Ambiguous / 28 | Unfamiliar timed windows / 183 | Correct bird accepts / 70 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 7 | 17 | 4 | 8 | 25 |
| Noise review | 7 | 17 | 4 | 8 | 25 |
| Margin review | 12 | 6 | 10 | 8 | 22 |
| Full screened | 12 | 10 | 6 | 64 | 33 |

A recording-level label cannot rule out a bird in the background. The timed check assigned each of 2,223 annotated events to one four-second window by its midpoint. All 183 occupied windows came from one Karnataka recording of *Raorchestes luteolus*.

**Search by example.** Each query used the first four seconds of one frog recording. The search took the best cosine match per contributor across all eligible windows, excluding the query contributor, same file and exact query copies. Both pools used the same 28 queries. A hit required a recording with the same species label from another contributor. Reference labels played no role in ranking.

| Pool before query exclusions | Top-1 hits | Queries with a top-five hit | Relevant results among five per query |
| --- | ---: | ---: | ---: |
| Default alerts only, 7 frogs and 2 controls | 7/28 | 9/28 | 10/140 |
| All 28 frogs and 38 controls | 19/28 | 23/28 | 40/140 |

The gain in top-five hit rate was 50 percentage points. The 95% interval was +34 to +75 points over 2,000 paired bootstrap draws of query contributors with a fixed pool. Longer recordings offer more opportunities to match. The focal labels cannot establish the identity of a particular four-second clip.

The first annotated Karnataka window retrieved all four matching recordings in the first four positions. None of those files had triggered an unfamiliar alert. All 36 annotated windows in the first 180 seconds returned a matching recording first. These queries share a single recording and cannot establish generalization across sites.

**Automatic grouping still needs work.** With one default-selected window per frog recording, cross-contributor mean average precision was 0.549 for whole embeddings, 0.439 with global scores, 0.484 for two-second peaks, 0.314 for pitch and rhythm alone and 0.430 for embeddings plus pitch and rhythm. The change from adding global scores had a paired 95% interval of −0.205 to −0.032. Under a five-pair budget with no contributor reuse, whole embeddings found three correct pairs. Adding 38 noise controls reduced that to one. Among nine default alerts, none of the three disjoint pairs was correct.

Two [CLI](docs/usage.md#recurring-call-review) runs on 67 inputs produced byte-identical JSON. Reversing the input order preserved all five match IDs, timestamps and scores. The evaluator reproduced all five results exactly. The first run took 6.13 seconds with peak process RSS of 1,796,036 KiB on the local RTX 4060. See [reproduction instructions](docs/training.md#frog-call-search) and `models/discovery_experiment/frogs.json`.

### Multi-site field frogs outside BirdNET

The [field benchmark](data/README.md#multi-site-birdnet-absent-field-frog-benchmark) covers seven species absent from BirdNET, five also absent from Perch. The 32 new files have distinct GPS locations and no waveform overlap with 2,994 earlier files. Two earlier recordings bring the total to 34. One lacks GPS. The spectral timing check passed for 32/34 files, including 30/32 new ones. All files stayed outside fitting and threshold selection.

**Detection across 612 annotated frog windows (first 180 s per file).**

| Frozen policy | Files flagged unknown /34 | Annotated unknown /612 | Annotated known (named / empty) | Timing-passing unknown /585 | Unannotated nocturnal windows unknown /417 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default BirdNET | 16 | 201 (32.8%) | 90 / 231 | 191 (32.6%) | 129 (30.9%) |
| Margin review | 22 | 201 (32.8%) | 48 / 12 | 191 (32.6%) | 129 (30.9%) |
| Noise review | 16 | 213 (34.8%) | 90 / 231 | 200 (34.2%) | 136 (32.6%) |
| Full screened | 16 | 252 (41.2%) | 207 / 0 | 240 (41.0%) | 155 (37.2%) |
| Monotonic unknown | 34 | 543 (88.7%) | 1 / 0 | 522 (89.2%) | 384 (92.1%) |
| Monotonic cautious | 34 | 513 (83.8%) | 0 / 0 | 495 (84.6%) | 366 (87.8%) |

Both experimental gates flagged all 34 files. The gates also flagged 87.8%–92.1% of unannotated windows. These windows lack verified absence labels, so their alert rate cannot establish a false-positive rate or identify what made the sounds.

**GPS-verified search.** Excluding the unlocated recording from both queries and gallery left 33 files. One had no same-species partner at another site and date, leaving 32 eligible queries. Using the first annotated call, BirdNET had 24/32 top-1 and **31/32 top-5** hits, mAP 0.623 and zero controls among 160 results. Using the first non-silent window gave 27/32 top-5 hits. Peak energy gave 29/32.

**All-recording comparison.** This table includes the unlocated recording as a separate group. The gallery includes 38 ESC-50 noise clips, 50 Warblr clips labelled bird-absent and 17 DEMAND scenes. Other animals may be present. AUC compares scores of correct top-1 returns with control queries or with searches that exclude the target species.

| Representation (`timed_first`, all 34 + 105 controls) | Top-1 /34 | Top-5 /34 | Relevant /170 | Control intrusions /170 | mAP (95% Δ vs BirdNET) | Absent-both Top-5 /26 · mAP | ROC-AUC vs controls · vs unmatched frogs |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| BirdNET 3.0 (current `call_search`) | 24 | 33 | 81 | 0 | 0.615 | 25 · 0.592 | 0.988 · 0.686 |
| BirdNET validation-centered | 24 | 33 | 82 | 0 | 0.630 (+0.002, +0.027) | 25 · 0.608 | 0.990 · 0.707 |
| BirdNET + global profile | 24 | 32 | 78 | 4 | 0.591 (−0.109, +0.056) | 25 · 0.573 | 0.960 · 0.710 |
| Perch 2.0 | 20 | 32 | 87 | 3 | 0.635 (−0.038, +0.084) | 24 · 0.605 | 0.996 · 0.654 |
| BirdNET + Perch | 20 | 32 | 88 | 1 | 0.642 (−0.023, +0.082) | 24 · 0.614 | 0.997 · 0.644 |
| Pitch/rhythm signature | 19 | 27 | 52 | 21 | 0.376 (−0.338, −0.149) | 21 · 0.373 | 0.584 · 0.618 |

Restricting the frog gallery to default alerts kept all controls and reduced timed BirdNET top-5 hits from 33 to 30. At cosine 0.70, BirdNET still returned a match for 25/34 queries when the target species was absent. Use matches as listening suggestions.

**Automatic discovery.** Each recording supplies one window. The 88-control comparison adds ESC-50 and Warblr to all 34 recordings. The numbers in parentheses count pairs containing a control.

| Representation | Ann. frogs /34 mAP (95% Δ) | Ann. frogs /34 top-5 / top-10 pairs · HDBSCAN F1 | Ann. absent-both /26 mAP · HDBSCAN F1 | Ann. +88 controls top-5 / top-10 (control pairs) | Blind default rep /34 mAP · HDBSCAN F1 |
| --- | --- | --- | --- | --- | --- |
| BirdNET 3.0 | 0.637 | 3/5 · 7/10 · 0.273 | 0.659 · 0.253 | 3/5 (2) · 5/10 (3) | 0.441 · 0.000 |
| BirdNET validation-centered | 0.674 (+0.007, +0.081) | 3/5 · 7/10 · 0.255 | 0.677 · 0.253 | 3/5 (2) · 5/10 (3) | 0.433 · 0.000 |
| BirdNET + global profile | 0.504 (−0.202, −0.068) | 4/5 · 7/10 · 0.000 | 0.599 · 0.000 | 2/5 (3) · 3/10 (7) | 0.397 · 0.120 |
| Perch 2.0 | 0.667 (−0.061, +0.119) | 5/5 · 10/10 · 0.471 | 0.667 · 0.408 | 5/5 (0) · 8/10 (2) | 0.424 · 0.000 |
| BirdNET + Perch | 0.692 (−0.012, +0.126) | 5/5 · 9/10 · 0.428 | 0.693 · 0.395 | 4/5 (1) · 7/10 (3) | 0.446 · 0.000 |
| Pitch/rhythm signature | 0.421 (−0.326, −0.111) | 2/5 · 5/10 · 0.250 | 0.494 · 0.286 | 0/5 (5) · 1/10 (9) | 0.318 · 0.206 |

With controls present, Perch recovered 5/5 correct pairs and BirdNET + Perch recovered 4/5 with one control. On the GPS-verified subset with annotated windows, HDBSCAN pair F1 reached 0.275 for BirdNET, 0.496 for Perch and 0.430 for the combination. With blind window selection on all 34 files, those three representations scored zero. The signature method retained 0.206 F1. See `models/discovery_experiment/field_frogs.json` and [reproduction steps](docs/training.md#multi-site-birdnet-absent-frog-benchmark).

## Automatic field call search

**Question.** Can a listener find a repeating call across sites without marking a query window first? The [field scan](docs/usage.md#recurring-call-review) compares four-second BirdNET embeddings within a batch. For each window, each other session contributes its best cosine score. The score averages the closest three sessions and subtracts the median across all sessions when more than three are available. This discounts common sounds. Each recording contributes one selected window to retrieval and clustering.

The 33 GPS-verified frog files contained 1,426 windows. All files stayed in the pool. One species had no second site, leaving 32 eligible queries. The selector had no species names or annotated timestamps. The filtered variant uses the existing noise cutoff of 0.95 and minimum quality of 0.025. There was no threshold fitting. We examined these cohorts during development, including before adding the noise filter.

| Selection | Top-1 /32 | Top-5 /32 | Mean AP | Both timed, top-1 /32 | Both timed, top-5 /32 | HDBSCAN pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First non-silent window | 10 | 25 | 0.362 | 2 | 8 | 0.190 |
| Cross-session recurrence | 24 | 28 | 0.691 | 18 | 21 | 0.685 |
| With noise and quality checks | **26** | **30** | **0.719** | **19** | **24** | 0.658 |

Top-k requires the same recording-level species label at another site. The stricter columns also require a target annotation midpoint in both windows, a box length of at most eight seconds and no annotated competing species. Untimed distractors keep their ranks. The scan placed 24/33 windows on an annotation, up from 11/33. The earlier [outside-animal score selector](#multi-site-field-frogs-outside-birdnet) had 19/32 top-1, mean AP 0.451 and no clusters on the same GPS subset. Search by example uses a different gallery with multiple windows per recording.

**Stress checks.** Adding 38 ESC-50 and 50 Warblr controls changed the selected windows. The filter retained all 33 frog files and 26 controls. Same-label top-1 was 23/32 and top-5 was 32/32. Requiring timed calls on both sides gave 18/32 and 21/32. Only 75/618 proposed cluster pairs matched labels (12.1% precision). On 119 focal bird files, the filter retained 117. Top-1 tied the first-window baseline at 95/119, top-5 fell from 108 to 104 and mean AP fell from 0.689 to 0.602. Abstentions count as misses. Keep this tool optional and review matches by ear.

**Repeatability.** Two runs on the 33 field recordings returned identical JSON, four groups and eight reciprocal pairs. Seven pairs shared a recording label. Four of those pairs had annotated calls at both timestamps. Wall times were 21.11 and 21.14 seconds on the local RTX 4060. Peak process RSS reached 1,793,428 KiB. The small, geographically concentrated cohort and shared gallery limit generalization. See [commands](docs/training.md#automatic-field-call-search) and `models/discovery_experiment/call_scan/report.json`.

**Encoder comparison (`--scan-encoder`).** Using the exact same noise-filtered four-second windows (`models/discovery_experiment/call_scan/encoders.json`), we compared BirdNET, Perch, an equal-weight BirdNET+Perch combination, and two cheaper two-stage variants that keep BirdNET's selected windows and re-score them with Perch (`birdnet_then_perch`) or both encoders (`birdnet_then_combined`):

| Cohort (noise-masked) | BirdNET top-1 · mAP · HDBSCAN F1 (shared F1) | Perch top-1 · mAP · HDBSCAN F1 (shared F1) | Combined top-1 · mAP · HDBSCAN F1 (shared F1) | BirdNET→Combined top-1 · mAP · shared F1 |
| --- | ---: | ---: | ---: | ---: |
| 33 GPS-verified frogs (/32 queries) | 26 · 0.719 · 0.658 (0.634) | 23 · 0.615 · 0.420 (0.507) | 24 · 0.684 · 0.541 (0.475) | 27 · 0.729 · 0.661 |
| Frogs + 88 controls (/32 queries, 59 kept) | 23 · 0.707 · 0.216 (0.451) | 25 · 0.559 · 0.227 (0.410) | 22 · 0.607 · 0.187 (0.497) | 24 · 0.721 · 0.504 |
| Absent from both encoders (/26 queries) | 20 · 0.680 · 0.672 (0.520) | 23 · 0.697 · 0.392 (0.515) | 22 · 0.687 · 0.469 (0.489) | 22 · 0.695 · 0.505 |
| 119 external birds (117 kept) | 95 · 0.602 · 0.375 (0.489) | 101 · 0.733 · 0.488 (0.380) | **101 · 0.741 · 0.532** (0.386) | 95 · 0.651 · 0.392 |

On 119 external birds, letting both encoders select the clips raised top-1 from 95 to 101, mAP from 0.602 to 0.741 (paired 95% CI +0.100 to +0.180), and HDBSCAN F1 from 0.375 to 0.532; keeping BirdNET's timestamps (`birdnet_then_combined`) stayed at 95 top-1 (mAP 0.651), confirming that joint timestamp selection drove the gain. On the 33 field frogs, BirdNET remained stronger than full Perch (−0.204 to −0.011 mAP) and full Combined (−0.126 to +0.057), while `birdnet_then_combined` nudged mAP to 0.729 (0.721 with controls) and paired with shared neighbors reached 0.504 F1 with zero control pairs among the first ten (vs one for BirdNET). Two separate `--scan-encoder combined` CLI runs on the 119 bird files produced byte-identical JSON. Keep `--scan-encoder birdnet` as default and `--scan-encoder combined` optional.

## AnimalCLAP validation

**Decision.** Keep default BirdNET. On the same 386 known validation windows, AnimalCLAP ranked a correct label first 87 times and in the top five 165 times. The production BirdNET classifier scored 142 and 237. Mapped BirdNET scores alone gave 130 and 216, and Perch scores gave 104 and 240. AnimalCLAP used common names and four seconds of audio padded to ten. Any matching reference label counted. Pretraining overlap cannot be excluded.

Separately, we added [61 weakly labelled files](data/README.md#animalclap-development-sample) to the existing experimental training pool. Perch ridge top-1 rose from 87 to 99 and top-5 from 184 to 195. BirdNET ridge top-1 rose from 101 to 102 and top-5 fell from 170 to 168. Combining the ridge predictions with the screened BirdNET prior reduced top-1 from 129 to 127 and macro F1 from 0.2218 to 0.2195. Unfamiliar recall remained 47.1%. These comparisons used validation data only. See [reproduction](docs/training.md#animalclap-validation) and the local `benchmark.json` and `transfer.json` reports.

## Adaption Labs verification

- 1,650 evidence-derived instruction rows prepared, containing real training evidence and disclosed synthetic incomplete, conflicting and unfamiliar scenarios.
- Adaptive Data run `dataset-cd99fcfb-c769-4bc4-a278-19e88134d9ac-1797686669536` succeeded. The service reports 1,650 of 1,650 rows processed. The 17-credit figure was an estimate. The service quality score rose from 8.0 (B) to 9.6 (A) in `models/adaption_data_evaluation.json`.
- AutoScientist run `56814c55-604f-42fa-a778-7751b40e8dce` succeeded. It trained one Qwen 3.5 2B LoRA iteration on the **raw evidence instructions**. The service reported a best win rate of 29.41% against its 70% target. This measures the training task and establishes no gain in species recognition.
- The local `models/adaption_checkpoint.tar.part` passed `zstd --test` and `tar --zstd -tf`. The rank-16, alpha-32 LoRA configuration and 192 tensors were readable. The Python 3.13 monitor expects a tar archive it can open directly and left this Zstandard export unregistered. Base-model compatibility, inference and independent evaluation remain unverified.

Base-versus-LoRA inference requires the Qwen 3.5 2B base weights, which were excluded from this evaluation. The offline audit reads adapter configuration and safetensors metadata from the Zstandard archive.

### Export fidelity

`src.adaption_audit` matched 1,650 enhanced records in `models/adapted_dataset.jsonl` to 1,650 valid source completions in `models/adaption_source.jsonl` by exact original prompt. Only 638 enhanced completions were standalone JSON objects. Removing Markdown fences recovered all 1,650. Allowing alternate candidate and explanation keys, 787 retained the exact decision and 1,488 retained the ordered species names without flagged foreign mentions. Some decisions contained species names.

The lexical screen found uncertainty language in 324/326 unknown or ambiguous cases and missing-sensor caveats in 368/1,533 applicable cases. Five rows triggered possible unsupported claims or foreign names. Only 203 passed all content checks after parsing. These heuristics can miss inventions and paraphrases. Keep enhanced data out of automatic training pending review. See `models/adaption_audit.json`.

### Explanation comparison

Eight held-out cases cover four decisions in each modality. The adapted arm supplied two examples per case. Times include explanation generation and retries, excluding recognition. Local timing covers fusion and serialization.

| Method | Strict JSON | Accepted decision | All names in accepted prose | Sensor caveat | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Local rules | 8/8 | 8/8 | 3/8 | 8/8 | 0.000213 |
| Hosted Gemma | 0/8 | 8/8 | 5/8 | 2/8 | 2.5832 |
| Gemma with adapted examples | 0/8 | 5/8 | 4/5 | 0/5 | 2.7071 |

`models/adaption_evaluation.json` records per-case latency and strict checks on the final raw response. Acceptance permits embedded JSON with the required decision and bounded explanation. We separately screened saved accepted explanations, excluding local fallbacks. None triggered the unsupported-claim screen. The full local prediction retained all candidate lists. The small trial measures instruction following only. Hosted explanations default to the baseline.

### Offline explanation replay

We replayed saved accepted explanations against the original local evidence. The guard rejects flagged unsupported claims and contradictory single-sensor statements. It adds omitted candidates, uncertainty and missing-sensor caveats. Among the eight accepted baseline texts, complete names rose from 5/8 to 8/8 and sensor caveats from 2/8 to 8/8. Among the five accepted texts with examples, names rose from 4/5 to 5/5 and caveats from 0/5 to 5/5. Three rejected responses stayed excluded. These are lexical checks on a small archived sample. They measure the local edits and cannot establish factual correctness or species accuracy.

The optional example selector now joins enhanced responses to original evidence, checks decisions and ordered candidate lists, and skips flagged examples. Two examples were available for each decision. No new hosted evaluation ran. See `models/adaption_replay.json`.

### Offline batch verification

Two separate `src.batch` processes read `models/batch_check/input.jsonl` with held-out audio, image and a simulated pairing. Both wrote byte-identical JSONL with zero errors. Batch processing took 13.123 and 7.268 seconds, excluding interpreter and Torch startup. Linux process peak RSS was 2,577,084 and 2,551,640 KiB respectively. This checks repeatability on one machine. The final submission announcement describes project links and gives no official inference schema or resource limits.

### Adaption priority experiment

**Keep the production gate.** A 15-feature logistic classifier tested whether to send a known prediction for review. It used confidence, margins, modality presence, class support, noise, novelty and agreement. Its only permitted change was known to ambiguous. Species ranking, noise decisions and unknown recall therefore stayed fixed.

The original instructions used legacy audio CNN and ResNet scores. We excluded 350 simulated rows, matched observed prompts exactly and joined legacy training IDs by modality, confidence, novelty, noise and decision. One mapping was ambiguous and 1,143 rows failed content checks. The remaining 156 matched training examples supplied priorities. Species labels came exclusively from the local training annotations.

Local sampling produced 156 single-sensor cases, 232 shared-species pairs and 472 disjoint pairs. Of these, 134 included multi-label audio. The 564 gated accepts from 117 distinct anchors were eligible for additional training weight. Both priority arms used these same cases with weights proportional to one plus priority, normalized to mean one. Single-sensor repetitions reweight existing examples. The 3,620 base accepts came from training predictions, including simulations. The matched comparison isolates priority weighting within the audited subset.

We checked group separation across train, validation and test. Validation cutoffs retained at least 95% of correct gated accepts separately for audio, image and pairs. The following results use existing held-out scores and the original simulated pairs. Test retention can be lower.

| Policy | Audio correct / wrong accepts | Image correct / wrong accepts | Clean correct accepts of 68 | Mismatches abstained of 59 |
| --- | ---: | ---: | ---: | ---: |
| Production gate | 55 / 357 | 216 / 24 | 37 | 26 |
| Confidence cutoff | 41 / 227 | 206 / 19 | 37 | 30 |
| Logistic, base only | 53 / 353 | 205 / 20 | 37 | 31 |
| Logistic, original priorities | 47 / 323 | 207 / 20 | 36 | 26 |
| Logistic, Adaption priorities | 48 / 332 | 207 / 20 | 36 | 30 |

Adaption weighting caught four additional mismatches versus original priorities while admitting one extra correct and nine extra incorrect audio decisions. All policies had zero wrong clean-pair accepts. The confidence cutoff lost 14 correct audio accepts versus production. These tradeoffs do not support deployment. The training classifiers saw their own training samples, and the test sets have been examined in earlier experiments. The follow-up below checks the effect of using out-of-fold training scores. External validation of this policy is still needed.

### Out-of-fold decision input check

`src.oof_decision` used four grouped folds for 1,126 training images and five folds for 6,343 default or 5,759 screened audio windows. The earlier screened run reused prototypes and a novelty model fitted with held-fold information. The corrected run refits rejection within each fold, links sites with near-duplicate recordings and uses the original 2,603-window species training pool for default BirdNET. Audio calibration excludes held sites. Hyperparameters and validation data are shared, so these comparisons do not constitute nested validation.

| Policy | Audio correct / wrong accepts (triage F1) | Image correct / wrong accepts (triage F1) | Clean accepts /68 | Mismatch abstentions /59 |
| --- | ---: | ---: | ---: | ---: |
| In-sample learned | 53 / 353 (0.126) | 205 / 20 (0.567) | 37 | 31 |
| Default out-of-fold learned | 40 / 212 (0.411) | 206 / 19 (0.595) | 37 | 30 |
| Default, either priority source | 40 / 217 (0.402) | 207 / 20 (0.575) | 37 | 28 |
| Screened gate | 86 / 330 (0.171) | 216 / 24 (0.474) | 36 | 33 |
| Screened out-of-fold learned | 66 / 258 (0.332) | 205 / 19 (0.591) | 36 | 35 |
| Screened, either priority source | 66 / 254 (0.341) | 205 / 19 (0.591) | 36 | 33 |

Triage F1 measures the binary accept/review decision among initial accepts. The learned default policy reduced wrong audio accepts but lost 13 correct accepts relative to the in-sample fit. Original and Adaption priorities produced matching aggregate results in both corrected comparisons. This provides no evidence of an incremental gain from priority changes. The local experiment reused the export with 156 eligible examples for default and 153 for screened. No hosted job ran.

See `models/decision_experiment/oof_report.json` for fold-based results and `report.json` for the earlier in-sample experiment. The 564 draft preferences (285 accept, 279 review) still require review.

## Ghost Population

The [offline command](docs/usage.md#ghost-population) uses only the six organizer tables. Normalization removed 12 duplicate habitat rows, 104 duplicate surveys and 1,037 duplicate detector outputs. Conflicting keys or a change in released CAL site membership stop the run. Missing or impossible indices use a neutral midpoint for habitat and sensor covariates. Invalid detector scores and event counts contribute no likelihood term. We ignore 443 outages, 34 impossible efforts and 57 unknown efforts. A missing report also excludes the visit for that species.

### Held-out CAL results

Five outer folds each hold out 12 complete sites. Each outer training set uses five inner site folds to calibrate prior and observation weights and an occupancy intercept against the four-wave state sequence. CAL estimates average those five inner fits on the untouched outer sites. BLIND estimates average the five outer training fits. Only CAL outcomes enter fitting. The 2,400 CAL site/species/wave estimates and 600 endpoint pairs give the following pooled scores.

| Method | Brier | Log loss | ECE | Loss AUC | Loss AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any usable detection | 0.25500 | 3.52296 | 0.25500 | 0.65953 | 0.27226 |
| Effort adjusted | 0.13780 | 0.43600 | 0.06266 | 0.84440 | 0.53944 |
| Dynamic | 0.05615 | 0.18549 | 0.01202 | 0.95764 | 0.85955 |

Raw estimates use any positive report, or 0.5 without usable visits. The simple baseline starts at 0.5 and scales assumed sensitivity 0.32 and false-positive probability 0.05 by effort fraction. Both baselines rank local losses by W0 presence times W3 absence. Log loss clips probabilities at 0.000001 from either endpoint. ECE uses ten equal-width bins.

The dynamic model enumerates all 16 presence histories. Initial presence and persistence depend on habitat, elevation, isolation, species, region and guild interactions. Separate logistic models learn reports for occupied and absent sites from modality, suitability, firmware, effort, weather, obstruction and time of day. Smoothed score and event-count histograms condition on both state and report. The joint posterior gives the probability of presence in W0 and absence in W3, allowing intermediate changes. Estimates use all four waves retrospectively. The clipped mean ± 1.96 sample SD bands describe variation across five overlapping fits. They have no guaranteed 95% coverage.

### Would the decline persist?

**Yes in aggregate.** Across 60 BLIND sites, observed detection fell from 68.7% to 64.7%. Estimated occupancy fell from 56.4% to 47.9%. For each site and species we held the W0 visits, usable effort, weather, modality and firmware fixed. Combining fitted true and false report rates with each wave's occupancy gives a decline in expected detection from 70.3% to 65.0%. This assumes conditionally independent visits and cannot establish a causal firmware effect.

| BLIND region | Raw change | Occupancy change | Fixed-condition detection change |
| --- | ---: | ---: | ---: |
| CENTRAL | −7.0 pp | −14.1 pp | −8.5 pp |
| NORTH | −16.5 pp | −9.5 pp | −6.0 pp |
| SOUTH | +11.5 pp | −2.1 pp | −1.5 pp |

CENTRAL has the largest estimated decline. The apparent gain in SOUTH disappears under fixed monitoring. SP03 and SP01 have the largest estimated declines, 35.3 and 32.6 percentage points. Flags use a five-point threshold. A monitoring gap marks raw and standardized changes differing by at least five points. BLIND outcomes are unknown. These are hypotheses for verification.

### Field allocation

Each site earns the sum over species of conservation weight times `p + 0.25 × 4p(1−p)`, where p is joint local loss probability. The uncertainty bonus favors ambiguous losses. Greedy reserves the two cheapest sites per region then adds feasible sites by value per cost. Binary MILP reached zero solver gap in each separate scenario, each costing 30 units.

| Pool | CENTRAL / NORTH / SOUTH | MILP value | Greedy value |
| --- | --- | ---: | ---: |
| BLIND | 6 / 8 / 5 | 153.5236 | 153.5236 |
| CAL | 6 / 6 / 3 | 116.0251 | 115.5659 |
| Combined | 7 / 8 / 8 | 168.6041 | 168.6041 |

### Sensor stress tests

`src.ghost_stress` changes held-out W3 survey observations only. Each CAL fold trains and calibrates on unmodified records. The script verifies identical calibration parameters across scenarios and recalculates the BLIND field plan. These are local sensitivity tests. Firmware swaps deliberately corrupt metadata while preserving reports. Random removal uses seed 2026 with a 50% outage probability per visit, shared across species.

| W3 scenario | Usable CAL reports | Overall Brier | W3 Brier | Loss AUC | Original sites retained / new plan size |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observed | 6,297 | 0.05615 | 0.07888 | 0.95764 | 19 / 19 |
| Random outages | 3,396 | 0.06281 | 0.10119 | 0.93833 | 18 / 19 |
| No audio | 3,140 | 0.06464 | 0.10520 | 0.92803 | 17 / 18 |
| Complete outage | 0 | 0.07088 | 0.13096 | 0.90762 | 17 / 18 |
| F1/F2 metadata swapped | 6,297 | 0.06008 | 0.09047 | 0.94555 | 17 / 18 |

All plans cost 30 and met each regional minimum. Final-wave probability error rose most under complete outage. Site overlap measures plan stability only. BLIND labels remain unavailable.

## Functional demonstration

1. Start the application using the instructions in [README.md](README.md).
2. On **Analyze observation**, choose a camera-trap image. Inspect the prediction, candidate scores, animal bounding boxes where detected, and Adaption explanation.
3. Choose an acoustic known/reference sample and display its waveform and log-mel spectrogram. Inspect multiple candidate species and low-confidence outcomes when present.
4. Choose an unfamiliar reference sample or environmental noise sample. Inspect the classification and investigation priority.
5. Combine independently sourced reference observations to demonstrate a simulated multimodal case.
6. Explore **Discovery** for acoustic/visual clusters and the investigation queue.
7. Explore **Ecology** for occurrence locations, recorded species distribution, weather and descriptive correlations.
8. Check the recorded Adaption run statuses under **Evaluation**.

The API and dashboard were exercised against real local models and source observations. Automated tests cover parsing, source-group separation, feature generation, missing/conflicting modalities, noise, unknowns, invalid uploads and real end-to-end inference. Earlier Chromium checks covered analysis, cluster navigation and mobile layout. The bonus tests exercise the API and verify that the dashboard links to the bonus view.

## Verification

### Public commit rehearsal

On 23 December 2026, an isolated checkout of the public commit `9329be2`
ran with the existing pinned Python environment and an empty home directory.
Anonymous GitHub access returned that same commit.

| Workflow | Supplied local inputs | Result |
| --- | --- | --- |
| Source-only tests | Python environment | 137 passed, 35 skipped, 0 failed |
| Ghost Population | Six organizer CSVs | 14 tests passed. All five artifacts matched across runs, with 2,400 CAL and 2,400 BLIND predictions. |
| Offline CPU batch | Cached weights, validation metrics, regional occurrences and two media files | Audio, image and paired predictions matched byte for byte across two runs. A fourth row returned the expected missing-file error. |
| Adaption audit | Cached original examples, adapted export and adapter archive | 787/1,650 classifications preserved and 192 adapter tensors observed. |

The bonus returned a 0.05615 held-out CAL Brier score and 0.95764 loss AUC.
The 19-site BLIND plan cost 30 units with a zero solver gap. The API served
the generated reports. The two bonus runs took 3.51 and 3.45 seconds from
before importing the workflow, peaking at 261,728 KiB process RSS. The two
four-row CPU batch runs took 2.763 and 2.768 seconds excluding interpreter
and Torch startup, peaking at 1,409,400 KiB process RSS. These checks used
one development machine. A fresh dependency installation and a separate
deployment machine still need testing.

### Full local workspace

Run `.venv/bin/python -m pytest -q` from the repository root. The checks on 23 December 2026 used the same installed environment after promoting `clean_hybrid` audio (with gate-frozen 5-view secondary overlap boosting and `clean_cal` zero-intercept temperature calibration `T=1.472`), `bioclip2` vision (`BioCLIP-2 + MegaDetector v1000-larch ONNX` with `eb_knn_hybrid` open-set scoring), and upgraded discovery (`known_svd4_shared` audio + `empty_svd4_union_knn_k5_c055` visual), alongside the completed Adaption `Qwen/Qwen3.5-2B` base-vs-LoRA evaluation and 200-row validation-sourced synthetic conflict v2 slice.

| Checkout | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Repository files without private datasets or weights | 243 | 42 | 0 |
| Full workspace (`tests/` + `experiments/ghats_repair/`) | 294 | 0 | 0 |

The source-only run passed 243 tests with 42 skips and the full run (`tests/` + `experiments/ghats_repair/`) passed all 294 tests (`87.75 s`, `22` existing scikit-learn `LogisticRegression(C=...)` FutureWarnings). `uvx --offline ruff check src tests scripts experiments`, `uvx --offline ruff format --check` on all 21 new/modified Python files, and `node --check dashboard/app.js` passed with zero errors, and `AGENTS.md` has zero diff.

- **Offline CLI (`clean_hybrid` audio + `eb_knn_hybrid` `bioclip2` vision default).** Two runs on `models/batch_check/input.jsonl` reproduced identical JSONL byte for byte (`ef32e34d...`, 7.486 s and 7.273 s, peak RSS 4,709,908 and 4,709,112 KiB, zero errors). Two `--investigate --sensitivity` runs also reproduced identical JSONL byte for byte (`3a68798d...`, 9.439 s and 9.628 s, peak RSS 4,719,936 and 4,718,256 KiB, zero errors). The audio-only row (`ghats:WGH_0003...:0.0` → `known`, `Pycnonotus jocosus`, `conf=0.2631`, calibrated `estimated_correct=0.3319` via `temperature` on `341` `clean_cal` examples / `13` groups) preserved exact `clean_hybrid` top-1, pre-boost `decision_margin`, and open-set decisions.
- **API & Dashboard smoke checks.** Verified HTTP 200 on `/`, `/static/app.js`, `/static/style.css`, `/api/summary` (`vision: BioCLIP-2 (ViT-L/14, TreeOfLife-200M) [full + MegaDetector v1000-larch crop] + L2 logistic + eb_knn_hybrid open-set`, `cluster_count: 20` on default `hdbscan_density` audio + `empty_svd4_union_knn_k5_c055` visual), `/api/discovery` (`4` audio `hdbscan_density` + `16` visual `empty_svd4_union_knn_k5_c055` clusters), `/api/discovery?shared_neighbors=true` (`16` audio session-disjoint `known_svd4_shared` + `16` visual `empty_svd4_union_knn_k5_c055` clusters, verified distinct from `/api/discovery`), `/api/ecology`, `/api/ghost-population`, `/api/samples`, and `POST /api/analyze` (audio with `clean_hybrid` temperature calibration + `site_shift_warning` + interval sensitivity, image with BioCLIP-2 4×4 patch occlusion sensitivity, and paired upload with `sensitivity=true`).

- **Field investigation.** Chrome exercised audio, image and paired analysis, interval playback and JSON export at widths of 390 and 1,366 pixels. Two three-row offline runs per mode produced identical files within each mode. Review alone took 6.644 and 6.646 seconds. With masking, the same rows took 7.903 and 7.924 seconds, with peak RSS of 2,247,536 KiB. Timings include first use of the local models and exclude interpreter startup. All original prediction fields matched the saved baseline.
- **Isolated demo.** After extraction into a fresh directory with an empty home and the existing Python environment, two three-row batches reproduced the saved JSONL in 7.513 and 6.784 seconds of batch time. Peak RSS reached 2,224,508 KiB. All five bonus files matched. Seven HTTP checks returned 200. All 187 catalog paths existed and six sample media checks passed.
- **Discovery.** Regenerating the production report yielded identical bytes. Repeating the comparison with the masked diagnostic preserved every earlier metric and review group.
- **Shared neighbors.** Repeated comparisons and field scans reproduced identical files. The 33-file frog scan produced eight groups and eight reciprocal pairs. Chrome checks at widths of 390 and 1,366 pixels switched grouping methods, switched modalities and opened a group representative for review.
- **Audio.** The paired recording audit reproduced the original counts. Two listening exports were byte-identical. Secondary label checks left the earlier ranking metrics unchanged. Two runs of `src.field_audio` produced identical cases, checks and validation metrics in 92 to 93 seconds each.
- **Bonus.** Running `src.ghost_population` in the source checkout with only the six organizer CSVs regenerated all five reports byte for byte.
- **Recognition.** Running `src.evaluation_summary` left the BirdNET and DINOv2 metrics byte-identical.

Raw results and source configuration are recorded in `models/audio_metrics.json`, `models/birdnet_metrics.json`, `models/vision_metrics.json`, `models/dino_metrics.json`, `models/application_evaluation.json`, `models/discovery.json`, `models/adaption_evaluation.json`, and `data/processed/audit.json`.
