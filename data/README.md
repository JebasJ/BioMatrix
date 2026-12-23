# Biodiversity Dataset Collection

The [wildlife pipeline](../docs/training.md) uses recordings from the Western Ghats and other Indian sites, reference photographs, forest camera traps, environmental sounds and regional ecological records. The source inventory describes the upstream collections. The [local subset](#status) is smaller. Raw files and processed manifests stay out of Git.

## Ghost Population inputs

Extract the six organizer files into `data/ghost_population/` with these exact names. This synthetic mission uses a separate species list and requires no wildlife data.

| Files | Purpose | Unique rows after cleaning |
| --- | --- | ---: |
| `sites.csv`, `species.csv` | Site attributes, costs and synthetic species traits | 120 and 10 |
| `habitat_by_wave.csv` | Habitat at four survey waves | 480 |
| `surveys.csv` | Effort, firmware and operating conditions | 5,760 |
| `detector_outputs.csv` | Per-species evidence for each survey | 57,600 |
| `reference_occupancy.csv` | Labels for the 60 CAL sites only | 2,400 |

Keep the original CSVs intact. The [bonus command](../README.md#ghost-population) normalizes keys, checks duplicates, masks outages and writes outputs to `models/ghost_population/`. Never join `SP01`–`SP10` to the wildlife taxonomy.

## Source inventory

| Dataset | Purpose | Available data | License or access terms | Source |
|---|---|---|---|---|
| Western Ghats annotated soundscapes | Bird call recognition, overlapping calls, self-supervised learning | 1,115 annotated recordings, 116 bird species, 4,800 unlabelled recordings | CC BY 4.0 | [Zenodo record](https://zenodo.org/records/16881041) |
| India Ecoacoustics Network | Broader taxonomic coverage | 518 species, 5,815 minutes of strongly and weakly labelled audio | CC BY-NC 4.0 (verified via Zenodo API) | [Preprint](https://www.biorxiv.org/content/10.64898/2026.07.20.739496v1), [record 1](https://zenodo.org/records/18743214), [record 2](https://zenodo.org/records/18927866) |
| WCS Camera Traps | Species recognition, empty frames, animal localization | About 1.4 million images, around 675 species, bounding boxes for a subset | CDLA Permissive | [LILA BC](https://lila.science/datasets/wcscameratraps) |
| SWG Camera Traps | Asian forest wildlife recognition | About 2 million images across 120 categories from Vietnam and Laos | CDLA Permissive | [LILA BC](https://lila.science/datasets/swg-camera-traps) |
| ESC-50 | Environmental noise and robustness evaluation | 2,000 five-second recordings across 50 sound classes | CC BY-NC 3.0 overall, CC BY 3.0 for ESC-10 | [Repository and download](https://github.com/karolpiczak/ESC-50) |
| iNaturalist | Reference photos for species in the acoustic dataset | Research-grade observations and associated photos | Filter to CC0 or CC BY photos, preserve attribution | [Data access](https://www.inaturalist.org/pages/developers), [API](https://www.inaturalist.org/api) |
| GBIF | Species occurrences, taxonomy, location and date | Indian wildlife records, selectable by species and region | Per-record license, account required for bulk occurrence export | [Occurrence API](https://techdocs.gbif.org/en/openapi/v1/occurrence), [Download documentation](https://techdocs.gbif.org/en/data-use/api-downloads) |
| Open-Meteo / Copernicus ERA5 | Historical ecological weather context | Daily weather at the approximate recording coordinates | CC BY 4.0 | [Historical API](https://open-meteo.com/en/docs/historical-weather-api), [License](https://open-meteo.com/en/license) |

## Collection order

1. Obtain the Western Ghats `annotation.csv` and `species.csv`, then download a balanced subset from the [annotated audio archive](https://zenodo.org/records/16881041/files/soundscape_data.zip?download=1) (9.5 GB) and a distributed subset from the 40.3 GB unlabelled archive using HTTP byte ranges.
2. Download WCS or SWG camera-trap annotations first. Use their image paths and class labels to select individual images from cloud storage. Include empty frames and different camera locations.
3. Download the ESC-50 archive (approximately 600 MB) and identify noise classes such as rain, wind, and engines. Preserve biological classes separately.
4. Obtain licensed iNaturalist reference photos for species shared with the acoustic data, then obtain GBIF occurrence and taxonomy records for the same species and regions.
5. Add Indian fauna recordings from the India Ecoacoustics release, using the Goa Type A and Tamil Nadu Type B state archives. The full source dataset is much larger than these subsets.

## Training and validation splits

The prepared manifest contains 11,079 observations across 7,469 training, 1,437 validation, 1,975 test and 198 unlabelled entries. The local classifiers cover 23 audio and 40 image classes. Eight taxa were held out for open-set evaluation. See the [split audit](../evaluation.md#data-and-splitting) for recording overlap and other limits.

Keep recordings, camera sequences and photo observations grouped before augmentation. Preserve source IDs, licenses, attribution and available location and time metadata. Audio and images collected independently support simulated species pairs only.

## Local collection and reproducibility

Use the [project environment](../README.md#run-locally). Obtain the source metadata and archives listed above, then run the collectors from the repository root. Collection requires network access.

```sh
.venv/bin/python scripts/collect_western_ghats.py --count 60
.venv/bin/python scripts/collect_western_ghats.py --unlabelled --count 12
.venv/bin/python scripts/collect_visual_and_metadata.py wcs
.venv/bin/python scripts/collect_visual_and_metadata.py inaturalist
.venv/bin/python scripts/collect_visual_and_metadata.py gbif
.venv/bin/python scripts/index_ecoacoustics.py
```

Western Ghats selections are based on label coverage across the 35 most frequent species. The WCS subset uses records from Indonesia and Laos and samples distinct camera sequences; iNaturalist and GBIF use Western Ghats bird taxa and geographic bounds covering parts of western and southern India. These independently sourced records support species-level alignment. Weather data cover the approximate common coordinates from `recording_location.txt`; individual sensor coordinates are unavailable. The Open-Meteo ERA5 query uses latitude 10.3, longitude 77.2, dates 2018-07-01 to 2021-01-31 and Asia/Kolkata time. The daily variables are mean temperature, precipitation sum, maximum wind speed, and mean relative humidity.

## Status

The initial collection occupied approximately 4.1 GiB on 19 December 2026, including archives. The table excludes later training additions, evaluation cohorts and caches.

| Local folder | Files and labels collected |
|---|---|
| `Western_Ghats/` | 60 annotated and 12 unlabelled FLAC soundscapes, 4,720 annotations covering 45 species, complete upstream metadata. The 72 soundscapes total 4.95 hours. |
| `India_Ecoacoustics/` | Goa Type A archive with 11 audio files and 111 strong annotations covering 12 taxa. Tamil Nadu Type B archive with 123 audio files and 68 taxa. Both archives are extracted and indexed. |
| `WCS/` | 1,033 camera-trap photographs across 19 wildlife classes and an empty-frame class. `collected_images.csv` records the associated labels, sequence IDs, source paths and licenses. |
| `ESC-50/` | All 2,000 labelled WAV files (50 classes), including 1,520 candidate non-biological noise clips. Preserve original fold assignments. |
| `iNaturalist/` | 1,067 licensed reference images across 29 bird taxa, with photo-level attribution and source URLs in `collected_images.csv`. |
| `GBIF/` | 3,000 distinct public occurrence records across 30 bird taxa, including source dataset identifiers and record licenses. |
| `Weather/` | 946 days of ERA5 regional weather context in CSV and JSON format. |

### Data quality notes

- The Type A archive uses different leading sequence numbers than its metadata. The collected index matches the unique state/date/identifier suffix. The Type B archive contains multiple identical files associated with different species labels. Its 123 files represent 114 distinct recording identifiers. Group by `recording_id` for multilabel preparation and splitting, preserving all labels.
- Camera-trap and reference-image sources had some unavailable records and limited observations for several taxa. The collected manifests describe only successfully downloaded files.
- Annotation files from source archives may include records outside the collected subset. Use `collected_annotations.csv`, `collected_type_A_annotations.csv`, and `collected_type_B_metadata.csv` for the local training inventory.
- Western Ghats metadata checksums match Zenodo; all 72 FLAC files were readable with `ffprobe`. Both India Ecoacoustics archives passed ZIP integrity checks. Every collected image was decoded and verified during download, and the local manifests resolve to existing files.
- Preserve the original validation and test groups when adding training data. [Supplemental recordings](#supplemental-training-collection) and [independent checks](#independent-audio-checks) have distinct roles.

## Supplemental training collection

An additional 80 annotated Western Ghats soundscapes were collected on 2026-12-19 and saved under `Western_Ghats/audio_extra/`. The original 60-file annotation subset remains intact. The selected filenames and excluded validation/test site-date sessions are stored in `Western_Ghats/supplemental_selection.json`. They yielded 3,740 eligible training windows while the original 1,437 validation and 1,975 test observations remained identical. The supplemental selection was used for class-distribution experiments, noise training and local embedding prototypes; model selection uses only validation metrics.

## Acoustic evaluation recordings

After collecting the original and supplemental files, run `.venv/bin/python scripts/collect_audio_holdout.py`. The script shuffles annotated filenames from the [Western Ghats archive](https://zenodo.org/records/16881041) (CC BY 4.0) with seed 2026. It selects one recording per site and date, excluding sessions already present in `audio/`, `audio_extra/` or `unlabelled/`. Species labels do not influence selection.

The 48 additional FLAC files occupy about 370 MiB in `Western_Ghats/external_test/`. Reruns use the saved `selection.json` to resume interrupted downloads. Keep this directory separate from training. The evaluator checks session overlap, discards annotations with nonpositive duration and scores four-second windows at two-second intervals where labels are present. These windows do not measure performance on unannotated background audio.

## Targeted training recordings

The [targeted run](../docs/training.md#reproduce-the-targeted-training-run) uses 42 more recordings from the [same Western Ghats collection](https://doi.org/10.5281/zenodo.16881041) (Ramesh et al., 2025, CC BY 4.0). The files occupy 320 MiB in `Western_Ghats/targeted/`. The downloader excludes every previously collected site/date combination, including all 48 evaluation sessions. Multiple files from one new session stay together.

The audit checks for duplicate file content, full decoding, silence, nonfinite samples and invalid time or frequency bounds. Of 701 annotations, 694 passed and seven had zero duration. Four-second windows must contain a target call and only in-vocabulary labels to enter `processed/targeted/manifest.jsonl`.

| Target | Valid annotations | Eligible windows |
| --- | ---: | ---: |
| Southern Hill Myna | 126 | 238 |
| Square-tailed Bulbul | 20 | 42 |
| Large-billed Leaf Warbler | 218 | 283 |

`processed/targeted/audit.json` records source hashes, exclusions and the relative sound energy for each target call. A low percentile suggests checking the timing by ear. Loudness alone cannot establish a species label. The review archive contains cropped, unfiltered excerpts with attribution and source offsets.

Including archives and feature caches, the collection occupied about 7.1 GiB on 21 December 2026.

## External audio expansion

The [transfer experiment](../docs/training.md#external-audio-comparison) keeps new media, source inventories, splits and checkpoints under the ignored `data/expansion/` directory. The initial collection on 21 December 2026 contains 268 recordings (1,344,371,497 audio bytes, about four hours).

- **Time annotations.** The [India Ecoacoustics Type A archive](https://zenodo.org/records/18743214) supplied 102 recordings from six states under CC BY-NC 4.0. Selection required a target species and excluded Goa, previously indexed IDs and Tamil Nadu 2020 because of possible Western Ghats overlap. The collector rejects failed validations and nonpositive spans. The 1,951 retained annotation rows have unspecified validation status. Strong labels here mean timed intervals.
- **Focal recordings.** GBIF sound records supplied 129 [Xeno-canto](https://www.gbif.org/dataset/b1047888-ae52-4179-9dd5-5448ea342a24) and 37 [iNaturalist](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) recordings. The collector prefers Indian recordings and limits each species to eight different named contributors. Of 179 selected files, 166 passed media and duplicate checks. Species labels apply to the recording. Calls may be brief, mixed or absent from individual windows.
- **Provenance.** `datasets/india_a/inventory.json` records archive members, dates, authors and checksums. `datasets/focal/inventory.json` records GBIF IDs, recording URLs, creators, rights holders, media licenses and decoded PCM hashes. Many recordings include noncommercial and share-alike terms. Keep the research assets local and review applicable terms before distributing data or models. Source availability and GBIF search results can change.
- **Taxonomy.** The local label `Iole indica` maps to `Acritillas indica`. The collector also accepts GBIF records indexed under `Luscinia brunnea` when the scientific name explicitly identifies `Larvivora brunnea`.

The experiment excludes exact decoded duplicates against 1,844 local files. This does not detect all resampled copies, aliases of the same recordist or possible overlap with upstream BirdNET pretraining. Some MP3 files decoded with header or timing warnings. Use focal labels only at recording level. The three Western Ghats pilot recordings remain outside this experiment.

## Western Ghats recording overlap

The [waveform audit](../src/audio_integrity.py) screens equal-length, equal-rate files before the [encoder comparison](../evaluation.md#perch-and-birdnet-comparison). Six pairs among 242 local files shared nearly identical audio under distinct site IDs. A different hash or site code cannot guarantee independence. Preserve source labels and quarantine flagged training copies before fitting. Review the pair list and split counts in `data/expansion/experiments/perch/integrity.json` when adding files. Original datasets and prior checkpoints remain unchanged.

## Paired Tamil Nadu audio

The [pairing audit](../evaluation.md#same-annotations-across-two-audio-releases) compares [Western Ghats](https://zenodo.org/records/16881041) recordings (CC BY 4.0) with [India Ecoacoustics Network Type A](https://zenodo.org/records/18743214) Tamil Nadu recordings by Vijay Ramesh, Alayna Trejo and Meghana Srivathsa (CC BY-NC 4.0). The Tamil Nadu 2020 files remain excluded from expansion training. The annotations appear to share a source. Their Type A validation status is unspecified.

The [collector](../scripts/collect_paired_audio.py) matched the date and at least five one-to-one time-frequency boxes. Each edge can differ by at most 0.1 seconds or 1 Hz. It rejects ambiguous same-day matches, repeated boxes and invalid intervals. The 30 existing pairs shared 1,295 boxes. Six new pairs shared another 90. New site/date combinations exclude the prior inventory and pilot recordings. Each new timestamp occurs only once in the Western Ghats labels.

The local folder `data/expansion/datasets/paired_tamil_nadu/` contains 36 Type A files (482,589,939 bytes), six additional Western Ghats files in `unseen/` (48,315,429 bytes), separate selection plans and inventories with SHA-256 hashes. The audio stays outside the training manifests. Preserve the original split and source labels. Follow the [reproduction steps](../docs/training.md#paired-audio-audit).

## Reserved session check

On 21 December 2026 the [collector](../scripts/collect_audio_check.py) selected 39 more files (300 MiB) from the [Western Ghats annotated archive](https://zenodo.org/records/16881041) by Ramesh et al. (CC BY 4.0). It excluded existing site/date combinations and shared timestamps, then chose one recording per eligible site by a seeded filename hash. Only one site was absent from the previous inventory of 242 recordings. Labels did not enter selection.

Keep `data/expansion/datasets/session_check/` separate from training. The collector locks the original inventory and selected files in `plan.json` and records file hashes in `sha256.json`. The [offline check](../src/check_audio_sessions.py) verifies the inventory, checksums and repeated waveforms before scoring labelled four-second windows with two-second hops. The [results](../evaluation.md#reserved-western-ghats-sessions) document weak timing evidence and the effect of correlated windows.

## Independent audio checks

These two evaluation cohorts live under `data/expansion/datasets/`. Each collector saves a filename plan before scoring and a separate inventory with provenance and hashes. Do not merge either into the primary manifest. See the [reproduction steps](../docs/training.md#audio-review-and-transfer-checks).

- **Focal calls.** [New contributors](../scripts/collect_focal_check.py) come from the earlier GBIF search cache for [Xeno-canto](https://www.gbif.org/dataset/b1047888-ae52-4179-9dd5-5448ea342a24) and [iNaturalist](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7). The collector prefers Indian and recent recordings and takes at most four contributors per species. It excludes previous contributors by normalized name and checks for reused URLs. Of 73 planned recordings, 70 passed decoding, duration and sample-rate checks. The `focal_check/` cohort covers 19 local species and 70 distinct contributor names. FFmpeg converts M4A audio to FLAC locally. Per-recording licenses and rights holders remain in the inventory. These are recording-level labels. Contributor aliases and pretraining overlap remain possible.
- **Unfamiliar calls.** The [Type A collector](../scripts/collect_verified_calls.py) uses the [India Ecoacoustics Network release](https://zenodo.org/records/18743214) under CC BY-NC 4.0. It selects bird annotations with `validation=1`, excludes files containing any failed annotation or locally known species, and excludes previously collected state/date groups. The `verified_calls/` selection has 473 annotated events across 18 recordings, 16 state/date groups and 12 states or territories. Contributors can recur. Only labelled events support the unfamiliar reference. Unlabelled co-occurring calls are possible.

## Noise and bird presence controls

Both datasets are evaluation-only. Keep them outside the training manifest and the threshold search.

- [DEMAND](https://zenodo.org/records/1227121) by Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent. The [collector](../scripts/collect_backgrounds.py) saves microphone 01 at 16 kHz for 17 environments under `data/expansion/datasets/demand/` and records file hashes. The release description specifies CC BY-SA 3.0. We use 12 indoor or transport recordings and five outdoor recordings. [Environment descriptions](https://zenodo.org/records/1227121/files/DEMAND.pdf?download=1) do not establish animal absence in each window. Treat this as a measure of review workload.
- [Dynamic-SUPERB Warblr subset](https://huggingface.co/datasets/DynamicSuperb/BirdSoundDetection_Warblrb10k) at revision `956e6de86a7593c23ce7544416494bb49631c6e1`. The [evaluator](../src/evaluate_warblr.py) checks the Parquet SHA-256 and rejects repeated recording IDs or decoded audio within the 200 files. Labels indicate bird presence in a recording. They give no species identity or call time. The subset lacks an explicit license on its card. Keep copies local and check the [original audio terms](https://soundata.readthedocs.io/en/latest/_modules/soundata/datasets/warblrb10k.html) before reuse.

See the [noise evaluation commands](../docs/training.md#noise-rejection-checks).

## Unfamiliar recording benchmark

On 22 December 2026 the [collector](../scripts/collect_discovery_check.py) retained 119 GBIF sound recordings from [iNaturalist](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) (88) and [Xeno-canto](https://www.gbif.org/dataset/b1047888-ae52-4179-9dd5-5448ea342a24) (31). The 12 species come from the earlier Type A unfamiliar list. Each has nine or ten contributors. Of 22 countries, India supplied 56 recordings. The files contain 47.7 minutes of audio and occupy 189,023,005 bytes.

Keep the search cache, 144-record plan and final inventory in `data/expansion/datasets/discovery_check/`. The inventory records credits, source links, licenses and decoded audio hashes. It includes 78 CC BY-NC 4.0, 30 CC BY-NC-SA 4.0, nine CC BY 4.0 and two CC0 1.0 files. Keep media local. Some MP3s emitted decoder warnings. Repeated checks reproduced the retained audio hashes.

The collector excludes previous focal and India Ecoacoustics contributor names, repeated URLs, placeholder credits and duplicate audio. Contributor aliases and overlap with BirdNET pretraining remain possible. The 119 distinct names support a recording-level [evaluation](../evaluation.md#recurring-unfamiliar-calls) only. An occurrence label cannot establish which species vocalized in a selected window. Keep this set outside training and threshold selection.

## Indian frog discovery check

The [collector](../scripts/collect_frog_check.py) searched Indian Anura sound records through the [GBIF occurrence API](https://techdocs.gbif.org/en/openapi/v1/occurrence) on 22 December 2026. Sixteen taxa had at least two eligible contributor names. Four matched BirdNET 3.0 labels directly. [GBIF synonyms](https://techdocs.gbif.org/en/openapi/v1/species) matched a fifth, *Hydrophylax leptoglossa*, to *Hylarana leptoglossa*.

The 42 remaining candidates yielded 28 retained recordings of 11 species from 16 contributor names, including 23 [iNaturalist](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) and five [Xeno-canto Anura](https://www.gbif.org/dataset/bcf8d1fc-6bf0-4f57-9076-7d9ae2828ec2) files. They total 675.9 seconds and 61,728,000 bytes. Licenses include 14 CC BY-NC, nine CC BY and five CC BY-NC-SA, all version 4.0. Some MP3 files emitted decoder warnings. Repeated checks reproduced the retained waveform hashes.

A separate [India Ecoacoustics Type A](https://zenodo.org/records/18743214) Karnataka recording contains 2,223 validation-passed *Raorchestes luteolus* annotations in 803.7 seconds (CC BY-NC 4.0). Its session was excluded from earlier local cohorts. Treat this as one field observation.

Keep media, credits, URLs, licenses, synonyms, plan and inventory local in `data/expansion/datasets/frog_check/`. Exclude all files from fitting and calibration. Contributor aliases, incomplete synonyms, background calls and pretraining overlap remain possible. See the [discovery check](../evaluation.md#frog-call-search) for the limits of recording labels.

## Field soundscape and weak-label check

On 22 December 2026 the [WABAD collector](../scripts/collect_wabad.py) downloaded the Dong Nai (DONG) site from [WABAD](https://zenodo.org/records/17293588) and verified the published MD5 checksums. It covers 60 one-minute 48 kHz recordings from 25 site-days in Vietnam, with 4,541 time-frequency boxes for 61 species. Four species are in the local vocabulary. Keep this set for diagnostics only. Check the record's license before reuse.

The [Type B collector](../scripts/collect_india_b.py) selected 279 weakly labelled [India Ecoacoustics Type B](https://zenodo.org/records/18927866) recordings (CC BY-NC 4.0) lasting 3 to 45 seconds. It skips earlier sessions, coordinates, failed validation flags and inconsistent metadata. It verifies each member's size and CRC from the remote archive. Partitions keep sites and contributor names separate across states:

| State | Partition | Recordings | Local-species files | Earlier contributor names |
| --- | --- | ---: | ---: | ---: |
| Kerala | development | 92 (89 after exclusions) | 92 | 92 |
| Karnataka | diagnostic | 16 | 16 | 15 |
| Madhya Pradesh | holdout | 171 | 66 | 0 |

The other 105 Madhya Pradesh files have one non-local bird from a genus with a local species. They test related unfamiliar birds, which BirdNET may still recognize globally. Labels apply to whole files, and only 18 of 279 have a positive validation flag. Three Kerala files decode to the same audio as earlier Tamil Nadu or GBIF focal files. The [audit](../src/field_audio.py) excludes them. Keep the Madhya Pradesh holdout unscored until a configuration is frozen on validation.

Keep media, plans and inventories local in `data/expansion/datasets/wabad/` and `india_b/`. The inventory SHA-256 values were `895ebfc2b8e9e86bc90a0eb110a2a814e594b3e20626f2570fc7fa763fc35bd0` for WABAD and `58c7a967910be4b31e68df7dd77228fc357d0f95706b1f2e83a8784e493c5801` for Type B. See the [field evaluation](../evaluation.md#field-soundscapes-and-weak-labels).

## Multi-site BirdNET-absent field frog benchmark

On 22 December 2026 the [field frog collector](../scripts/collect_field_frogs.py) selected 32 timed single-species Anura soundscapes (1,597,571,320 bytes, CC BY-NC 4.0) from [India Ecoacoustics Type A](https://zenodo.org/records/18743214), verifying MD5 hashes on the source CSVs and remote archive sizes and CRCs. Every selected species was screened with cached GBIF synonyms (`synonyms.json`) for zero matches in BirdNET 3.0's 11,725-species vocabulary and checked against Perch 2.0's 14,796-species vocabulary.

The 32 new recordings come from 32 distinct GPS sites. They include 30 Kerala recordings, one Karnataka recording and one Himachal Pradesh recording. Dates are distinct within each species. Two earlier recordings have validated annotations. The Himachal Pradesh file has a separate GPS site. The Karnataka file has no GPS coordinates and is excluded from the [evaluator's](../src/evaluate_field_frogs.py) `gps_verified` queries and gallery. The full set contains 34 recordings across seven species.

- **Absent from both BirdNET 3.0 and Perch 2.0 (5 species, 26 recordings):** *Raorchestes beddomii* (6), *Raorchestes blandus* (6), *Raorchestes chlorosomma* (6), *Rhacophorus pseudomalabaricus* (6), and *Bufotes latastii* (2).
- **Absent from BirdNET 3.0 only (2 species, 8 recordings):** *Raorchestes jayarami* (6) and *Raorchestes luteolus* (2).

All 32 new files passed zero-overlap PCM verification against 2,994 prior local audio files. All 32 new recordings have annotations marked `validation=NA`, so the evaluator runs circular-shift spectral timing checks on every recording. The results show that 30/32 new files and 32/34 overall cleared the 95th-percentile cutoff. Keep media, plans, synonyms and inventories local in `data/expansion/datasets/field_frogs/` (do not publish raw coordinates). The inventory SHA-256 was `5cd3c65e30a1c324c4890e00fc345e629fdedba30822eec20ef652dd81ac457f`. Exclude all files from training and threshold selection. See the [multi-site frog evaluation](../evaluation.md#multi-site-field-frogs-outside-birdnet).

## AnimalCLAP development sample

The [metadata](https://huggingface.co/datasets/risashinoda/animalclap-dataset/blob/main/all_metadata.csv) screen used training rows with media URLs for the local vocabulary, including the Yellow-browed Bulbul alias. It excluded prior records by source ID or normalized URL. Preserve the local 1,854-row index at `data/expansion/experiments/animalclap_metadata/candidates.csv`. Its SHA-256 is checked by [the collector](../scripts/collect_animalclap.py). This private index and prior GBIF search caches are prerequisites for exact replay.

Run `.venv/bin/python -m scripts.collect_animalclap` with network access and the previous focal inventories and India metadata in place. The collector matches species and recording IDs to GBIF, checks licenses, excludes earlier contributor names and caps each species at eight recordings. Of 66 planned files, 61 were usable across 14 species and 61 contributor names. No decoded waveform matched 3,026 previous hashes. String matching cannot resolve all contributor aliases.

Keep the media, attribution, `plan.json` and `inventory.json` private under `data/expansion/datasets/animalclap/`. Most files have noncommercial restrictions. These are weak training labels. The [validation comparison](../evaluation.md#animalclap-validation) excludes this sample from the evaluation pool.
