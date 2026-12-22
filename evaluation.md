# Beyond the Canopy — Local evaluation

**Updated 22 December 2026.** BirdNET and DINOv2 remain the defaults. All results come from local evaluations. The judging portal's scoring rules and BLIND occupancy labels remain unavailable.

[Recognition](#recognition-noise-and-novelty-detection) · [Fusion](#multimodal-and-degraded-input-evaluation) · [Discovery](#biological-pattern-discovery) · [Adaption Labs](#adaption-labs-verification) · [Ghost Population](#ghost-population) · [Verification](#verification)

## Performance summary

- **Recognition.** On known test observations DINOv2 achieved 82.3% top-1 and BirdNET achieved 16.5%. The corresponding test macro F1 scores were 0.815 and 0.168. The [validation scores](#recognition-noise-and-novelty-detection) served only for model selection.
- **New audio check.** On [39 reserved sessions](#reserved-western-ghats-sessions), default BirdNET ranked 141/379 known windows correctly but accepted only seven correct identifications. Keep the experimental model opt-in.
- **Audio alignment.** In a [cross-release audit](#same-annotations-across-two-audio-releases), only three of 36 pairs with shared annotation patterns had nearly identical waveforms. The audio source materially affected recognition scores.
- **Noise rejection.** [Experimental noise review](#recovering-unfamiliar-calls-from-noise) recovered 236/252 rejected windows with verified unfamiliar birds. A single recording group supplied 194 recoveries. Extra alerts on independent backgrounds limit deployment.
- **Fusion.** The gate ranked the correct species first for 56/68 simulated clean pairs, equal to image-only. It accepted 37/68 as known, all correct. It abstained on 26/59 mismatches, including all 24 decisive conflicts.
- **Discovery.** Known candidates survived in 124/144 correctly flagged mixed windows. Acoustic and visual cluster purity remained low at 31.3% and 52.4%. The [experimental recording review](#recurring-unfamiliar-calls) raised pair F1 from 0.338 to 0.652 on 106 external alerts. F1 fell to 0.317 when all 12 target species scores were removed.
- **Adaption Labs.** The [export audit](#export-fidelity) found 787 of 1,650 classifications preserved. Hosted explanation acceptance was 8/8 without adapted examples and 5/8 with them. The baseline remains active for hosted explanations.
- **Ghost Population.** The dynamic model reduced Brier error by 78.0% relative to raw detection and 59.3% relative to effort adjustment on held-out CAL sites. The [BLIND field plan](#field-allocation) used all 30 units for 19 sites and matched greedy value at zero solver gap. BLIND accuracy remains unknown.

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

**Decision on 22 December 2026.** Keep production HDBSCAN and BirdNET unchanged. The [experimental review](README.md#recurring-call-review) helps on focal bird recordings. It lost precision on the original test, where 51 of 94 windows were false unfamiliar alerts.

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

**What drives the gain.** All 12 external species have output channels in pretrained BirdNET. Removing those same 12 channels from every profile after choosing the windows dropped pair F1 to 0.317 on the flagged subset and 0.280 across all files. This diagnostic keeps the pretrained embedding and the original window selection. It shows dependence on global recognition. The evidence supports finding species outside the local list. Discovery of species absent from the pretrained model remains unverified.

Among the 106 flagged recordings, profiles raised mean average precision for retrieving calls from other sessions from 0.771 to 0.844. A paired bootstrap of query sessions gave a 95% interval of +0.048 to +0.100 for the change with a fixed search pool. Among 37 eligible original queries it rose from 0.686 to 0.704 (−0.038 to +0.090). Reciprocal nearest neighbors shared an unfamiliar label in 16/17 external pairs and 4/14 original pairs. These are suggestions for inspection. Only queries with a reference match in another session enter mean average precision.

Two offline CLI runs on the 119 files produced identical JSON. With only IDs and paths, the CLI reproduced the evaluation's decisions, flagged timestamps, groups, pairs and cosine scores. One run took 27.29 seconds and 1,937,880 KiB peak process RSS on the local RTX 4060 while another evaluation was running. See `models/discovery_experiment/comparison.json` for all methods and `recurrences.json` for review IDs and times.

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

### Offline batch verification

Two separate `src.batch` processes read `models/batch_check/input.jsonl` with held-out audio, image and a simulated pairing. Both wrote byte-identical JSONL with zero errors. Batch processing took 13.123 and 7.268 seconds, excluding interpreter and Torch startup. Linux process peak RSS was 2,577,084 and 2,551,640 KiB respectively. This checks repeatability on one machine. Portal compatibility and resource limits remain unknown.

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

The [offline command](README.md#ghost-population) uses only the six organizer tables. Normalization removed 12 duplicate habitat rows, 104 duplicate surveys and 1,037 duplicate detector outputs. Conflicting keys or a change in released CAL site membership stop the run. Missing or impossible indices use a neutral midpoint for habitat and sensor covariates. Invalid detector scores and event counts contribute no likelihood term. We ignore 443 outages, 34 impossible efforts and 57 unknown efforts. A missing report also excludes the visit for that species.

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

Run `.venv/bin/python -m pytest -q` from the repository root. The checks on 22 December 2026 used the same installed environment.

| Checkout | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Repository files without private datasets or weights | 137 | 35 | 0 |
| Full workspace with local data and checkpoints | 172 | 0 | 0 |

The source-only run took 5.14 seconds and the full run took 33.11 seconds. Ruff lint and formatting checks passed on all 46 changed Python files. Both runs emitted 20 scikit-learn warnings about the deprecated logistic regression parameter `C`. Synthetic fusion tests use an empty occurrence index. Tests that need the organizer release skip when its directory is absent. A partial release fails validation.

- **Discovery.** Regenerating the production report yielded identical bytes. Repeating the comparison with the masked diagnostic preserved every earlier metric and review group.
- **Audio.** The paired recording audit reproduced the original counts. Two listening exports were byte-identical. Secondary label checks left the earlier ranking metrics unchanged.
- **Bonus.** With only the six organizer CSVs added to the source checkout, all 14 bonus tests passed in 10.37 seconds. All five generated reports matched the full workspace byte for byte.
- **Recognition.** Running `src.evaluation_summary` left the BirdNET and DINOv2 metrics byte-identical.

Raw results and source configuration are recorded in `models/audio_metrics.json`, `models/birdnet_metrics.json`, `models/vision_metrics.json`, `models/dino_metrics.json`, `models/application_evaluation.json`, `models/discovery.json`, `models/adaption_evaluation.json`, and `data/processed/audit.json`.
