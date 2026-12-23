# Western Ghats recording and annotation checks

Local research from 23 December 2026, after the announced development cutoff.
Default BirdNET, the catalog and the original benchmark are unchanged. Keep this
experiment separate from the competition submission.

## What changed the score?

Two original test recordings have plausible alternatives. With identical labels,
times and Default BirdNET weights, correct top choices changed from 0 to 27 of
35 windows for `WGH_0411` and from 11 to 54 of 102 for `WGH_0674`. The
original benchmark remains **125/756 (16.5%)**. Substituting those two recordings
in a copy gives **195/756 (25.8%)**. Human verification is still needed.

The table below uses a **separate** collection of 20 paired recordings from
13 dates. It covers 12 local species in 554 known windows and 305 unfamiliar
windows, some mixed with known calls. Top-1 counts correct first choices before
rejection. Accepted counts cover all 859 windows. A correct acceptance requires
a known decision and a correct first candidate scoring at least 0.025.

| Audio | Recognition | Top-1 | Correct / wrong accepts | Unfamiliar flagged | Unfamiliar accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Default | 170 (30.7%) | 114 / 351 | 149 | 115 |
| Original | Mapped BirdNET | 162 (29.2%) | 153 / 477 | 30 | 208 |
| Original | Reference review | 169 (30.5%) | 119 / 310 | 94 | 154 |
| 15 proposed substitutions | Default | 416 (75.1%) | 222 / 128 | 205 | 70 |
| 15 proposed substitutions | Mapped BirdNET | 449 (81.0%) | 387 / 186 | 133 | 128 |
| 15 proposed substitutions | Reference review | 442 (79.8%) | 324 / 91 | 197 | 66 |

Of the 13 changed recordings with known windows, 12 improved and one tied
under Default BirdNET. Giving each of the 17 recordings with known windows
equal weight raised average top-1 from 22.4% to 58.1%. A paired bootstrap
resampling dates 2,000 times gave a 95% interval of +21.7 to +65.0 percentage
points for the window-weighted change. Overlapping windows, shared sites and
shared annotations limit generalization. No estimate here establishes species
identity or performance on an independent field survey.

## How we checked the recordings

We paired [Western Ghats](https://zenodo.org/records/16881041) (Ramesh et al.,
CC BY 4.0) and [India Ecoacoustics Type A](https://zenodo.org/records/18743214)
(Tamil Nadu recordings by Vijay Ramesh, Alayna Trejo and Meghana Srivathsa,
CC BY-NC 4.0). Selection required a unique same-date match with at least five
one-to-one time-frequency boxes. The 20 pairs shared 582 boxes. Selection
ignored species names and model predictions. We excluded training and
validation site/day combinations and recording timestamps.

We compared spectral peaks inside the annotation boxes against circular time
shifts. Four originals and 19 alternatives reached the existing 95th percentile
cutoff. We retained all four passing originals and one unresolved recording,
`WGH_0650`. A mismatched recording passed 26 of 380 control comparisons.
Timing alone cannot verify which bird made a call.

## Did the model improve?

Reference review uses 118 training examples to rerank weak calls without
increasing the highest score. We selected its settings on validation alone.
On the unchanged original test, top-1 rose from 125 to 133 of 756, but correct
acceptances fell from 55 to 50 and unfamiliar detections fell from 357 to 346
of 539. Keep Default BirdNET active.

A separate ridge fit excluded 682 windows from the earlier pairing audit and
30 from a newly discovered duplicate. Both `WGH_0285` and `WGH_0853` were
blocked. The timing check retained 1,245 of 4,137 eligible training windows.
Six additional training pairs provided 119 known windows. Across six blend
weights, original and repaired training audio both peaked at **134/386** on
unchanged validation audio. Timing filtering alone scored 136 and the cached
default scored 142. Re-encoding validation for the separate policy comparison
gave 141 for default. The refit was never deployed or scored on test.

## Reproduce locally

Use the existing [paired audio audit](../../docs/training.md#paired-audio-audit),
screened BirdNET caches, reference bank and external training features. Only
`collect` needs network access. Skip both collection commands on this machine.

```sh
.venv/bin/python -m experiments.ghats_repair.collect
.venv/bin/python -m experiments.ghats_repair.collect --training
.venv/bin/python -m experiments.ghats_repair.repair
.venv/bin/python -m experiments.ghats_repair.evaluate
.venv/bin/python -m experiments.ghats_repair.train
.venv/bin/python -m pytest -q tests experiments/ghats_repair
```

Read `alignment.json`, `original_overlay.json`, `results.json`, the two
`*_windows.jsonl` files and `training/fit/validation.json` under
`data/expansion/experiments/ghats_repair/`. Source recordings, attribution,
checksums, manifests and experimental weights stay local.

To compare methods offline on a recording, run
`.venv/bin/python -m experiments.ghats_repair.predict recording.flac`.
It reports non-overlapping four-second windows up to four minutes and pads a
short final window. Scores are uncalibrated. Only `identified` indicates an
accepted name. Other candidates are suggestions for review.
