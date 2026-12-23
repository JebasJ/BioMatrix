# Background suppression for unfamiliar observations

Local research from 23 December 2026. The experiment replays existing unfamiliar
alerts and holds their window selection, species candidates and decisions fixed.
It changes the representations used to group observations. A proposed pair
links observations in the same cluster from different recording groups. A pair
earns credit when both observations share an unfamiliar reference label.

## Results

| Cohort | Default HDBSCAN pair F1 | Shared-neighbor pair F1 | Shared neighbors with background suppression |
| --- | ---: | ---: | ---: |
| Original acoustic test, 94 alerts | 0.160 | 0.487 | 0.465 |
| Frog recordings without controls, 33 files | 0.658 | 0.634 | 0.639 |
| Frog recordings and controls, 121 files | 0.216 | 0.451 | 0.504 |
| External bird recordings, 119 files | 0.375 | 0.489 | 0.510 |
| Original image test, 81 alerts | 0.324 | 0.346 | 0.372 |

- On the original acoustic test, 381 of 385 incorrect HDBSCAN pairs involved
  a known-only window incorrectly flagged as unfamiliar. The projection recovered
  the same 37 correct pairs as shared neighbors but increased the false pairs
  from 39 to 46. Nine of 13 mixed windows were clustered, up from six with
  shared neighbors and down from 13 with HDBSCAN.
- In the frog cohort with controls, the projection kept 32 correct pairs and
  reduced background-linked pairs from 22 to seven versus shared neighbors.
  Eleven of 88 controls were assigned to a cluster, down from 21.
- On images, the projection retained all 27 correct shared-neighbor pairs and
  reduced pairs involving empty frames from ten to one. Pair precision rose
  from 45.0% to 55.1%. Recall was 28.1%, compared with 66.7% for HDBSCAN.

Keep the existing production clustering. These comparisons cover the same
previously evaluated data. Recording-level focal labels are weaker than timed
annotations. The controls include ESC-50 and Warblr; Warblr bird-absence clips
can contain other animals. These rates describe grouping errors with fixed
alerts. Measuring field false alerts per hour requires independently reviewed
background recordings and a separate detection evaluation.

## Selection and reproduction

The method removes directions learned by singular value decomposition of
normalized background embeddings, then normalizes the remaining features.
Audio selection used five session-grouped training folds with 118 focal
recordings and 60 ESC-50 controls. The selected policy removed 16 directions.
Its mean pair F1 across clean and mixed development folds was 0.414 versus
0.310 for shared neighbors with the original embeddings. Image selection
used a basis from 23 empty frames at distinct training camera sites. The
validation set selected removal of four directions.

Run from the repository root with the existing BirdNET feature caches, call
scan archives, DINOv2 checkpoint and validation images.

```sh
.venv/bin/python -m experiments.discovery_background.evaluate
.venv/bin/python -m experiments.discovery_background.evaluate_images
```

The offline scripts write `report.json` and `images.json` under
`data/expansion/experiments/discovery_background/`.
