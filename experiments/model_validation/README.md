# Model validation on field recordings and camera traps

Local research from 23 December 2026. These checks use the existing BirdNET
and DINOv2 weights. The model policies were frozen before the new recordings
were scored.

## Audio recognition and false alerts

We tested 90 rules that could defer an existing unfamiliar alert when the
mapped BirdNET scores favored a known species. A rule had to preserve at least
95% of existing alerts separately for pure unfamiliar and mixed windows on
validation. It also had to preserve every mixed alert carrying a correct known
candidate. Every candidate rule removed at least one of those mixed alerts.
The rule that suppressed the most known-only alerts removed 46 of them,
along with 21 mixed and 20 pure unfamiliar alerts on validation. Default
BirdNET flagged 345 of 756 known-only windows on the original test.

The [WABAD release](https://zenodo.org/records/17293588) supplied two BERB
recordings from distinct dates and eight BRCAS recordings, one per date.
Selection used published annotations and dates. The 122 usable windows all
contained unfamiliar calls. The BERB local-species annotations covered
intervals longer than the four-second classification windows.

| Timed unfamiliar windows | Default unknown alerts | Mapped BirdNET unknown alerts | Reference review unknown alerts |
| --- | ---: | ---: | ---: |
| BERB, 12 windows | 6 | 12 | 12 |
| BRCAS, 110 windows | 107 | 110 | 110 |

Default BirdNET named three incorrect species on these windows. The other
two policies gave zero named accepts. The cohort has 10 recordings and
supports a limited unfamiliar-call result.

The [Freefield1010 bird-presence labels](https://dcase.community/challenge2018/task-bird-audio-detection)
provided 60 bird-absent and 30 bird-present ten-second excerpts. The
sample excludes Freesound IDs shared with ESC-50. On bird-absent excerpts,
default generated 10 unfamiliar-alert runs versus 11 for each alternative.
That is 60 versus 66 runs per hour of excerpts. Default issued a known name
on one absent clip and neither alternative did. On bird-present excerpts,
default flagged 21 clips and both alternatives flagged 22. These binary
labels cover birds. Other wildlife may be audible, and selected excerpts
provide no estimate of long-duration field false alarms.

## Explanation localization

We checked the strongest positive score drop on correctly named observations.
The random reference chooses uniformly among the eight half-second audio
intervals or 16 image patches. Cases without a positive score drop or
without both an overlapping and a nonoverlapping region were excluded from
the overlap rates.

| Sensor and annotations | Strongest highlight overlapped | Expected matches under uniform selection |
| --- | ---: | ---: |
| WABAD Dong Nai timed calls | 43/49 windows across 11 recording dates | 19.1/49 |
| [WCS camera-trap boxes](https://lila.science/datasets/wcscameratraps) | 54/56 images from 56 sequences | 20.6/56 |

109 test images had individual reference boxes. The image analysis excluded
30 without a known decision, 12 without a box for the predicted species,
and 10 whose predictions combined multiple detected regions. One candidate
image had all 16 patches intersect its reference box. Overlap measures
localization on eligible predictions. It does not establish a causal
explanation or validate explanations of wrong predictions.

## Synchronized fusion and overlapping calls

We selected 15 short held-out [MammAlps clips](https://huggingface.co/datasets/amathislab/Prompting-MammAlps)
across three sites before inspection. Each case used a frame with an
annotated animal and its synchronized four-second audio window. The sample
contained red deer and martens, which are outside the local image vocabulary.
Image-only marked 13 unfamiliar and accepted two incorrect names. Both
gated and legacy fusion returned 10 unfamiliar, three ambiguous and the same
two incorrect accepts. The clips lack call-event labels. None of the
selected clips supplied a two-second annotated empty interval. A broader
capture set is needed for known, empty and conflicting observations.

On 310 mixed WABAD windows, we muted time-frequency bins covered by known
calls while preserving bins marked as shared with unfamiliar calls. Default
BirdNET flagged 133 windows, the annotation mask flagged 134, and a shifted
mask of the same size flagged 136. 258 windows had at least one shared bin.
The diagnostic gives no basis for deploying a source-separation change.

## Reproduction

The scripts use existing local dependencies only. Reports, media, frozen
inventories and external annotations are under
`data/expansion/experiments/model_validation/`. The inventories record the
selected members and hashes. Audio policies also require the local
`models/audio_rank/references.npz` bank.

```sh
.venv/bin/python -m experiments.model_validation.alerts
.venv/bin/python -m experiments.model_validation.field
.venv/bin/python -m experiments.model_validation.background
.venv/bin/python -m experiments.model_validation.explanations
.venv/bin/python -m experiments.model_validation.synchronized
.venv/bin/python -m experiments.model_validation.mixed_calls
```

The cached Adaption export and adapter were also checked offline. The export
preserved classification in 787 of 1,650 examples. A total of 203 examples
passed all automated content checks. The adapter archive has 192 tensors,
rank 16 and alpha 32. Base-versus-adapter inference requires the compatible
Qwen base weights.
