import json

import numpy as np
import pytest

from scripts.collect_targeted_audio import TARGETS, select, session_key
from src.targeted_audio import power_percentiles, valid_box
from src.validate_targeted import session_weights, site, site_folds


def test_selection_excludes_entire_reserved_sessions_even_when_audio_is_missing(tmp_path):
    (tmp_path / "external_test").mkdir()
    (tmp_path / "external_test/selection.json").write_text('["WGH_1_001_20200301_010000.flac"]')
    (tmp_path / "supplemental_selection.json").write_text(
        json.dumps({"filenames": ["WGH_2_002_20200301_010000.flac"]})
    )
    (tmp_path / "collected_annotations.csv").write_text(
        "Filename\nWGH_3_003_20200301_010000.flac\n"
    )
    (tmp_path / "species.csv").write_text("Species eBird Code,Scientific Name\nx,Gracula indica\n")
    rows = ["Filename,Species eBird Code,Start Time (s),End Time (s)"]
    for number in range(1, 5):
        rows.append(f"WGH_9_00{number}_20200301_020000.flac,x,0,1")
    rows.extend(
        [
            "WGH_9_004_20200301_020000.flac,x,1,2",
            "WGH_10_004_20200301_020500.flac,x,1,2",
            "WGH_11_004_20200301_021000.flac,x,1,1",
            "WGH_12_004_20200301_021500.flac,y,1,2",
        ]
    )
    (tmp_path / "annotation.csv").write_text("\n".join(rows))
    assert select(tmp_path) == [
        "WGH_10_004_20200301_020500.flac",
        "WGH_9_004_20200301_020000.flac",
    ]
    with pytest.raises(ValueError):
        session_key("../WGH_1_004_20200301_020000.flac")


@pytest.mark.parametrize(
    "a,b,low,high",
    [
        (1, 1, 500, 1000),
        (-1, 1, 500, 1000),
        (1, 6, 500, 1000),
        (1, 2, 500, 400),
        (1, 2, 500, 17000),
    ],
)
def test_reject_bad_annotation_bounds(a, b, low, high):
    assert not valid_box((a, b, low, high, TARGETS[0]), 4, 32000)


def test_band_power_check_distinguishes_loud_and_quiet_intervals():
    rate = 32000
    audio = np.random.default_rng(42).normal(0, 0.001, rate * 4)
    audio[rate : 2 * rate] += np.sin(2 * np.pi * 1500 * np.arange(rate) / rate)
    boxes = [(1, 2, 1400, 1600, TARGETS[0]), (2.5, 3.5, 1400, 1600, TARGETS[0])]
    loud, quiet = power_percentiles(audio, rate, boxes)
    assert loud["percentile"] > 0.95
    assert quiet["percentile"] < 0.5


def test_site_folds_never_train_on_other_dates_at_test_sites():
    rows = [
        {"source": "Western Ghats", "path": f"WGH_1_{n:03d}_2020030{day}_060000.flac"}
        for day in (1, 2)
        for n in range(5)
    ]
    sites = np.array([site(r) for r in rows])
    held = []
    for train, test in site_folds(sites, np.arange(10) < 5):
        assert len(train) == 8
        assert not set(sites[train]) & set(sites[test])
        held.extend(test)
    assert sorted(held) == list(range(5))


def test_session_weights_preserve_average_and_equalize_session_totals():
    weights = session_weights(["a", "a", "a", "b"])
    assert np.isclose(weights.mean(), 1)
    assert np.isclose(weights[:3].sum(), weights[3])


def test_reject_copied_audio_from_evaluation(tmp_path, monkeypatch):
    from src import targeted_audio

    monkeypatch.setattr(targeted_audio, "ROOT", tmp_path)
    for name in ("external_test", "targeted"):
        (tmp_path / name).mkdir()
    (tmp_path / "external_test/reference.flac").write_bytes(b"duplicate bytes")
    (tmp_path / "targeted/renamed.flac").write_bytes(b"duplicate bytes")
    with pytest.raises(ValueError, match="Duplicate"):
        targeted_audio.audio_digests(["renamed.flac"])


def test_review_selection_covers_four_sessions_per_species():
    from src.review_calls import choose_examples

    files = {
        f"WGH_{i}_00{i}_20201012_080000.flac": {
            "target_calls": [{"species": n, "percentile": 0.30 * i} for n in TARGETS]
        }
        for i in range(4)
    }
    selected = list(choose_examples(files))
    assert selected == list(choose_examples(files))
    assert len(selected) == 12
    for group, species in enumerate(TARGETS, start=1):
        assert (
            len({session_key(f) for g, f, c in selected if g == group and c["species"] == species})
            == 4
        )


def test_timing_peak_and_null_controls():
    from src.audit_timing import timing_percentile

    mask = np.zeros((4, 100), dtype=np.float32)
    mask[0, 3:9] = 1
    mask[3, 61:77] = 1
    assert timing_percentile(mask, mask) >= 0.95
    assert timing_percentile(np.roll(mask, 25, axis=1), mask) < 0.95
    assert timing_percentile(mask, np.zeros_like(mask)) is None
    assert timing_percentile(np.zeros_like(mask), mask) is None


def test_timing_weighting_uses_training_only_and_keeps_weak_examples():
    from src.validate_targeted import timing_weights

    rows = [
        {"source": "Western Ghats", "path": f"WGH_{i}_00{i}_20200301_060000.flac"} for i in range(3)
    ]
    audit = {
        "cutoff": 0.95,
        "files": {
            rows[0]["path"]: {"alignment_percentile": 0.99},
            rows[1]["path"]: {"alignment_percentile": 0.20},
        },
    }
    weights = timing_weights(rows, [0, 1], audit)
    assert weights[0] == 4 * weights[1] and weights[1] > 0
    assert np.isclose(weights.mean(), 1)


def test_timing_breakdown_keeps_every_known_western_ghats_window():
    from src.audit_timing import breakdown

    rows = [
        {"source": "Western Ghats", "kind": "known", "path": name, "labels": ["bird"]}
        for name in ("a", "b", "c")
    ]
    scores = np.ones((3, 1))
    report = breakdown(
        rows,
        scores,
        scores,
        ["bird"],
        {k: {"alignment_percentile": x} for k, x in zip("abc", [0.99, 0.8, None])},
    )
    assert set(report) == {"strong", "other", "unscored"}
    assert all(r["windows"] == 1 and r["default_hits"] == 1 for r in report.values())


def test_local_refit_applies_weights_and_preserves_original_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    from src.weight_acoustic import refit

    x = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, -1]], dtype=float)
    y = np.array([[1, 0], [0, 1], [0, 1], [1, 0], [1, 0], [0, 1]], dtype=bool)
    classifier = make_pipeline(Normalizer(), OneVsRestClassifier(LogisticRegression()))
    classifier.fit(x, y)
    original = classifier.predict_proba(x)
    policy = {"species_threshold": 0.28}
    bundle = {"classifier": classifier, "calibration": policy}
    fitted = refit(bundle, x, y, np.array([5, 1, 1, 1, 1, 1]))
    assert fitted["calibration"] is policy
    assert np.allclose(original, classifier.predict_proba(x))
    assert fitted["classifier"].predict_proba(x)[0, 0] > original[0, 0]
