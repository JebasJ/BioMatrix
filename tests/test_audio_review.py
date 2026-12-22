"""Guard calibration boundaries, mapped evidence and independent call selection."""

import json

import numpy as np
import pytest

from scripts.collect_verified_calls import eligible, lock
from src.acoustic import legacy_inputs
from src.audio_review import review_decisions
from src.audio_transfer import Samples
from src.audit_alignment import MAX_SHIFT, best_clock, clock_trials, evaluate_clock
from src.audit_timing import FPS, annotation_mask
from src.batch import offline
from src.config import MODELS, ROOT
from src.evaluate_audio_review import (
    counts,
    masks,
    select_policy,
    session_diagnostics,
)
from src.features import decode_audio
from src.inference import WildlifeModels


def test_review_only_changes_eligible_decisions():
    decisions = ["known", "known", "ambiguous", "ambiguous", "ambiguous", "unknown", "noise"]
    scores = np.array([[0.6, 0.55], [0.8, 0.1]] + [[0.2, 0.8]] * 5)
    prior = scores.copy()
    prior[3] = [0.9, 0.1]
    context = np.tile([0.2, 0.1], (7, 1))
    context[4, 0] = 0.9
    before = scores.copy()
    result = review_decisions(scores, prior, context, decisions)
    assert result == ["ambiguous", "known", "known", "ambiguous", "ambiguous", "unknown", "noise"]
    np.testing.assert_array_equal(scores, before)
    assert decisions[0] == "known"
    with pytest.raises(ValueError, match="unaligned"):
        review_decisions(scores, prior[:-1], context, decisions)
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        review_decisions(scores, prior, context, decisions)


def test_synonym_winner_does_not_compete_against_itself():
    prior = np.array([[0.12, 0.85]])
    context = np.array([[0.25, 0.05]])
    old_prior, old_context = legacy_inputs(prior, context, np.array([True, False]))
    assert old_prior[0, 1] == 0 and old_context[0, 0] == 0.85
    scores = np.array([[0.2, 0.65]])
    assert review_decisions(scores, prior, context, ["ambiguous"]) == ["known"]
    assert review_decisions(scores, prior, old_context, ["ambiguous"]) == ["ambiguous"]
    assert review_decisions(scores, prior, context, ["unknown"]) == ["unknown"]


def test_validation_selection_rejects_held_data_and_has_no_forced_winner():
    rows = [{"kind": k, "split": "validation"} for k in ["known", "unknown"]]
    scores = np.array([[0.8, 0.1], [0.8, 0.79]])
    sample = Samples(
        rows,
        np.ones((2, 1)),
        scores.copy(),
        np.full((2, 2), 0.1),
        np.array([[True, False], [False, False]]),
    )
    policy, n = select_policy(sample, scores, ["ambiguous", "known"])
    assert n > 0
    assert review_decisions(
        scores, sample.prior, sample.context, ["ambiguous", "known"], policy
    ) == ["known", "ambiguous"]
    with pytest.raises(ValueError, match="No validation improvement"):
        select_policy(sample, scores, ["known", "unknown"])
    rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="exclusively"):
        select_policy(sample, scores, ["ambiguous", "known"])


def test_mixed_reference_and_session_concentration():
    rows = [{"kind": k} for k in ["known"] + ["unknown"] * 6]
    truth = np.array([[True, False]] * 2 + [[False, False]] * 5)
    scores = np.tile([0.8, 0.1], (7, 1))
    s = Samples(rows, None, None, None, truth)
    m = masks(s, scores)
    status = np.array(["known"] * 6 + ["ambiguous"])
    result = counts(m, status)
    assert result["correct_accepted"] == 1 and result["mixed_accepted"] == 1
    assert result["false_known"] == 5 and result["wrong_accepted"] == 5
    info = session_diagnostics(m, np.array(list("zabcdda")), status, np.arange(7))
    assert info["top_three_false_known"] == [2, 1, 1]
    assert info["remaining_false_known"] == 1
    assert info["pure_vs_correct_novelty_auc"] == 1.0


def test_verified_unknown_requires_bird_pass_and_excludes_failed_files(tmp_path):
    bird = {
        "validation": "1",
        "scientific_name": "Other bird",
        "begin_time": "1",
        "end_time": "2",
        "taxa_info": "{'class': 'Aves'}",
    }
    assert eligible([bird], set()) == [[1.0, 2.0, "Other bird"]]
    assert not eligible([bird], {"Other bird"})
    assert not eligible([bird, dict(bird, validation="0")], set())
    assert not eligible([dict(bird, validation="NA")], set())
    assert not eligible([dict(bird, taxa_info="{'class': 'Amphibia'}")], set())
    path = tmp_path / "frozen.json"
    lock(path, {"id": 1})
    lock(path, {"id": 1})
    with pytest.raises(ValueError, match="Frozen"):
        lock(path, {"id": 2})
    assert json.loads(path.read_text()) == {"id": 1}


def test_clock_trial_recovers_an_injected_offset():
    boxes = [(5, 6, 500, 2400, "a"), (17, 17.8, 3200, 5200, "b"), (38, 39.6, 800, 1700, "c")]
    peaks = annotation_mask(boxes, 80)
    trials = clock_trials(np.roll(peaks, 3 * FPS, axis=1), boxes, 80)[None, ...]
    choice = best_clock(trials)
    assert choice == (0, MAX_SHIFT + 3 * FPS)
    result = evaluate_clock(trials, choice)
    assert result["lag_seconds"] == 3 and result["transformed_strong"] == 1
    assert clock_trials(peaks, [], 80) is None


def test_live_review_matches_an_existing_rank_and_keeps_default():
    if not (MODELS / "birdnet_features_mapped.npz").exists():
        pytest.skip("Local audio caches required")
    from src.train_calls import load_inputs

    rows, _ = load_inputs()
    with (
        np.load(MODELS / "birdnet_features_mapped.npz") as mapped,
        np.load(MODELS / "birdnet_validation.npz") as predictions,
    ):
        positions = {i: j for j, i in enumerate(mapped["indices"])}
        selected = np.array([positions[i] for i in predictions["indices"]])
        old = predictions["outcomes"]
        p = predictions["probabilities"]
        new = np.array(
            review_decisions(p, mapped["prior"][selected], mapped["context"][selected], old)
        )
    with offline():
        default = WildlifeModels(device="cpu")
        variant = WildlifeModels(audio_variant="margin_review", device="cpu")
        assert default.audio_variant == "baseline"
        for direction in ("known", "ambiguous"):
            i = np.flatnonzero((old == direction) & (old != new))[0]
            record = rows[selected[i]]
            offset = record["offset"]
            samples = decode_audio(
                ROOT / record["path"],
                max_seconds=offset + 4,
                start_seconds=offset,
                sample_rate_target=32000,
                local_only=True,
            )
            before = default.analyze_audio(samples)
            after = variant.analyze_audio(samples)
            assert before.classification == old[i] and after.classification == new[i]
            assert before.candidates == after.candidates
            assert before.novelty_score == after.novelty_score
            assert before.noise_score == after.noise_score


def test_focal_selection_separates_contributors_and_media():
    from scripts.collect_focal_check import select

    def row(key, label, author):
        return {
            "id": key,
            "species": label,
            "recordist": author,
            "country": "IN",
            "date": "2026-01-02",
            "url": "audio/" + key,
        }

    pools = {
        "A": [row("5", "A", " Shared "), row("4", "A", " New ")],
        "B": [row("3", "B", "shared"), row("2", "B", "OLD"), row("1", "B", "Other")],
    }
    picked = select(pools, {"old"}, {"audio/1"})
    assert [r["id"] for r in picked] == ["5", "4"]
    assert select({"A": pools["A"][::-1], "B": pools["B"][::-1]}, {"old"}, {"audio/1"}) == picked


def test_focal_hits_and_accepted_decisions_are_separate():
    from src.check_focal_calls import summarize

    records = [{"species": k} for k in "AAB"]
    output = [
        {"decision": "unknown", "first": "A", "top3": ["A"]},
        {"decision": "known", "first": "B", "top3": ["B", "A"]},
        {"decision": "known", "first": "B", "top3": ["B"]},
    ]
    stats = summarize(records, output, output)
    assert stats["top1"] == 2 and stats["top3"] == 3
    assert stats["correct_accepted"] == stats["wrong_accepted"] == 1
    assert stats["equal_species_top1"] == 0.75


def test_unfamiliar_only_audit_never_credits_rejections_as_identifications():
    from src.evaluate_audio_review import compare_policy

    rows = [{"kind": "unknown"} for _ in range(3)]
    scores = np.array([[0.71, 0.70], [0.9, 0.05], [0.3, 0.22]])
    sample = Samples(rows, None, scores, np.full((3, 2), 0.2), np.zeros((3, 2), dtype=bool))
    report, decisions = compare_policy(
        sample, (scores, None, None, ["known", "unknown", "noise"]), ["x", "x", "y"]
    )
    assert decisions.tolist() == ["ambiguous", "unknown", "noise"]
    assert report["unknown_or_noise_changed"] == 0
    assert report["margin_review"]["identification_f1"] is None
    assert report["margin_review"]["false_known"] == 0


def test_mp3_digest_uses_same_samples_as_collector(tmp_path):
    import hashlib

    import soundfile as sf

    from src.audio_expansion import pcm_digest

    if "MP3" not in sf.available_formats():
        pytest.skip("No local MP3 codec")
    path = tmp_path / "clip"
    sf.write(path, np.sin(np.arange(140000) * 0.037) * 0.3, 32000, format="MP3")
    wave, _ = sf.read(path, dtype="int16", always_2d=True)
    assert pcm_digest(path) == hashlib.sha256(wave.tobytes()).hexdigest()


def test_saved_paired_comparisons_are_consistent():
    path = MODELS / "audio_review/comparison.json"
    if not path.is_file():
        pytest.skip("Needs local review comparison")
    report = json.loads(path.read_text())
    for name in ("validation", "original", "additional", "timed", "reserved"):
        result = report[name]
        baseline, review = result["default"], result["margin_review"]
        assert baseline["accepted"] - result["demoted"] + result["promoted"] == review["accepted"]
        assert result["unknown_or_noise_changed"] == 0
        assert sum(review["correct_by_decision"].values()) == result["support"]["correct"]
        assert sum(review["unknown_by_decision"].values()) == result["support"]["unknown"]
    for subset in ("clean", "mismatch"):
        assert (
            report["pairs"]["default"][subset]["count"]
            == report["pairs"]["margin_review"][subset]["count"]
        )


def test_verified_calls_weight_sessions_equally_and_separate_abstentions():
    from src.evaluate_audio_review import unknown_breakdown

    sample = Samples([{"kind": "unknown"} for _ in range(4)], None, None, None, None)
    groups = np.array(["one", "one", "one", "two"])
    decisions = {"baseline": ["unknown", "ambiguous", "noise", "known"]}
    stats = unknown_breakdown(sample, groups, decisions)["baseline"]
    assert stats["equal_group_false_known"] == 0.5
    assert stats["unknown_recall"] == 0.25
    assert stats["groups_with_false_known"] == 1
    sample.rows[0]["kind"] = "known"
    with pytest.raises(ValueError, match="exclusively"):
        unknown_breakdown(sample, groups, decisions)
