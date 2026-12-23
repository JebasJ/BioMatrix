"""Exercise the optional validation experiment without Transformers or model files."""

import numpy as np
import pytest

from scripts.collect_animalclap import select
from src.animalclap import prepare, rank_metrics
from src.animalclap_transfer import verify_inventory


def test_selection_requires_license_species_and_independent_recordists():
    entries = [
        {"species": "A", "source": "inat", "recording_id": str(i), "license": "CC-BY"}
        for i in range(10)
    ]
    entries[5]["license"] = "CC-BY-ND"
    media = [
        {
            "species": "A",
            "source": f"https://www.inaturalist.org/observations/{i}",
            "recordist": str(i),
            "id": str(i),
            "country": "IN",
            "url": "https://static.inaturalist.org/a.mp3",
            "license": "https://creativecommons.org/licenses/by/4.0/",
        }
        for i in range(11)
    ]
    media[1]["recordist"] = " 0 "
    media[2]["species"] = "B"
    media[3]["license"] = "unclear"
    media[4]["url"] = "https://invalid.example/a.mp3"
    media[6]["recordist"] = "a;b"
    media[7]["country"] = "GB"
    assert [r["id"] for r in select(entries, media[::-1], {"8"}, limit=2)] == ["0", "9"]


def test_inventory_blocks_known_audio_and_relabels():
    plan = [{"id": "12", "species": "A"}]
    sample = {**plan[0], "pcm_sha256": "digest"}
    verify_inventory([sample], plan, [])
    for records, hashes in (
        ([sample], ["digest"]),
        ([sample, sample], []),
        ([{**sample, "species": "B"}], []),
    ):
        with pytest.raises(ValueError):
            verify_inventory(records, plan, hashes)


def test_prepare_only_resamples_four_seconds():
    padded = prepare(np.ones((1, 128000)))
    assert padded.shape == (1, 480000)
    assert padded[0, 1000] == pytest.approx(1, abs=0.002)
    assert not padded[:, 192000:].any()
    for invalid in (np.zeros((1, 128001)), np.full((1, 128000), np.nan)):
        with pytest.raises(ValueError):
            prepare(invalid)


def test_ranking_credits_any_known_cocall():
    y = np.array([[0, 1, 1], [1, 0, 0]], bool)
    scores = np.array([[0.1, 0.3, 0.9], [0.2, 0.9, 0.3]])
    assert rank_metrics(scores, y) == {"windows": 2, "top1": 1, "top5": 2}
    with pytest.raises(ValueError):
        rank_metrics(scores, y & False)
