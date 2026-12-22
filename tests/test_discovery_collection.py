"""Metadata-only selection and repeatable media audit for unfamiliar recordings."""

import json
from collections import Counter

import pytest

from scripts import collect_discovery_check as discovery


def entry(i, author, label="a", url=None):
    return {
        "id": str(i),
        "species": label,
        "recordist": author,
        "date": "2020-01-01",
        "country": "IN",
        "url": url or f"https://example.org/{i}",
    }


def test_discovery_plan_avoids_contributor_and_url_reuse():
    groups = {
        "a": [
            entry(1, "one"),
            entry(2, "two"),
            entry(3, "shared"),
            entry(4, "prior"),
            entry(5, "multi;person"),
            entry(6, "new", url="https://example.org/used?q=123"),
        ],
        "b": [entry(7, "three", "b"), entry(8, "SHARED ", "b")],
        "c": [entry(9, "four", "c")],
    }
    args = ({"prior"}, {"https://example.org/used"})
    plan = discovery.select(groups, *args, species_count=2, limit=2)
    assert [item["id"] for item in plan] == ["8", "2", "7", "1"]
    assert (
        discovery.select({k: v[::-1] for k, v in groups.items()}, *args, species_count=2, limit=2)
        == plan
    )
    with pytest.raises(ValueError, match="fill pool"):
        discovery.select(groups, *args, species_count=3, limit=2)


def test_discovery_reserves_replace_bad_audio_and_ambiguous_authors():
    plan = [
        entry(i, name)
        for i, name in enumerate(
            ["?", "Name", "one & two", "three", "four", "five", "six", "seven", "eight", "nine"]
        )
    ]
    results = [dict(item, pcm_sha256=str(i)) for i, item in enumerate(plan)]
    results[3] = None
    results[4]["pcm_sha256"] = "5"
    kept = discovery.retain(plan, results, {"6"}, minimum=2, limit=2)
    assert kept == results[7:9]
    with pytest.raises(ValueError, match="Insufficient"):
        discovery.retain(plan, results, {"6"}, minimum=4)


def test_discovery_frozen_subset_fails_on_drift_or_missing_species():
    plan = [entry(1, "one"), entry(2, "two", "b")]
    targets = [dict(r, pcm_sha256=str(i)) for i, r in enumerate(plan)]
    discovery.verify_subset(plan, targets)
    for records in (targets[::-1], targets[:1], [dict(targets[0], url="changed"), targets[1]]):
        with pytest.raises(ValueError, match="differs"):
            discovery.verify_subset(plan, records)
    with pytest.raises(ValueError, match="metadata"):
        discovery.retain(targets, [dict(targets[0], pcm_sha256="modified"), targets[1]], set())


def test_saved_discovery_check_is_disjoint_and_balanced():
    path = discovery.OUT / "inventory.json"
    if not path.exists():
        pytest.skip("Optional discovery recordings unavailable")
    items = json.loads(path.read_text())
    planned = json.loads((discovery.OUT / "plan.json").read_text())
    discovery.verify_subset(planned, items)
    people, urls, digests = discovery.exclusions()
    counts = Counter(r["species"] for r in items)
    assert len(counts) == 12 and min(counts.values()) >= 8 and max(counts.values()) <= 10
    assert set(counts) <= set(discovery.labels())
    contributors = {r["recordist"].strip().casefold() for r in items}
    assert all(discovery.single_contributor(r["recordist"]) for r in items)
    assert len(contributors) == len(items) and contributors.isdisjoint(people)
    for field, prior in [("url", urls), ("pcm_sha256", digests)]:
        values = {r[field] for r in items}
        assert len(values) == len(items) and values.isdisjoint(prior)
