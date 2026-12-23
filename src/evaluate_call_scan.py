"""Replay call discovery from unmarked audio. Read annotations only when scoring."""

import argparse
import hashlib
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import collect_discovery_check as birds
from scripts import collect_field_frogs as frogs
from scripts import collect_india_audio as india

from .audio_expansion import pcm_digest
from .batch import offline
from .call_scan import perch_vectors, recurring_windows, scan_features, unique_recordings
from .call_search import Recording, index_recording
from .call_signature import disjoint_pairs
from .config import MODELS, ROOT
from .discovery import density_clusters
from .evaluate_acoustic import interval
from .evaluate_field_frogs import paired_timed_records, verify_sites, window_labels
from .evaluate_frogs import controls
from .evaluate_warblr import recordings as warblr
from .features import decode_audio
from .inference import WildlifeModels
from .recurrence import cluster_scores, reference_pairs
from .shared_neighbors import shared_clusters
from .train_calls import load_inputs

OUT = MODELS / "discovery_experiment/call_scan"


def field_records():
    inventory = frogs.OUT / "inventory.json"
    audit = json.loads((OUT.parent / "field_frogs.json").read_text())
    if hashlib.sha256(inventory.read_bytes()).hexdigest() != audit["inventory_sha256"]:
        raise ValueError("Changed field inventory")
    records = {
        k: {**r, "path": frogs.OUT / k, "cohort": "new"}
        for k, r in json.loads(inventory.read_text()).items()
    }
    records.update(paired_timed_records())
    verify_sites(records, india.rows("type_A_metadata.csv"))
    dates = set()
    for name, r in sorted(records.items()):
        if not r["gps_verified"]:
            continue
        key = (r["species"], r["date"])
        if key in dates or hashlib.sha256(r["path"].read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Repeated species-date or changed audio")
        dates.add(key)
        yield name, r


def field():
    for name, r in field_records():
        yield (
            name,
            str(r["site"]),
            r["species"],
            decode_audio(r["path"], 180, 32000, local_only=True),
        )


def background(metadata):
    for r in controls(metadata):
        yield (
            r["id"],
            r["group_id"],
            None,
            decode_audio(ROOT / r["path"], 12, 32000, local_only=True),
        )
    for i, (label, wave) in enumerate(warblr()):
        if label == "absence":
            yield f"warblr:{i}", f"warblr:{i}", None, wave[: 12 * 32000]


def external():
    for row in json.loads((birds.OUT / "inventory.json").read_text()):
        path = birds.OUT / row["id"]
        if pcm_digest(path) != row["pcm_sha256"]:
            raise ValueError("External media changed")
        yield (
            row["id"],
            row["recordist"].strip().casefold(),
            row["species"],
            decode_audio(path, 180, 32000, local_only=True),
        )


def encode():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, _ = load_inputs()
    model = WildlifeModels()
    enc = model.birdnet
    OUT.mkdir(parents=True, exist_ok=True)
    for name, samples in [
        ("field", field()),
        ("controls", background(rows)),
        ("birds", external()),
    ]:
        meta = []
        vectors = []
        for key, group, label, wave in samples:
            rec = index_recording(enc, wave, id=key, group=group, noise_bundle=model.transfer)
            vectors.append(rec.vectors)
            meta.append(
                {
                    "id": key,
                    "group": group,
                    "label": label,
                    "eligible": rec.eligible.tolist(),
                    "hashes": [fp.hex() if fp else None for fp in rec.fingerprints],
                }
            )
        np.savez_compressed(
            OUT / f"{name}.npz", metadata=json.dumps(meta), vectors=np.vstack(vectors)
        )
        print("Encoded", name, len(meta), sum(map(len, vectors)), flush=True)


def load(name):
    tracks = []
    labels = {}
    with np.load(OUT / f"{name}.npz") as saved:
        vectors = saved["vectors"]
        start = 0
        for rec in json.loads(saved["metadata"].item()):
            n = len(rec["hashes"])
            key = rec["id"]
            labels[key] = rec["label"]
            tracks.append(
                Recording(
                    key,
                    rec["group"],
                    None,
                    0.0,
                    vectors[start : start + n],
                    [bytes.fromhex(h) if h else None for h in rec["hashes"]],
                    np.array(rec["eligible"], bool),
                )
            )
            start += n
        if start != len(vectors):
            raise ValueError("Misaligned embeddings")
    return tracks, labels


def rank_active(sim, cross, truth, active, *, annotated=None):
    """Count abstaining queries as misses and omitted positives against recall."""
    hits = {1: 0, 5: 0}
    ap = []
    relevant = truth if annotated is None else truth & annotated[:, None] & annotated[None, :]
    for i in np.flatnonzero(truth.any(axis=1)):
        valid = np.flatnonzero(cross[i] & active & active[i])
        order = valid[np.argsort(-sim[i, valid], kind="stable")]
        ranks = np.flatnonzero(relevant[i, order]) + 1
        for k in hits:
            hits[k] += int(np.any(ranks <= k))
        ap.append((np.arange(1, len(ranks) + 1) / ranks).sum() / truth[i].sum())
    return hits, np.asarray(ap)


def compare(tracks, labels, timed):
    tracks, duplicates = unique_recordings(tracks)
    if duplicates:
        raise ValueError("Repeated audio across benchmark files")
    methods = {
        "first": {t.id: next(i for i, h in enumerate(t.fingerprints) if h) for t in tracks},
        "recurring": recurring_windows(tracks, mask_noise=False),
        "filtered": recurring_windows(tracks),
    }
    return score_methods(
        {name: (tracks, chosen) for name, chosen in methods.items()}, labels, timed
    )


def score_methods(methods, labels, timed, *, extended=False):
    """Score all methods on the same ordered gallery, including abstained queries."""
    reference, (tracks, _) = next(iter(methods.items()))
    rows = [
        {
            "id": r.id,
            "source": "scan",
            "group_id": r.group,
            "labels": [labels[r.id]] if labels[r.id] else [],
            "kind": "unknown" if labels[r.id] else "noise",
        }
        for r in tracks
    ]
    cross, truth = reference_pairs(rows, [])
    query = truth.any(axis=1)
    groups = np.array([t.group for t in tracks])
    if len(set(groups)) != len(groups):
        raise ValueError("The benchmark requires one recording per session")
    report = {"files": len(tracks), "queries": int(query.sum())}
    if not query.any():
        raise ValueError("Expected a query with an independent match")
    for method, (current, chosen) in methods.items():
        if any(
            a.id != b.id or a.group != b.group or a.fingerprints != b.fingerprints
            for a, b in zip(tracks, current, strict=True)
        ):
            raise ValueError("Mismatched scan gallery")
        tracks = current
        active = np.array([t.id in chosen for t in tracks])
        kept = np.flatnonzero(active)
        values = np.stack([t.vectors[chosen.get(t.id, 0)] for t in tracks])
        sim = np.clip(values @ values.T, -1, 1)
        hits, ap = rank_active(sim, cross, truth, active)
        pairs = [
            (kept[i], kept[j])
            for i, j in disjoint_pairs(sim[np.ix_(active, active)], groups[active], 10)
        ]
        assignments = np.full(len(tracks), -1)
        if len(kept) >= 5:
            assignments[active] = density_clusters(values[active])
        stats = cluster_scores(assignments, rows, [], cross, truth)
        report[method] = {
            "selected": len(chosen),
            "controls_retained": sum(labels[k] is None for k in chosen),
            "top1": hits[1],
            "top5": hits[5],
            "map": float(ap.mean()),
            "clusters": stats["clusters"],
            "unclustered": stats["unclustered"],
            "pairs": stats["pairs"],
            "review_pairs": len(pairs),
            "correct_first_ten": sum(int(truth[i, j]) for i, j in pairs),
            "control_pairs_first_ten": sum(
                not labels[tracks[i].id] or not labels[tracks[j].id] for i, j in pairs
            ),
        }
        if timed:
            # Score both timestamps after ranking. Never remove untimed distractors.
            annotated = np.array([chosen.get(t.id) in timed.get(t.id, ()) for t in tracks])
            strict, _ = rank_active(sim, cross, truth, active, annotated=annotated)
            report[method].update(
                timed_windows=int(annotated.sum()),
                both_timed_top1=strict[1],
                both_timed_top5=strict[5],
            )
        if extended:
            shared = np.full(len(tracks), -1)
            shared[active] = shared_clusters(values[active], groups[active])
            report[method]["shared_pairs"] = cluster_scores(shared, rows, [], cross, truth)["pairs"]
        if method == reference:
            ref = ap
        else:
            report[method]["paired_map_change_95pct"] = interval(ap - ref, groups[query])
    return report


def scored_times(field_tracks, records):
    lengths = {t.id: len(t.vectors) for t in field_tracks}
    timed = {
        k: {
            i
            for i, v in enumerate(window_labels(r["boxes"], r.get("other_boxes", []), lengths[k]))
            if v == "annotated"
        }
        for k, r in records
    }
    if timed.keys() != lengths.keys():
        raise ValueError("Field file list differs from cached windows")
    return timed


def evaluate():
    field_tracks, field_labels = load("field")
    controls, control_labels = load("controls")
    bird_tracks, bird_labels = load("birds")
    timed = scored_times(field_tracks, field_records())
    report = {
        "scope": "Exploratory recording-label retrieval in a fixed batch without annotated query times. Background controls can contain other animals."
    }
    for name, tracks, labels in [
        ("field", field_tracks, field_labels),
        ("field_controls", field_tracks + controls, field_labels | control_labels),
        ("birds", bird_tracks, bird_labels),
    ]:
        report[name] = compare(tracks, labels, timed if name != "birds" else {})
        for m in ("first", "recurring", "filtered"):
            result = report[name][m]
            print(
                name,
                m,
                "top-1",
                result["top1"],
                "top-5",
                result["top5"],
                "mAP",
                round(result["map"], 3),
                "pair F1",
                round(result["pairs"]["f1"], 3),
                flush=True,
            )
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def aligned_features(name, samples, encoder):
    """Verify BirdNET cache identity before encoding the same windows with Perch."""
    tracks, labels = load(name)
    features = {}
    for (key, group, label, wave), track in zip(samples, tracks, strict=True):
        if (key, group, label) != (track.id, track.group, labels[track.id]) or key in features:
            raise ValueError("Changed or duplicated scan input")
        features[key] = perch_vectors(encoder, wave, track)
    print(
        "Verified",
        name,
        len(tracks),
        "recordings",
        sum(map(len, features.values())),
        "windows",
        flush=True,
    )
    return tracks, labels, features


def compare_encoders(tracks, labels, features, timed):
    """Replay fixed selection and clustering without using target labels or times."""
    tracks, duplicates = unique_recordings(tracks)
    if duplicates:
        raise ValueError("Repeated audio across benchmark files")
    methods = {}
    for name in ("birdnet", "perch", "combined"):
        gallery = [scan_features(t, features[t.id], name) for t in tracks]
        methods[name] = (gallery, recurring_windows(gallery))
    # Isolate the contribution of reselecting timestamps from the cost of
    # comparing only the final BirdNET-selected clips in the second encoder.
    for name in ("perch", "combined"):
        methods["birdnet_then_" + name] = (methods[name][0], methods["birdnet"][1])
    return score_methods(methods, labels, timed, extended=True)


def evaluate_encoders():
    from .perch import FILES, PREPROCESS, PerchEncoder

    rows, classes = load_inputs()
    encoder = PerchEncoder(classes)
    tracks, labels, features = aligned_features("field", field(), encoder)
    controls, background_labels, background_features = aligned_features(
        "controls", background(rows), encoder
    )
    birds, bird_labels, bird_features = aligned_features("birds", external(), encoder)
    records = dict(field_records())
    timed = scored_times(tracks, records.items())
    absent = [t for t in tracks if not records[t.id]["in_perch"]]
    if set(labels) & set(background_labels):
        raise ValueError("Control and field IDs overlap")
    report = {
        "scope": "Exploratory, fixed gallery. All modes use the frozen BirdNET noise mask. Intervals resample queries against the same gallery.",
        "perch": {
            "runtime": encoder.runtime,
            "model_sha256": FILES["perch_v2.onnx"][1],
            "preprocessing": PREPROCESS,
        },
        "birdnet_caches_sha256": {
            n: hashlib.sha256((OUT / f"{n}.npz").read_bytes()).hexdigest()
            for n in ("field", "controls", "birds")
        },
    }
    previous = json.loads((OUT / "report.json").read_text())
    for name, group, truth, vectors, times in [
        ("field", tracks, labels, features, timed),
        (
            "field_controls",
            tracks + controls,
            labels | background_labels,
            features | background_features,
            timed,
        ),
        ("absent_both", absent, labels, features, timed),
        ("birds", birds, bird_labels, bird_features, {}),
    ]:
        result = compare_encoders(group, truth, vectors, times)
        if name in previous:
            for key, value in previous[name]["filtered"].items():
                if key != "paired_map_change_95pct" and value != result["birdnet"][key]:
                    raise ValueError(f"BirdNET result changed on {name} for {key}")
        report[name] = result
        for method, metrics in result.items():
            if isinstance(metrics, dict):
                print(
                    name,
                    method,
                    metrics["top1"],
                    metrics["top5"],
                    round(metrics["map"], 3),
                    round(metrics["pairs"]["f1"], 3),
                    flush=True,
                )
    (OUT / "encoders.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-encoders",
        action="store_true",
        help="Check cached BirdNET windows against local Perch and combined embeddings",
    )
    args = parser.parse_args()
    with offline(), threadpool_limits(limits=1):
        if args.compare_encoders:
            evaluate_encoders()
        else:
            encode()
            evaluate()
