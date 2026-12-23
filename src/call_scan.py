"""Choose a representative four-second segment using unlabeled cross-session evidence."""

from dataclasses import replace

import numpy as np

from .call_search import recording_clips
from .open_set import unit_vectors


def perch_vectors(encoder, samples, track):
    """Require identical PCM and window order for the two encoders."""
    clips, fingerprints = recording_clips(samples)
    if fingerprints != track.fingerprints or len(clips) != len(track.vectors):
        raise ValueError("Perch input differs from the BirdNET windows")
    parts = []
    for i in range(0, len(clips), 8):
        batch = clips[i : i + 8]
        values = np.asarray(encoder.encode(batch)[1])
        if (
            values.ndim != 2
            or len(values) != len(batch)
            or not values.shape[1]
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid Perch embeddings")
        parts.append(values)
    return unit_vectors(np.concatenate(parts))


def scan_features(track, perch, representation):
    """Change only the similarity features. Keep the original noise mask and timestamps."""
    if representation == "birdnet":
        return track
    if representation not in ("perch", "combined") or perch is None:
        raise ValueError("Expected Perch features and a valid scan representation")
    if perch.ndim != 2 or len(perch) != len(track.vectors) or not np.isfinite(perch).all():
        raise ValueError("Invalid or misaligned scan embeddings")
    # Both inputs have unit rows. Combined cosine gives equal weight to each encoder.
    vectors = (
        perch
        if representation == "perch"
        else unit_vectors(np.column_stack((track.vectors, perch)))
    )
    return replace(track, vectors=vectors)


def unique_recordings(tracks):
    """Keep the first file with a given path or copied non-silent window."""
    paths, hashes, duplicates = {}, {}, {}
    unique = []
    seen = set()
    for track in tracks:
        if track.id in seen:
            raise ValueError("Duplicate track ID")
        seen.add(track.id)
        fingerprints = [h for h in track.fingerprints if h is not None]
        previous = paths.get(track.path)
        if previous is None:
            previous = next((hashes[h] for h in fingerprints if h in hashes), None)
        if previous is not None:
            duplicates[track.id] = previous
            continue
        if track.path is not None:
            paths[track.path] = track.id
        hashes.update(dict.fromkeys(fingerprints, track.id))
        unique.append(track)
    return unique, duplicates


def recurring_windows(tracks, *, mask_noise=True):
    """Return the best supported window per unique recording, or abstain.

    Each independent session contributes its best match to each query window.
    Contrast the closest three sessions against the median to discount sounds
    common across the entire batch. With few peers only use mean similarity.
    """
    selected = {}
    active = []
    for track in tracks:
        valid = np.array([h is not None for h in track.fingerprints], dtype=bool)
        if len(track.vectors) != len(valid) or not np.isfinite(track.vectors).all():
            raise ValueError("Invalid window embeddings")
        if mask_noise and track.eligible is not None:
            if track.eligible.shape != valid.shape:
                raise ValueError("Invalid noise mask")
            valid &= track.eligible
        if valid.any():
            group = ("session", track.group) if track.group is not None else ("file", track.id)
            active.append((track.id, np.flatnonzero(valid), group, track.vectors[valid]))
    for key, indices, group, vectors in active:
        best = {}
        for _, _, other_group, other in active:
            if group == other_group:
                continue
            scores = (vectors @ other.T).max(axis=1)
            best[other_group] = np.maximum(best.get(other_group, -np.inf), scores)
        if not best:
            continue
        neighbors = np.sort(np.stack(list(best.values())), axis=0)
        support = neighbors[-3:].mean(axis=0)
        if len(best) > 3:
            support -= np.median(neighbors, axis=0)
        selected[key] = int(indices[support.argmax()])
    return selected
