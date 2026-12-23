"""Group recurrent calls using acoustic distance and overlap in the local neighborhood."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .open_set import unit_vectors


def shared_clusters(
    embeddings,
    sessions,
    *,
    neighbors=3,
    weight=0.5,
    method="complete",
    cutoff=0.5,
    session_votes=False,
):
    """Return review groups or -1. Inputs contain no species labels or predictions.

    Each window sets its radius from the best matches in distinct other sessions.
    Within that radius, windows with overlapping neighborhoods reinforce each other.
    Complete linkage keeps a single intermediate call from connecting unrelated groups.
    """
    x = np.asarray(embeddings)
    groups = np.asarray(sessions)
    if (
        x.ndim != 2
        or groups.shape != (len(x),)
        or not np.isfinite(x).all()
        or neighbors < 1
        or not 0 <= weight <= 1
        or not 0 < cutoff < 1
        or method not in {"average", "complete"}
    ):
        raise ValueError("Invalid acoustic input or clustering settings")
    labels = np.full(len(x), -1, dtype=int)
    valid = np.linalg.norm(x, axis=1) > 1e-8
    groups = groups[valid]
    unique = np.unique(groups)
    if len(unique) <= neighbors:
        return labels

    vectors = unit_vectors(x[valid])
    similarity = np.clip(vectors @ vectors.T, -1, 1)
    best = np.column_stack([similarity[:, groups == group].max(1) for group in unique])
    same = groups[:, None] == unique[None, :]
    best[same] = -np.inf
    radius = np.partition(best, -neighbors, axis=1)[:, -neighbors, None]
    # Include self and all ties, using either one vote per window or per session.
    membership = (best >= radius) | same if session_votes else similarity >= radius
    # In a small or tied batch every window can have the same neighbors.
    # In that case overlap supplies no evidence beyond the acoustic match.
    distance = 1 - similarity
    if not np.all(membership == membership[0]):
        profile = unit_vectors(membership)
        distance = (1 - weight) * distance + weight * (1 - profile @ profile.T)
    tree = linkage(distance[np.triu_indices(len(vectors), 1)].clip(0), method=method)
    assigned = fcluster(tree, cutoff, criterion="distance")
    for cluster in np.unique(assigned):
        members = assigned == cluster
        if len(np.unique(groups[members])) < 2:
            assigned[members] = -1
    labels[valid] = assigned
    return labels
