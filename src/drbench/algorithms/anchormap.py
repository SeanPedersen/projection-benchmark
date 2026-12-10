"""AnchorMap adapter (https://github.com/jacobgil/anchormap): FFT t-SNE with global terms
(landmark distance correlation, cluster-level terms) that fade out over the last fifth of the run.

Runs the CPU engine (C++/OpenMP) with its own defaults, including its own kNN (faiss, k = 90) and
the `default` preset; the GPU engine is not measured. Its schedule is 250 early-exaggeration
iterations plus 500 main ones; `budget` scales both.

Workaround for anchormap 0.1.0: above its exact-kNN size, faiss HNSW returns fewer than k + 1 hits
for some points (290 of 100k on jinaclip) and pads them with -1. AnchorMap passes those ids to
its native affinity kernel, which then corrupts the heap (`munmap_chunk(): invalid pointer`, SIGABRT).
`_complete_rows` recomputes only those rows by exact search, so the rest of the run is unchanged.
Reported upstream as jacobgil/anchormap#1; drop the patch once a release fixes it.
"""

from collections.abc import Callable
from unittest import mock

import numpy as np

from drbench.algorithms.params import scaled_epochs

ANCHORMAP_EARLY_ITERS = 250
ANCHORMAP_MAIN_ITERS = 500
ANCHORMAP_ITERATIONS = ANCHORMAP_EARLY_ITERS + ANCHORMAP_MAIN_ITERS
MISSING = -1


def exact_neighbors(x: np.ndarray, rows: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours of `x[rows]` among all of `x`, self excluded: (indices, euclidean distances)."""
    import faiss

    index = faiss.IndexFlatL2(x.shape[1])
    index.add(x)
    squared, ids = index.search(x[rows], k + 1)
    not_self = ids != rows[:, None]
    not_self[not_self.all(axis=1), -1] = False  # self beyond k + 1 (duplicates): drop the farthest
    return (ids[not_self].reshape(len(rows), k).astype(np.int64),
            np.sqrt(np.maximum(squared[not_self].reshape(len(rows), k), 0)).astype(np.float32))


def _complete_rows(knn: Callable) -> Callable:
    """Wrap anchormap's `knn(x, k, ...)` so rows with missing neighbours are filled exactly."""
    def complete_knn(x, k, *args, **kwargs):
        indices, distances = knn(x, k, *args, **kwargs)
        incomplete = np.flatnonzero((indices == MISSING).any(axis=1))
        if len(incomplete):
            points = np.ascontiguousarray(x, dtype=np.float32)
            indices[incomplete], distances[incomplete] = exact_neighbors(points, incomplete, k)
        return indices, distances
    return complete_knn


def anchormap(X: np.ndarray, seed: int, n_threads: int, budget: float) -> np.ndarray:
    import anchormap._cpu as engine
    from anchormap import AnchorMap

    model = AnchorMap(device="cpu", n_jobs=n_threads, random_state=seed,
                      early_iters=scaled_epochs(ANCHORMAP_EARLY_ITERS, budget),
                      n_iter=scaled_epochs(ANCHORMAP_MAIN_ITERS, budget))
    with mock.patch.object(engine, "knn", _complete_rows(engine.knn)):
        return model.fit_transform(X)
