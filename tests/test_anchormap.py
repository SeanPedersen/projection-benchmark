"""The AnchorMap kNN repair fills rows that HNSW left incomplete with the exact neighbours."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from drbench.algorithms.anchormap import MISSING, _complete_rows

N_POINTS, N_FEATURES, K = 300, 8, 10
BROKEN_ROWS = np.array([0, 17, 299])


def exact(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    distances, indices = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
    return indices[:, 1:].astype(np.int64), distances[:, 1:].astype(np.float32)


def test_incomplete_rows_are_filled_exactly():
    x = np.random.default_rng(0).standard_normal((N_POINTS, N_FEATURES)).astype(np.float32)
    true_indices, true_distances = exact(x, K)

    def hnsw_with_gaps(points, k, *args, **kwargs):
        indices, distances = exact(points, k)
        indices[BROKEN_ROWS, -2:] = MISSING
        return indices, distances

    indices, distances = _complete_rows(hnsw_with_gaps)(x, K, 0, exact_max=0)
    np.testing.assert_array_equal(indices, true_indices)
    np.testing.assert_allclose(distances, true_distances, rtol=1e-4, atol=1e-5)
