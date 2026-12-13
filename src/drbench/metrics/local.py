"""Local neighbourhood scores computed from exact neighbour ranks (see `neighbors.py`).

- trustworthiness(k): penalises 2D neighbours that were far apart originally (false neighbours).
- continuity(k): penalises original neighbours pushed apart in 2D (torn neighbourhoods).
- recall(k): share of the k nearest 2D neighbours that are among the k nearest originally.
"""

import numpy as np

ADJACENCY_RANK_FACTOR = 2
ADJACENCY_FIELDS = {f"nn{k}": k for k in (1, 5, 10)}
ADJACENCY_DEFINITION = (
    "NNk is the share of points whose k-th nearest input-space neighbour "
    f"ranks among the {ADJACENCY_RANK_FACTOR}k nearest map neighbours."
)


def rank_penalty_score(ranks: np.ndarray, k: int, n_points: int | None = None) -> float:
    """1 - normalised sum of rank excess over k (Venna & Kaski); `ranks` are in the *other* space.

    `ranks` may cover only a sample of anchor points; then this is an unbiased estimate of the
    full-data score, with the normalisation taken from the full dataset size `n_points`.
    """
    n_anchors = len(ranks)
    n = n_anchors if n_points is None else n_points
    excess = np.maximum(ranks[:, :k] - k, 0).sum()
    return float(1.0 - 2.0 / (n_anchors * k * (2.0 * n - 3.0 * k - 1.0)) * excess)


def trustworthiness(ranks_hd_of_ld_neighbors: np.ndarray, k: int, n_points: int | None = None) -> float:
    return rank_penalty_score(ranks_hd_of_ld_neighbors, k, n_points)


def continuity(ranks_ld_of_hd_neighbors: np.ndarray, k: int, n_points: int | None = None) -> float:
    return rank_penalty_score(ranks_ld_of_hd_neighbors, k, n_points)


def knn_recall(ranks_hd_of_ld_neighbors: np.ndarray, k: int) -> float:
    return float((ranks_hd_of_ld_neighbors[:, :k] <= k).mean())


def adjacency_scores(ranks_ld_of_hd_neighbors: np.ndarray) -> dict[str, float]:
    """Fraction within the map rank cutoff for each selected input neighbour."""
    return {
        field: float((ranks_ld_of_hd_neighbors[:, k - 1] <= ADJACENCY_RANK_FACTOR * k).mean())
        for field, k in ADJACENCY_FIELDS.items()
    }
