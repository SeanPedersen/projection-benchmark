"""Visibly misplaced points: orphans, and small groups cut off from the rest of the map.

A link i → j exists when j is among the nearest map neighbours of i and also among its true
neighbours. Both scores are shares of all points, so lower is better. Average trustworthiness
hides them.
"""

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

MAP_NEIGHBORS = 5
TRUE_NEIGHBORS = 15
MAX_ISLAND_POINTS = 4

DEFINITION = (
    f"**orphans** = share of points none of whose {MAP_NEIGHBORS} nearest map neighbours is among "
    f"their {TRUE_NEIGHBORS} true neighbours; **stranded** = share of points in a group of at most "
    f"{MAX_ISLAND_POINTS} that has no such link to the rest of the map. Lower is better. Neither is "
    "part of local or combined; lance optimises against both directly."
)


def component_sizes(neighbors: np.ndarray, linked: np.ndarray) -> np.ndarray:
    """Per point, the size of its component in the undirected graph of linked neighbours."""
    n_points = len(neighbors)
    sources, columns = np.nonzero(linked)
    graph = csr_array(
        (np.ones(len(sources), dtype=bool), (sources, neighbors[sources, columns])),
        shape=(n_points, n_points),
    )
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels)[labels]


def structure_scores(map_knn: np.ndarray, true_knn: np.ndarray) -> dict[str, float]:
    """`map_knn[i]` and `true_knn[i]` are the neighbours of point i, nearest first, for all points."""
    nearest = map_knn[:, :MAP_NEIGHBORS]
    linked = (nearest[:, :, None] == true_knn[:, None, :TRUE_NEIGHBORS]).any(axis=2)
    return {
        "orphans": float((~linked.any(axis=1)).mean()),
        "stranded": float((component_sizes(nearest, linked) <= MAX_ISLAND_POINTS).mean()),
    }
