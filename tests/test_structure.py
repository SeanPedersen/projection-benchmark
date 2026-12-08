"""Orphans and stranded groups on neighbour lists built by hand."""

import numpy as np

from drbench.metrics.structure import MAP_NEIGHBORS, TRUE_NEIGHBORS, structure_scores

GROUP_SIZES = (10, 3, 2, 1)
# Different fillers for the two lists, so that padding never counts as a link.
MAP_FILLER, TRUE_FILLER = -1, -2


def group_neighbors(width: int, filler: int) -> np.ndarray:
    """Each point lists the other members of its group, padded with `filler`."""
    rows, start = [], 0
    for size in GROUP_SIZES:
        members = range(start, start + size)
        for i in members:
            others = [j for j in members if j != i][:width]
            rows.append(others + [filler] * (width - len(others)))
        start += size
    return np.array(rows)


def test_small_groups_are_stranded_and_only_the_lone_point_is_an_orphan():
    scores = structure_scores(group_neighbors(MAP_NEIGHBORS, MAP_FILLER),
                              group_neighbors(TRUE_NEIGHBORS, TRUE_FILLER))
    n_points = sum(GROUP_SIZES)
    assert scores["orphans"] == 1 / n_points
    assert scores["stranded"] == sum(GROUP_SIZES[1:]) / n_points


def test_an_orphan_that_others_link_to_is_not_stranded():
    # A chain: every point links to its successor, except the last one, which others still reach.
    n_points = 6
    successor = (np.arange(n_points) + 1) % n_points
    map_knn = np.repeat(successor[:, None], MAP_NEIGHBORS, axis=1)
    true_knn = np.repeat(successor[:, None], TRUE_NEIGHBORS, axis=1)
    true_knn[-1] = TRUE_FILLER
    assert structure_scores(map_knn, true_knn) == {"orphans": 1 / n_points, "stranded": 0.0}
