"""The cached reference round-trips and is extended in place when new parts are configured."""

from dataclasses import replace

import numpy as np

from drbench.config import MetricsConfig
from drbench.metrics import METRICS_VERSION, anchor_rows, evaluate, load_reference, reference_for

CONFIG = MetricsConfig(k_local=(5,), color_clusters=3, recall_k=5, n_random_pairs=500,
                       n_triplets=800, chunk_rows=64)


def test_reference_round_trip_and_extension(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 8))
    path = tmp_path / "reference.npz"
    built = reference_for(X, path, CONFIG)

    # A reference cached before triplets existed gets them added on load.
    np.savez(path, **{k: v for k, v in np.load(path).items() if not k.startswith("triplet_")})
    loaded, extended = load_reference(path, X, CONFIG)
    assert extended
    np.testing.assert_array_equal(loaded.triplets.first_closer, built.triplets.first_closer)

    reference_for(X, path, CONFIG)
    _, extended = load_reference(path, X, CONFIG)
    assert not extended

    scores = evaluate(X, X[:, :2], loaded, CONFIG)
    assert scores["metrics_version"] == METRICS_VERSION
    assert scores["global"] == scores["pair_rho"]
    assert 0.0 <= scores["triplet_acc"] <= 1.0


ANCHORED = replace(CONFIG, anchor_rows=50, anchors_above_n=100)


def test_anchor_rule_applies_only_above_threshold():
    assert anchor_rows(100, ANCHORED) is None
    assert len(anchor_rows(101, ANCHORED)) == 50
    assert anchor_rows(101, CONFIG) is None
    assert anchor_rows(40, replace(ANCHORED, anchors_above_n=0)) is None


def test_anchor_only_knn_cache_is_rebuilt_for_all_points(tmp_path):
    X = np.random.default_rng(1).standard_normal((200, 8))
    path = tmp_path / "reference.npz"
    full = reference_for(X, path, ANCHORED)
    assert len(full.knn) == len(X)

    rows = anchor_rows(len(X), ANCHORED)
    np.savez(path, **dict(np.load(path)) | {"knn": full.knn[rows], "knn_rows": rows})
    reloaded, extended = load_reference(path, X, ANCHORED)
    assert extended
    np.testing.assert_array_equal(reloaded.knn, full.knn)


def test_adjacency_uses_exact_map_ranks_for_the_selected_input_neighbors(tmp_path):
    X = np.random.default_rng(2).standard_normal((200, 8))
    Y = X[:, :2]
    reference = reference_for(X, tmp_path / "reference.npz", ANCHORED)
    scores = evaluate(X, Y, reference, ANCHORED)

    anchors = anchor_rows(len(X), ANCHORED)
    input_distances = np.linalg.norm(X[anchors, None] - X[None, :], axis=2)
    map_distances = np.linalg.norm(Y[anchors, None] - Y[None, :], axis=2)
    query_rows = np.arange(len(anchors))
    input_distances[query_rows, anchors] = np.inf
    map_distances[query_rows, anchors] = np.inf
    input_order = input_distances.argsort(axis=1)
    map_order = map_distances.argsort(axis=1)

    for k in (1, 5, 10):
        expected = (input_order[:, k - 1, None] == map_order[:, :2 * k]).any(axis=1).mean()
        assert scores[f"nn{k}"] == expected
