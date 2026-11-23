"""Unit tests for KMeansRecommenderEngine."""

import numpy as np
import pytest

from spotify_recommender.engines.kmeans import KMeansRecommenderEngine


@pytest.fixture
def sample_cluster_data() -> tuple[np.ndarray, list[str]]:
    np.random.seed(42)
    # 3 distinct clusters in 2D
    c1 = np.random.randn(20, 2) + np.array([5.0, 5.0])
    c2 = np.random.randn(20, 2) + np.array([-5.0, -5.0])
    c3 = np.random.randn(20, 2) + np.array([5.0, -5.0])
    X = np.vstack([c1, c2, c3]).astype(np.float32)
    ids = [f"t_{i}" for i in range(len(X))]
    return X, ids


def test_unfitted_raises_runtime_error() -> None:
    engine = KMeansRecommenderEngine(n_clusters=3)
    with pytest.raises(RuntimeError, match="not fitted"):
        engine.query(np.array([[0.0, 0.0]]))


def test_invalid_n_clusters() -> None:
    with pytest.raises(ValueError, match="n_clusters must be >= 2"):
        KMeansRecommenderEngine(n_clusters=1)


def test_fit_and_cluster_stats(sample_cluster_data) -> None:
    X, ids = sample_cluster_data
    engine = KMeansRecommenderEngine(n_clusters=3, random_state=42).fit(X, ids)

    assert engine.is_fitted
    stats = engine.get_cluster_stats()
    assert stats["n_clusters"] == 3
    assert stats["min_cluster_size"] > 0
    assert stats["max_cluster_size"] <= len(X)
    assert stats["inertia"] > 0.0


def test_query_retrieval(sample_cluster_data) -> None:
    X, ids = sample_cluster_data
    engine = KMeansRecommenderEngine(n_clusters=3, random_state=42).fit(X, ids)

    query = np.array([[5.1, 4.9]], dtype=np.float32)  # In c1
    dists, neighbors = engine.query(query, top_k=5, n_probes=1)

    assert dists.shape == (1, 5)
    assert len(neighbors[0]) == 5
    # Distances should be sorted ascending
    assert np.all(np.diff(dists[0]) >= 0)


def test_multi_probe_query(sample_cluster_data) -> None:
    X, ids = sample_cluster_data
    engine = KMeansRecommenderEngine(n_clusters=3, random_state=42).fit(X, ids)

    query = np.array([[0.0, 0.0]], dtype=np.float32)  # In between clusters
    dists_p1, neighbors_p1 = engine.query(query, top_k=10, n_probes=1)
    dists_p2, neighbors_p2 = engine.query(query, top_k=10, n_probes=2)

    # Multi-probe searches a broader candidate pool; best distance should be <= single probe
    assert dists_p2[0, 0] <= dists_p1[0, 0] + 1e-5


def test_predict_clusters(sample_cluster_data) -> None:
    X, ids = sample_cluster_data
    engine = KMeansRecommenderEngine(n_clusters=3, random_state=42).fit(X, ids)

    preds = engine.predict_clusters(np.array([[5.0, 5.0], [-5.0, -5.0]]))
    assert len(preds) == 2
    assert preds[0] != preds[1]
