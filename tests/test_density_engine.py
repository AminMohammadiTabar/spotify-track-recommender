"""Unit tests for DensityClusteringEngine."""

import numpy as np
import pytest

from spotify_recommender.engines.density import DensityClusteringEngine


@pytest.fixture
def sample_density_data() -> tuple[np.ndarray, list[str]]:
    np.random.seed(42)
    # Dense cluster 1
    c1 = np.random.randn(25, 2) * 0.2 + np.array([2.0, 2.0])
    # Dense cluster 2
    c2 = np.random.randn(25, 2) * 0.2 + np.array([-2.0, -2.0])
    # Sparse noise points
    noise = np.array([
        [10.0, 10.0],
        [-10.0, 10.0],
        [10.0, -10.0],
    ])
    X = np.vstack([c1, c2, noise]).astype(np.float32)
    ids = [f"t_{i}" for i in range(len(X))]
    return X, ids


def test_invalid_algorithm_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported density algorithm"):
        DensityClusteringEngine(algorithm="optics_invalid")


def test_unfitted_raises() -> None:
    engine = DensityClusteringEngine()
    with pytest.raises(RuntimeError, match="not fitted"):
        engine.query(np.array([[0.0, 0.0]]))


def test_dbscan_clustering(sample_density_data) -> None:
    X, ids = sample_density_data
    engine = DensityClusteringEngine(algorithm="dbscan", eps=0.8, min_samples=5)
    engine.fit(X, ids)

    assert engine.is_fitted
    stats = engine.get_cluster_stats()
    assert stats["n_clusters"] >= 2
    assert stats["noise_count"] >= 1  # Outlier points should be detected as noise


def test_hdbscan_clustering(sample_density_data) -> None:
    X, ids = sample_density_data
    engine = DensityClusteringEngine(algorithm="hdbscan", min_cluster_size=10, min_samples=5)
    engine.fit(X, ids)

    assert engine.is_fitted
    stats = engine.get_cluster_stats()
    assert stats["n_clusters"] >= 1


def test_query_and_noise_fallback(sample_density_data) -> None:
    X, ids = sample_density_data
    engine = DensityClusteringEngine(algorithm="dbscan", eps=0.8, min_samples=5)
    engine.fit(X, ids)

    # Query 1: Inside dense cluster 1
    q1 = np.array([[2.05, 1.95]], dtype=np.float32)
    # Query 2: Far out near an outlier
    q2 = np.array([[10.1, 9.9]], dtype=np.float32)

    X_query = np.vstack([q1, q2])
    dists, rec_ids, fallbacks = engine.query(X_query, top_k=5)

    assert dists.shape == (2, 5)
    assert len(rec_ids[0]) == 5
    assert len(rec_ids[1]) == 5
    # q2 should trigger noise fallback
    assert fallbacks[1] is True
