"""Unit tests for DimensionKNNEngine."""

import numpy as np
import pytest

from spotify_recommender.knn_engine import DimensionKNNEngine


@pytest.fixture
def sample_train_data() -> tuple[np.ndarray, list[str]]:
    np.random.seed(42)
    X = np.array([
        [1.0, 0.5, 0.2],
        [0.9, 0.6, 0.1],
        [-1.0, -0.8, -0.5],
        [-0.8, -0.7, -0.4],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    ids = ["id_pos1", "id_pos2", "id_neg1", "id_neg2", "id_zero"]
    return X, ids


def test_unfitted_raises_runtime_error() -> None:
    engine = DimensionKNNEngine("mood", "euclidean")
    with pytest.raises(RuntimeError, match="not fitted"):
        engine.query(np.array([[1.0, 0.5, 0.2]]))


def test_invalid_metric_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported metric"):
        DimensionKNNEngine("mood", "manhattan_invalid")


def test_euclidean_knn(sample_train_data) -> None:
    X_train, track_ids = sample_train_data
    engine = DimensionKNNEngine("mood", "euclidean").fit(X_train, track_ids)

    query = np.array([[0.95, 0.55, 0.15]], dtype=np.float32)
    dists, neighbors = engine.query(query, top_k=2)

    assert dists.shape == (1, 2)
    assert len(neighbors[0]) == 2
    # Should be closest to id_pos1 and id_pos2
    assert set(neighbors[0]) == {"id_pos1", "id_pos2"}

    sims = engine.distance_to_similarity(dists)
    assert np.all((sims >= 0.0) & (sims <= 1.0))
    # Closest should have higher similarity
    assert sims[0, 0] >= sims[0, 1]


def test_cosine_knn(sample_train_data) -> None:
    X_train, track_ids = sample_train_data
    engine = DimensionKNNEngine("mood", "cosine").fit(X_train, track_ids)

    query = np.array([[2.0, 1.0, 0.4]], dtype=np.float32)  # Same direction as id_pos1
    dists, neighbors = engine.query(query, top_k=1)

    assert neighbors[0][0] == "id_pos1"
    sims = engine.distance_to_similarity(dists)
    assert np.isclose(sims[0, 0], 1.0, atol=1e-3)


def test_mahalanobis_knn(sample_train_data) -> None:
    X_train, track_ids = sample_train_data
    engine = DimensionKNNEngine("mood", "mahalanobis").fit(X_train, track_ids)

    assert engine.whitening_matrix_ is not None
    query = np.array([[1.0, 0.5, 0.2]], dtype=np.float32)
    dists, neighbors = engine.query(query, top_k=2)

    assert neighbors[0][0] == "id_pos1"
    assert np.isclose(dists[0, 0], 0.0, atol=1e-3)


def test_jaccard_knn() -> None:
    X_bin = np.array([
        [1, 1, 0, 0],  # id1
        [1, 0, 1, 0],  # id2
        [0, 0, 1, 1],  # id3
    ], dtype=np.float32)
    track_ids = ["t1", "t2", "t3"]

    engine = DimensionKNNEngine("genre", "jaccard").fit(X_bin, track_ids)
    query = np.array([[1, 1, 0, 0]], dtype=np.float32)  # Identical to t1
    dists, neighbors = engine.query(query, top_k=2)

    assert neighbors[0][0] == "t1"
    assert np.isclose(dists[0, 0], 0.0, atol=1e-5)
    sims = engine.distance_to_similarity(dists)
    assert np.isclose(sims[0, 0], 1.0, atol=1e-5)
