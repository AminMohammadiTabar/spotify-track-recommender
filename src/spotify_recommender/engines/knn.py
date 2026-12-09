"""Nearest-neighbor similarity engine across multiple metric spaces."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


SUPPORTED_METRICS = ("euclidean", "cosine", "mahalanobis", "jaccard")
DEFAULT_DIMENSION_METRICS = {
    "mood": "mahalanobis",
    "genre": "cosine",
}


def default_metric(dimension: str) -> str:
    return DEFAULT_DIMENSION_METRICS.get(dimension, "euclidean")


class DimensionKNNEngine:
    """Nearest-neighbor similarity engine for an individual musical dimension."""

    def __init__(self, dimension: str, metric: str = "euclidean") -> None:
        dim = dimension.lower().strip()
        met = metric.lower().strip()
        if met not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported metric '{metric}'. Valid: {SUPPORTED_METRICS}")

        self.dimension = dim
        self.metric = met
        self.is_fitted: bool = False
        self.whitening_matrix_: np.ndarray | None = None
        self.nn_: NearestNeighbors | None = None
        self._index_vectors: np.ndarray | None = None
        self.train_track_ids_: list[str] = []

    def fit(self, X_train: np.ndarray, track_ids: Sequence[str]) -> "DimensionKNNEngine":
        """Fit the neighbor index on training vectors."""
        if len(X_train) != len(track_ids):
            raise ValueError("X_train and track_ids must have the same length.")

        self.train_track_ids_ = [str(tid) for tid in track_ids]
        X_index = np.asarray(X_train, dtype=np.float32)

        if self.metric == "mahalanobis":
            if len(X_index) == 1:
                cov = np.zeros((X_index.shape[1], X_index.shape[1]))
            else:
                cov = np.atleast_2d(np.cov(X_index, rowvar=False))
            reg_cov = cov + 1e-6 * np.eye(cov.shape[0], dtype=np.float32)

            L = np.linalg.cholesky(reg_cov)
            self.whitening_matrix_ = np.linalg.inv(L).T

        index_vectors = self._transform_vectors(X_index)
        index_metric = "euclidean" if self.metric == "mahalanobis" else self.metric
        self.nn_ = NearestNeighbors(metric=index_metric, n_jobs=-1).fit(index_vectors)
        self._index_vectors = index_vectors

        self.is_fitted = True
        return self

    def query(
        self, X_query: np.ndarray, top_k: int = 10
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Find the top-k nearest neighbors for query vectors."""
        if not self.is_fitted or self.nn_ is None:
            raise RuntimeError("Engine is not fitted. Call fit(X_train, track_ids) first.")

        X_q = self._transform_vectors(X_query)
        dists, indices = self.nn_.kneighbors(X_q, n_neighbors=top_k)

        neighbor_ids = [
            [self.train_track_ids_[idx] for idx in row_indices]
            for row_indices in indices
        ]
        return dists, neighbor_ids

    def distances_to_catalog(self, X_query: np.ndarray) -> np.ndarray:
        """Return exact distances in the same order as the fitted track IDs."""
        if self.nn_ is None or self._index_vectors is None:
            raise RuntimeError("Engine is not fitted. Call fit(X_train, track_ids) first.")
        return pairwise_distances(
            self._transform_vectors(X_query),
            self._index_vectors,
            metric=self.nn_.metric,
        )

    def _transform_vectors(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.metric == "mahalanobis":
            assert self.whitening_matrix_ is not None
            return vectors @ self.whitening_matrix_
        if self.metric == "jaccard":
            return vectors > 0.5
        return vectors

    def distance_to_similarity(self, distances: np.ndarray) -> np.ndarray:
        """Convert raw distance to normalized similarity in [0, 1]."""
        d = np.asarray(distances, dtype=np.float64)
        if self.metric == "cosine":
            return np.clip(1.0 - d, 0.0, 1.0)
        elif self.metric == "jaccard":
            return np.clip(1.0 - d, 0.0, 1.0)
        else:
            return 1.0 / (1.0 + d)
