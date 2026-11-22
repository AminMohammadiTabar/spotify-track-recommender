"""KNN and Distance Metric engines for music similarity dimensions.

Provides unified indexing and neighbor retrieval across multiple metric
spaces (Euclidean, Cosine, Mahalanobis, and Jaccard) with zero data leakage.

For Mahalanobis distance, covariance is learned strictly on the training set
and applied via regularized Cholesky whitening:
    d_M(u, v) = ||(u - v) * (L^-1)^T||_2
This guarantees exact mathematical equivalence, numerical stability,
and rapid inference.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


SUPPORTED_METRICS = ("euclidean", "cosine", "mahalanobis", "jaccard")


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
        self.train_track_ids_: list[str] = []

    def fit(self, X_train: np.ndarray, track_ids: Sequence[str]) -> "DimensionKNNEngine":
        """Fit the neighbor index on training vectors.

        Parameters
        ----------
        X_train : np.ndarray
            Matrix of shape (n_samples, n_features) from DimensionPreprocessor.
        track_ids : Sequence[str]
            Corresponding track IDs for each row in X_train.

        Returns
        -------
        DimensionKNNEngine
            Fitted engine.
        """
        if len(X_train) != len(track_ids):
            raise ValueError("X_train and track_ids must have the same length.")

        self.train_track_ids_ = [str(tid) for tid in track_ids]
        X_index = np.asarray(X_train, dtype=np.float32)

        if self.metric == "mahalanobis":
            # Learn covariance strictly from training features with mild regularization
            cov = np.cov(X_index, rowvar=False)
            if cov.ndim == 0:
                cov = np.array([[cov]])
            reg_cov = cov + 1e-6 * np.eye(cov.shape[0], dtype=np.float32)

            # Cholesky factor L: reg_cov = L @ L.T
            L = np.linalg.cholesky(reg_cov)
            # Whitening matrix W = (L^-1)^T
            self.whitening_matrix_ = np.linalg.inv(L).T

            # Whitened features: Euclidean distance on X_whitened == Mahalanobis
            X_index = X_index @ self.whitening_matrix_
            self.nn_ = NearestNeighbors(metric="euclidean", n_jobs=-1).fit(X_index)

        elif self.metric == "cosine":
            self.nn_ = NearestNeighbors(metric="cosine", n_jobs=-1).fit(X_index)

        elif self.metric == "jaccard":
            # Jaccard operates on boolean multi-hot vectors
            X_bool = X_index > 0.5
            self.nn_ = NearestNeighbors(metric="jaccard", n_jobs=-1).fit(X_bool)

        else:  # euclidean
            self.nn_ = NearestNeighbors(metric="euclidean", n_jobs=-1).fit(X_index)

        self.is_fitted = True
        return self

    def query(
        self, X_query: np.ndarray, top_k: int = 10
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Find the top-k nearest neighbors for query vectors.

        Parameters
        ----------
        X_query : np.ndarray
            Query feature matrix of shape (n_queries, n_features).
        top_k : int
            Number of nearest neighbors to retrieve.

        Returns
        -------
        distances : np.ndarray
            Distances of shape (n_queries, top_k).
        neighbor_ids : list[list[str]]
            Retrieved track IDs for each query.
        """
        if not self.is_fitted or self.nn_ is None:
            raise RuntimeError("Engine is not fitted. Call fit(X_train, track_ids) first.")

        X_q = np.asarray(X_query, dtype=np.float32)

        if self.metric == "mahalanobis":
            assert self.whitening_matrix_ is not None
            X_q = X_q @ self.whitening_matrix_
        elif self.metric == "jaccard":
            X_q = X_q > 0.5

        dists, indices = self.nn_.kneighbors(X_q, n_neighbors=top_k)

        neighbor_ids = [
            [self.train_track_ids_[idx] for idx in row_indices]
            for row_indices in indices
        ]
        return dists, neighbor_ids

    def distance_to_similarity(self, distances: np.ndarray) -> np.ndarray:
        """Convert raw distance to normalized similarity in [0, 1].

        Formulas:
        - Cosine: 1.0 - distance (or clamped to [0, 1])
        - Jaccard: 1.0 - distance (exact Jaccard index)
        - Euclidean / Mahalanobis: 1.0 / (1.0 + distance)
        """
        d = np.asarray(distances, dtype=np.float64)
        if self.metric == "cosine":
            # Cosine distance in sklearn is 1 - cos(theta)
            return np.clip(1.0 - d, 0.0, 1.0)
        elif self.metric == "jaccard":
            # Jaccard distance in sklearn is 1 - |A inter B| / |A union B|
            return np.clip(1.0 - d, 0.0, 1.0)
        else:
            # Rational decay for unbounded distances
            return 1.0 / (1.0 + d)
