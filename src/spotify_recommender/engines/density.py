"""Density-based clustering engines (DBSCAN and HDBSCAN) for music similarity.

Provides density-based partitioning, noise detection, and candidate retrieval
with graceful fallback handling for out-of-sample noise queries.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


SUPPORTED_DENSITY_ALGORITHMS = ("dbscan", "hdbscan")


class DensityClusteringEngine:
    """Density-based clustering engine for candidate generation and outlier analysis."""

    def __init__(
        self,
        algorithm: str = "dbscan",
        eps: float = 1.2,
        min_samples: int = 10,
        min_cluster_size: int = 50,
        random_state: int = 42,
    ) -> None:
        algo = algorithm.lower().strip()
        if algo not in SUPPORTED_DENSITY_ALGORITHMS:
            raise ValueError(
                f"Unsupported density algorithm '{algorithm}'. Valid: {SUPPORTED_DENSITY_ALGORITHMS}"
            )

        self.algorithm = algo
        self.eps = eps
        self.min_samples = min_samples
        self.min_cluster_size = min_cluster_size
        self.random_state = random_state

        self.is_fitted: bool = False
        self.model_: DBSCAN | HDBSCAN | None = None
        self.labels_: np.ndarray | None = None
        self.train_track_ids_: list[str] = []
        self.train_features_: np.ndarray | None = None
        self.cluster_track_indices_: dict[int, np.ndarray] = {}
        self.cluster_sizes_: dict[int, int] = {}
        self.n_clusters_: int = 0
        self.noise_count_: int = 0
        self.noise_ratio_: float = 0.0

        # Nearest neighbor index on core/train samples for query projection
        self.nn_projector_: NearestNeighbors | None = None

    def fit(
        self, X_train: np.ndarray, track_ids: Sequence[str]
    ) -> "DensityClusteringEngine":
        """Fit density clustering on training feature matrix."""
        if len(X_train) != len(track_ids):
            raise ValueError("X_train and track_ids must have the same length.")

        self.train_track_ids_ = [str(tid) for tid in track_ids]
        self.train_features_ = np.asarray(X_train, dtype=np.float32)

        if self.algorithm == "dbscan":
            self.model_ = DBSCAN(
                eps=self.eps,
                min_samples=self.min_samples,
                n_jobs=-1,
            )
        else:  # hdbscan
            self.model_ = HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                n_jobs=-1,
            )

        self.labels_ = self.model_.fit_predict(self.train_features_)

        # Build cluster index mappings (excluding noise label -1)
        clusters: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(self.labels_):
            if lbl != -1:
                clusters[int(lbl)].append(idx)

        self.cluster_track_indices_ = {
            cid: np.array(indices, dtype=np.int32)
            for cid, indices in clusters.items()
        }
        self.cluster_sizes_ = {
            cid: len(indices) for cid, indices in self.cluster_track_indices_.items()
        }

        self.n_clusters_ = len(self.cluster_track_indices_)
        self.noise_count_ = int(np.sum(self.labels_ == -1))
        self.noise_ratio_ = float(self.noise_count_ / len(self.labels_))

        # Train a 1-NN index for projecting out-of-sample queries to nearest catalog track
        self.nn_projector_ = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(
            self.train_features_
        )

        self.is_fitted = True
        return self

    def query(
        self,
        X_query: np.ndarray,
        top_k: int = 10,
        ranking_metric: str = "euclidean",
    ) -> tuple[np.ndarray, list[list[str]], list[bool]]:
        """Retrieve recommendations using density-cluster candidate pool.

        Parameters
        ----------
        X_query : np.ndarray
            Query feature matrix of shape (n_queries, n_features).
        top_k : int
            Number of neighbors to retrieve.
        ranking_metric : str
            Distance metric for within-cluster ranking.

        Returns
        -------
        distances : np.ndarray
            Top-k distances.
        neighbor_ids : list[list[str]]
            Retrieved track IDs.
        is_noise_fallback : list[bool]
            True if query projected to noise and required global catalog fallback.
        """
        self._check_fitted()
        assert self.train_features_ is not None
        assert self.labels_ is not None
        assert self.nn_projector_ is not None

        X_q = np.asarray(X_query, dtype=np.float32)

        # Find nearest catalog sample for each query to infer cluster membership
        _, nearest_idx = self.nn_projector_.kneighbors(X_q, n_neighbors=1)

        result_dists: list[np.ndarray] = []
        result_ids: list[list[str]] = []
        noise_fallbacks: list[bool] = []

        for i in range(len(X_q)):
            q_vec = X_q[i : i + 1]
            catalog_idx = int(nearest_idx[i, 0])
            assigned_cluster = int(self.labels_[catalog_idx])

            # Check if assigned cluster is noise (-1) or too small
            is_noise = assigned_cluster == -1
            candidate_indices = self.cluster_track_indices_.get(
                assigned_cluster, np.array([], dtype=np.int32)
            )

            if is_noise or len(candidate_indices) < top_k:
                # Fallback to entire catalog
                noise_fallbacks.append(True)
                candidate_indices = np.arange(len(self.train_track_ids_), dtype=np.int32)
            else:
                noise_fallbacks.append(False)

            candidate_features = self.train_features_[candidate_indices]
            cand_dists = pairwise_distances(
                q_vec, candidate_features, metric=ranking_metric
            )[0]

            actual_k = min(top_k, len(cand_dists))
            top_cand_sub_indices = np.argsort(cand_dists)[:actual_k]

            chosen_dists = cand_dists[top_cand_sub_indices]
            chosen_global_indices = candidate_indices[top_cand_sub_indices]
            chosen_ids = [self.train_track_ids_[idx] for idx in chosen_global_indices]

            result_dists.append(chosen_dists)
            result_ids.append(chosen_ids)

        return (
            np.array(result_dists, dtype=np.float64),
            result_ids,
            noise_fallbacks,
        )

    def get_cluster_stats(self) -> dict[str, Any]:
        """Return summary statistics of density clusters and noise."""
        self._check_fitted()
        sizes = list(self.cluster_sizes_.values()) if self.cluster_sizes_ else [0]
        total_samples = len(self.train_track_ids_)

        largest_cluster_size = int(np.max(sizes)) if sizes else 0
        largest_cluster_share = float(largest_cluster_size / max(1, total_samples)) * 100.0

        return {
            "algorithm": self.algorithm,
            "n_clusters": self.n_clusters_,
            "noise_count": self.noise_count_,
            "noise_ratio_pct": self.noise_ratio_ * 100.0,
            "min_cluster_size": int(np.min(sizes)) if sizes else 0,
            "median_cluster_size": float(np.median(sizes)) if sizes else 0.0,
            "max_cluster_size": largest_cluster_size,
            "largest_cluster_share_pct": largest_cluster_share,
            "size_ratio_max_min": float(largest_cluster_size / max(1, np.min(sizes))) if sizes else 0.0,
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("DensityClusteringEngine is not fitted. Call fit() first.")
