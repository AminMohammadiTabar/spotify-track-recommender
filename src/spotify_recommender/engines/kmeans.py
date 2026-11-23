"""Two-stage K-Means clustering and candidate retrieval engine.

Implements candidate generation (coarse filtering) followed by fine-grained
neighbor ranking within the nearest cluster(s).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


class KMeansRecommenderEngine:
    """Clustering engine for candidate pruning and two-stage recommendation."""

    def __init__(
        self,
        dimension: str = "all",
        n_clusters: int = 50,
        n_init: int = 5,
        random_state: int = 42,
    ) -> None:
        if n_clusters < 2:
            raise ValueError(f"n_clusters must be >= 2, got {n_clusters}")

        self.dimension = dimension.lower().strip()
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state

        self.is_fitted: bool = False
        self.kmeans_: KMeans | None = None
        self.train_track_ids_: list[str] = []
        self.train_features_: np.ndarray | None = None
        self.cluster_track_indices_: dict[int, np.ndarray] = {}
        self.cluster_sizes_: dict[int, int] = {}
        self.inertia_: float = 0.0

    def fit(
        self, X_train: np.ndarray, track_ids: Sequence[str]
    ) -> "KMeansRecommenderEngine":
        """Fit K-Means clustering on the training feature matrix."""
        if len(X_train) != len(track_ids):
            raise ValueError("X_train and track_ids must have the same length.")

        self.train_track_ids_ = [str(tid) for tid in track_ids]
        self.train_features_ = np.asarray(X_train, dtype=np.float32)

        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        labels = self.kmeans_.fit_predict(self.train_features_)
        self.inertia_ = float(self.kmeans_.inertia_)

        # Group indices by cluster
        clusters: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            clusters[int(lbl)].append(idx)

        self.cluster_track_indices_ = {
            cid: np.array(indices, dtype=np.int32)
            for cid, indices in clusters.items()
        }
        self.cluster_sizes_ = {
            cid: len(indices) for cid, indices in self.cluster_track_indices_.items()
        }

        self.is_fitted = True
        return self

    def predict_clusters(self, X_query: np.ndarray) -> np.ndarray:
        """Predict the primary cluster ID for query vectors."""
        self._check_fitted()
        assert self.kmeans_ is not None
        return self.kmeans_.predict(np.asarray(X_query, dtype=np.float32))

    def query(
        self,
        X_query: np.ndarray,
        top_k: int = 10,
        n_probes: int = 1,
        ranking_metric: str = "euclidean",
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Perform two-stage retrieval: cluster pruning followed by ranking.

        Parameters
        ----------
        X_query : np.ndarray
            Query feature matrix of shape (n_queries, n_features).
        top_k : int
            Number of recommendations to retrieve.
        n_probes : int
            Number of nearest cluster centroids to inspect (1 = single cluster,
            >1 = multi-cluster search to mitigate boundary effects).
        ranking_metric : str
            Distance metric for within-cluster ranking ('euclidean' or 'cosine').

        Returns
        -------
        distances : np.ndarray
            Distances of shape (n_queries, top_k).
        neighbor_ids : list[list[str]]
            Retrieved track IDs for each query.
        """
        self._check_fitted()
        assert self.kmeans_ is not None
        assert self.train_features_ is not None

        X_q = np.asarray(X_query, dtype=np.float32)
        centroids = self.kmeans_.cluster_centers_

        # Distances from each query to all centroids: shape (n_queries, n_clusters)
        centroid_dists = pairwise_distances(X_q, centroids, metric="euclidean")

        result_dists: list[np.ndarray] = []
        result_ids: list[list[str]] = []

        for i in range(len(X_q)):
            q_vec = X_q[i : i + 1]

            # Find top n_probes nearest clusters
            sorted_clusters = np.argsort(centroid_dists[i])[:n_probes]

            # Gather candidate indices from probed clusters
            candidate_indices_list = [
                self.cluster_track_indices_.get(int(cid), np.array([], dtype=np.int32))
                for cid in sorted_clusters
            ]
            candidate_indices = np.concatenate(candidate_indices_list)

            if len(candidate_indices) == 0:
                # Fallback to entire dataset if probe clusters empty (unlikely)
                candidate_indices = np.arange(len(self.train_track_ids_), dtype=np.int32)

            candidate_features = self.train_features_[candidate_indices]

            # Fine-grained ranking within candidates
            cand_dists = pairwise_distances(
                q_vec, candidate_features, metric=ranking_metric
            )[0]

            # Select top-k smallest distances
            actual_k = min(top_k, len(cand_dists))
            top_cand_sub_indices = np.argsort(cand_dists)[:actual_k]

            chosen_dists = cand_dists[top_cand_sub_indices]
            chosen_global_indices = candidate_indices[top_cand_sub_indices]
            chosen_ids = [self.train_track_ids_[idx] for idx in chosen_global_indices]

            # Pad if fewer than top_k candidates available
            if len(chosen_dists) < top_k:
                pad_len = top_k - len(chosen_dists)
                chosen_dists = np.pad(
                    chosen_dists, (0, pad_len), constant_values=np.inf
                )
                chosen_ids.extend([""] * pad_len)

            result_dists.append(chosen_dists)
            result_ids.append(chosen_ids)

        return np.array(result_dists, dtype=np.float64), result_ids

    def get_cluster_stats(self) -> dict[str, Any]:
        """Return summary statistics of cluster sizes and balance."""
        self._check_fitted()
        sizes = list(self.cluster_sizes_.values())
        return {
            "n_clusters": self.n_clusters,
            "inertia": self.inertia_,
            "min_cluster_size": int(np.min(sizes)),
            "median_cluster_size": float(np.median(sizes)),
            "mean_cluster_size": float(np.mean(sizes)),
            "max_cluster_size": int(np.max(sizes)),
            "size_std": float(np.std(sizes)),
            "size_ratio_max_min": float(np.max(sizes) / max(1, np.min(sizes))),
        }

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.kmeans_ is None:
            raise RuntimeError("KMeansRecommenderEngine is not fitted. Call fit() first.")
