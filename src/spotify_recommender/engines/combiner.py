"""Exact multi-aspect retrieval with catalog percentile scores."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..features.preprocessing import DimensionPreprocessor
from ..features.schema import dimension_names
from .knn import DimensionKNNEngine, default_metric
from .postprocessing import RecommendationFilters, catalog_metadata, select_recommendations


class MultiAspectRecommender:
    """Index a Train catalog and combine selected dimensions at query time."""

    def __init__(
        self,
        preprocessor: DimensionPreprocessor,
        dimensions: Sequence[str] | None = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.dimensions = tuple(dimensions) if dimensions is not None else dimension_names()
        if (
            not self.dimensions
            or len(set(self.dimensions)) != len(self.dimensions)
            or set(self.dimensions) - set(dimension_names())
        ):
            raise ValueError(f"Select distinct similarity dimensions from {dimension_names()}.")
        self._engines: dict[str, DimensionKNNEngine] = {}
        self._catalog = pd.DataFrame()

    def fit(self, train_df: pd.DataFrame) -> "MultiAspectRecommender":
        """Build dimension indexes using only the supplied Train tracks."""
        track_ids = train_df["track_id"].astype(str).tolist()
        if not track_ids or len(set(track_ids)) != len(track_ids):
            raise ValueError("The Train catalog must contain at least one track and unique track IDs.")

        engines = {}
        for dimension in self.dimensions:
            vectors = self.preprocessor.transform_dimension(train_df, dimension)
            engines[dimension] = DimensionKNNEngine(dimension, default_metric(dimension)).fit(
                vectors, track_ids
            )
        self._engines = engines
        self._catalog = catalog_metadata(train_df)
        return self

    def score_catalog(
        self, query: pd.DataFrame, weights: Mapping[str, float] | None = None
    ) -> pd.DataFrame:
        """Score every catalog track for one query, with weighted contributions."""
        if not self._engines:
            raise RuntimeError("Recommender is not fitted. Call fit(train_df) first.")
        if len(query) != 1:
            raise ValueError("Provide exactly one query track.")
        active_weights = self._normalized_weights(weights)
        contributions = {}
        for dimension, weight in active_weights.items():
            vector = self.preprocessor.transform_dimension(query, dimension)
            distances = self._engines[dimension].distances_to_catalog(vector)[0]
            # Descending ranks count farther tracks first. Equal distances share a midrank.
            ranks = pd.Series(distances).rank(ascending=False, method="average").to_numpy()
            percentiles = (ranks - 0.5) / len(distances)
            contributions[f"{dimension}_contribution"] = weight * percentiles

        scores = pd.DataFrame(contributions, index=self._catalog.index)
        scores.insert(0, "score", scores.sum(axis=1))
        return scores

    def recommend(
        self,
        query: pd.DataFrame,
        top_k: int = 10,
        weights: Mapping[str, float] | None = None,
        *,
        filters: RecommendationFilters | None = None,
    ) -> pd.DataFrame:
        """Return the highest-scoring eligible release from each song group."""
        scores = self.score_catalog(query, weights)
        ranked = scores.sort_values(["score", "track_id"], ascending=[False, True])
        return select_recommendations(ranked, self._catalog, query, top_k, filters)

    def _normalized_weights(self, weights: Mapping[str, float] | None) -> dict[str, float]:
        if weights is None:
            return dict.fromkeys(self.dimensions, 1.0 / len(self.dimensions))
        if set(weights) - set(self.dimensions):
            raise ValueError("Weights must refer to configured similarity dimensions.")
        values = np.array([weights.get(dimension, 0.0) for dimension in self.dimensions], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
            raise ValueError("Weights must be finite, non-negative, and include a positive value.")
        # Scale first so even large finite weights can be normalized safely.
        values /= values.max()
        values /= values.sum()
        return {
            dimension: float(weight)
            for dimension, weight in zip(self.dimensions, values)
            if weight > 0
        }
