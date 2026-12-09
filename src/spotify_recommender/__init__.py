"""Spotify Track Recommender: Multi-aspect music recommendation system."""

__version__ = "0.2.0"

# Public API exports
from .data import (
    download_dataset,
    load_tracks,
    prepare_aggregated_tracks,
    normalize_text,
    normalize_genre_list,
    split_tracks,
    sample_stratified_validation_queries,
)
from .features import (
    SIMILARITY_DIMENSIONS,
    DimensionPreprocessor,
)
from .engines import (
    DimensionKNNEngine,
    KMeansRecommenderEngine,
    DensityClusteringEngine,
    MultiAspectRecommender,
    RecommendationFilters,
)

__all__ = [
    "__version__",
    "download_dataset",
    "load_tracks",
    "prepare_aggregated_tracks",
    "normalize_text",
    "normalize_genre_list",
    "split_tracks",
    "sample_stratified_validation_queries",
    "SIMILARITY_DIMENSIONS",
    "DimensionPreprocessor",
    "DimensionKNNEngine",
    "KMeansRecommenderEngine",
    "DensityClusteringEngine",
    "MultiAspectRecommender",
    "RecommendationFilters",
]
