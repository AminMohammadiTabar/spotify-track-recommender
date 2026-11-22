"""Feature schemas, dimensions, and preprocessing transformers."""

from .schema import (
    FeatureKind,
    SimilarityDimension,
    SIMILARITY_DIMENSIONS,
    FEATURE_KINDS,
    FILTER_FEATURES,
    RANKING_FEATURES,
    METADATA_FEATURES,
    dimension_names,
    get_dimension,
    similarity_features,
    dimension_of,
    features_by_kind,
    validate_schema,
)
from .preprocessing import (
    DimensionPreprocessor,
    fit_and_save_preprocessor,
    KNOWN_TIME_SIGNATURES,
    CIRCLE_OF_FIFTHS_MULTIPLIER,
)
from .legacy import (
    build_feature_frame,
    validate_training_frame,
)

__all__ = [
    "FeatureKind",
    "SimilarityDimension",
    "SIMILARITY_DIMENSIONS",
    "FEATURE_KINDS",
    "FILTER_FEATURES",
    "RANKING_FEATURES",
    "METADATA_FEATURES",
    "dimension_names",
    "get_dimension",
    "similarity_features",
    "dimension_of",
    "features_by_kind",
    "validate_schema",
    "DimensionPreprocessor",
    "fit_and_save_preprocessor",
    "KNOWN_TIME_SIGNATURES",
    "CIRCLE_OF_FIFTHS_MULTIPLIER",
    "build_feature_frame",
    "validate_training_frame",
]
