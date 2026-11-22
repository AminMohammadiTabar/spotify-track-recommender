"""Feature architecture schema (aliased for backward compatibility)."""

from .features.schema import (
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
    validate_schema as _validate_schema,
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
]


def validate_schema(dimensions: tuple[SimilarityDimension, ...] | None = None) -> None:
    dims = dimensions if dimensions is not None else globals().get("SIMILARITY_DIMENSIONS")
    return _validate_schema(dims)
