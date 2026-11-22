"""Nearest-neighbor similarity engine (aliased for backward compatibility)."""

from .engines.knn import (  # noqa: F401
    DimensionKNNEngine,
    SUPPORTED_METRICS,
)

__all__ = [
    "DimensionKNNEngine",
    "SUPPORTED_METRICS",
]
