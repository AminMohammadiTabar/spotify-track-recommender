"""Similarity engines for multi-dimensional music recommendation."""

from .knn import DimensionKNNEngine, SUPPORTED_METRICS

__all__ = [
    "DimensionKNNEngine",
    "SUPPORTED_METRICS",
]
