"""Empirical benchmarking runners for recommender algorithms."""

from .knn import run_benchmark as run_knn_benchmark

__all__ = ["run_knn_benchmark"]
