"""Data loading and aggregation utilities (aliased for backward compatibility)."""

from .data.loader import (  # noqa: F401
    download_dataset,
    load_tracks,
    add_remastered_feature,
    prepare_aggregated_tracks,
)

__all__ = [
    "download_dataset",
    "load_tracks",
    "add_remastered_feature",
    "prepare_aggregated_tracks",
]
