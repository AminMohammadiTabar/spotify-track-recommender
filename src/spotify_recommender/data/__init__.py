"""Data loading, normalization, and splitting utilities."""

from .loader import download_dataset, load_tracks, prepare_aggregated_tracks, add_remastered_feature
from .normalization import (
    normalize_text,
    normalize_genre_list,
    extract_version_tags,
    extract_primary_version_tag,
    normalize_dataset,
    normalize_file,
)
from .split import (
    split_tracks,
    build_group_ids,
    group_stratified_split,
    find_leaked_groups,
    split_size_report,
    genre_distribution_report,
    sample_stratified_validation_queries,
)

__all__ = [
    "download_dataset",
    "load_tracks",
    "prepare_aggregated_tracks",
    "add_remastered_feature",
    "normalize_text",
    "normalize_genre_list",
    "extract_version_tags",
    "extract_primary_version_tag",
    "normalize_dataset",
    "normalize_file",
    "split_tracks",
    "build_group_ids",
    "group_stratified_split",
    "find_leaked_groups",
    "split_size_report",
    "genre_distribution_report",
    "sample_stratified_validation_queries",
]
