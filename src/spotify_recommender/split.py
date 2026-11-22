"""Group-aware multi-label stratified split (aliased for backward compatibility)."""

from .data.split import (  # noqa: F401
    SPLIT_NAMES,
    DEFAULT_RATIOS,
    DEFAULT_SEED,
    GROUP_SEPARATOR,
    group_stratified_split,
    find_leaked_groups,
    build_group_ids,
    split_tracks,
    split_size_report,
    genre_distribution_report,
    main,
)

__all__ = [
    "SPLIT_NAMES",
    "DEFAULT_RATIOS",
    "DEFAULT_SEED",
    "GROUP_SEPARATOR",
    "group_stratified_split",
    "find_leaked_groups",
    "build_group_ids",
    "split_tracks",
    "split_size_report",
    "genre_distribution_report",
    "main",
]

if __name__ == "__main__":
    main()
