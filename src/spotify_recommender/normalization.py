"""Text normalization utilities (aliased for backward compatibility)."""

from .data.normalization import (  # noqa: F401
    VERSION_PATTERNS,
    normalize_text,
    parse_genre_field,
    normalize_genre_list,
    extract_version_tags,
    extract_primary_version_tag,
    normalize_dataset,
    normalize_file,
)

__all__ = [
    "VERSION_PATTERNS",
    "normalize_text",
    "parse_genre_field",
    "normalize_genre_list",
    "extract_version_tags",
    "extract_primary_version_tag",
    "normalize_dataset",
    "normalize_file",
]
