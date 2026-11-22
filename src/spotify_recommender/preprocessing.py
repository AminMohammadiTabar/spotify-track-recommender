"""Dimension preprocessing pipeline (aliased for backward compatibility)."""

from .features.preprocessing import (  # noqa: F401
    DimensionPreprocessor,
    fit_and_save_preprocessor,
    KNOWN_TIME_SIGNATURES,
    CIRCLE_OF_FIFTHS_MULTIPLIER,
    main,
)

__all__ = [
    "DimensionPreprocessor",
    "fit_and_save_preprocessor",
    "KNOWN_TIME_SIGNATURES",
    "CIRCLE_OF_FIFTHS_MULTIPLIER",
    "main",
]

if __name__ == "__main__":
    main()
