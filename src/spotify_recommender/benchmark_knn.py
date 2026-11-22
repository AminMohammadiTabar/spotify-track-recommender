"""KNN & Distance metric benchmark runner (aliased for backward compatibility)."""

from .benchmarks.knn import (  # noqa: F401
    BENCHMARK_CONFIGS,
    run_benchmark,
    main,
)

__all__ = [
    "BENCHMARK_CONFIGS",
    "run_benchmark",
    "main",
]

if __name__ == "__main__":
    main()
