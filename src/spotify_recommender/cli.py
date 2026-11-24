import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import (
    MODEL_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DATA_PATH,
    PROCESSED_NORMALIZED_PATH,
    RAW_DATA_PATH,
    SPLIT_ASSIGNMENTS_PATH,
)
from .data import (
    download_dataset,
    load_tracks,
    prepare_aggregated_tracks,
    split_tracks,
    split_size_report,
    genre_distribution_report,
)
from .normalization import normalize_file
from .features.preprocessing import DimensionPreprocessor, fit_and_save_preprocessor
from .engines.knn import DimensionKNNEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotify-recommender",
        description="Spotify multi-aspect music recommendation system",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Ingestion & Preprocessing
    subparsers.add_parser("download", help="Download the Kaggle dataset")

    prepare_parser = subparsers.add_parser(
        "prepare", help="Clean and aggregate raw tracks into unique multi-genre dataset"
    )
    prepare_parser.add_argument("--data", default=str(RAW_DATA_PATH))
    prepare_parser.add_argument("--output", default=str(PROCESSED_DATA_PATH))

    normalize_parser = subparsers.add_parser(
        "normalize", help="Apply text normalization and version extraction to aggregated dataset"
    )
    normalize_parser.add_argument("--input", default=str(PROCESSED_DATA_PATH))
    normalize_parser.add_argument("--output", default=str(PROCESSED_NORMALIZED_PATH))

    split_parser = subparsers.add_parser(
        "split", help="Run group-aware multi-label stratified Train/Val/Test split"
    )
    split_parser.add_argument("--input", default=str(PROCESSED_NORMALIZED_PATH))
    split_parser.add_argument("--output", default=str(SPLIT_ASSIGNMENTS_PATH))

    inspect_parser = subparsers.add_parser(
        "inspect", help="Print a quick dataset summary and profiling statistics"
    )
    inspect_parser.add_argument("--data", default=str(RAW_DATA_PATH))

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="Fit leakage-free DimensionPreprocessor on Train split and serialize",
    )
    preprocess_parser.add_argument("--normalized", default=str(PROCESSED_NORMALIZED_PATH))
    preprocess_parser.add_argument("--splits", default=str(SPLIT_ASSIGNMENTS_PATH))
    preprocess_parser.add_argument("--output", default=str(PREPROCESSOR_PATH))

    # Recommendation
    recommend_parser = subparsers.add_parser(
        "recommend", help="Recommend similar tracks for a Spotify track ID across dimensions"
    )
    recommend_parser.add_argument("--track-id", required=True, help="Seed Spotify track ID")
    recommend_parser.add_argument(
        "--dimension",
        choices=["mood", "acoustic", "rhythm", "harmonic", "genre"],
        default="mood",
        help="Similarity dimension (default: mood)",
    )
    recommend_parser.add_argument(
        "--metric",
        default=None,
        help="Distance metric (e.g., mahalanobis, euclidean, cosine). Default: optimal for dimension.",
    )
    recommend_parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    recommend_parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy Random Forest leaf proximity model instead of multi-metric engine",
    )

    # Benchmarking
    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Run empirical algorithm benchmarking suites"
    )
    benchmark_parser.add_argument(
        "--suite",
        choices=["knn", "kmeans", "density", "all"],
        default="all",
        help="Benchmark suite to run (default: all)",
    )

    # Legacy Baseline Training
    train_parser = subparsers.add_parser("train-legacy", help="Train the legacy Random Forest baseline")
    train_parser.add_argument("--data", default=str(RAW_DATA_PATH))
    train_parser.add_argument("--model", default=str(MODEL_PATH))

    return parser


def run_recommend(
    track_id: str,
    dimension: str = "mood",
    metric: str | None = None,
    top_k: int = 10,
    legacy: bool = False,
) -> pd.DataFrame:
    """Retrieve top-k recommendations for a given seed track."""
    if legacy:
        from .recommender import recommend_by_track_id
        return recommend_by_track_id(track_id, top_k, str(MODEL_PATH))

    df = pd.read_csv(PROCESSED_NORMALIZED_PATH)
    splits = pd.read_csv(SPLIT_ASSIGNMENTS_PATH)
    merged = df.merge(splits[["track_id", "split"]], on="track_id")

    query_row = merged[merged["track_id"] == track_id]
    if query_row.empty:
        raise ValueError(f"Track ID '{track_id}' not found in dataset.")

    # Train catalog
    train_df = merged[merged["split"] == "train"].reset_index(drop=True)

    # Resolve default metric
    if metric is None:
        if dimension == "mood":
            metric = "mahalanobis"
        elif dimension == "genre":
            metric = "cosine"
        else:
            metric = "euclidean"

    preprocessor = DimensionPreprocessor.load(PREPROCESSOR_PATH)
    X_train = preprocessor.transform_dimension(train_df, dimension)
    X_query = preprocessor.transform_dimension(query_row, dimension)

    engine = DimensionKNNEngine(dimension=dimension, metric=metric).fit(
        X_train, train_df["track_id"].tolist()
    )
    distances, neighbor_ids = engine.query(X_query, top_k=top_k)

    rec_ids = neighbor_ids[0]
    rec_dists = distances[0]

    track_lookup = train_df.set_index("track_id")
    results = []
    for rank, (tid, dist) in enumerate(zip(rec_ids, rec_dists), start=1):
        row = track_lookup.loc[tid]
        results.append({
            "rank": rank,
            "track_id": tid,
            "track_name": row["track_name"],
            "artists": row["artists"],
            "album_name": row["album_name"],
            "genres": row["genres"],
            "distance": round(float(dist), 4),
        })

    return pd.DataFrame(results)


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "download":
        destination = download_dataset()
        print(f"Dataset saved to: {destination}")

    elif args.command == "prepare":
        raw = load_tracks(args.data)
        agg = prepare_aggregated_tracks(raw)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        agg.to_csv(out_path, index=False)
        print(f"Processed dataset saved to: {out_path}")
        print(f"Total unique tracks: {len(agg):,}")
        print(f"Multi-genre tracks: {(agg['genres'].apply(len) > 1).sum():,}")
        print(f"Remastered tracks: {agg['is_remastered'].sum():,}")

    elif args.command == "normalize":
        out_path = normalize_file(args.input, args.output)
        norm_df = pd.read_csv(out_path)
        print(f"Normalized dataset saved to: {out_path}")
        print(f"Total tracks: {len(norm_df):,}")
        print(f"Unique track IDs: {norm_df['track_id'].nunique():,}")
        print("\nPrimary version distribution:")
        print(norm_df["version_tag"].value_counts().to_string())

    elif args.command == "split":
        df = pd.read_csv(args.input)
        assignments = split_tracks(df)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        assignments.drop(columns=["genres"]).to_csv(out, index=False)
        print(f"Assignments saved to: {out}")
        print(split_size_report(assignments).to_string(float_format=lambda v: f"{v:.4f}"))

    elif args.command == "inspect":
        df = load_tracks(args.data)
        agg = prepare_aggregated_tracks(df)
        print("Raw Tracks Shape:", df.shape)
        print("Unique Tracks Shape:", agg.shape)
        print("\nMissing values:\n", df.isna().sum().to_string())
        print("\nExact duplicate rows removed:", int(df.duplicated().sum()))
        print("Unique track IDs:", int(agg["track_id"].nunique()))
        print("Multi-genre tracks count:", int((agg["genres"].apply(len) > 1).sum()))
        print("Remastered tracks count:", int(agg["is_remastered"].sum()))

    elif args.command == "preprocess":
        fit_and_save_preprocessor(args.normalized, args.splits, args.output)

    elif args.command == "recommend":
        recs = run_recommend(
            track_id=args.track_id,
            dimension=args.dimension,
            metric=args.metric,
            top_k=args.top_k,
            legacy=args.legacy,
        )
        print(f"\nRecommendations for track '{args.track_id}' [Dimension: {args.dimension}]:")
        print(recs.to_string(index=False))

    elif args.command == "benchmark":
        from .benchmarks.knn import run_benchmark as run_knn_benchmark
        from .benchmarks.kmeans import run_kmeans_benchmark
        from .benchmarks.density import run_density_benchmark

        if args.suite in ("knn", "all"):
            print("\n=== RUNNING KNN BENCHMARK ===")
            run_knn_benchmark()
        if args.suite in ("kmeans", "all"):
            print("\n=== RUNNING K-MEANS BENCHMARK ===")
            run_kmeans_benchmark()
        if args.suite in ("density", "all"):
            print("\n=== RUNNING DENSITY BENCHMARK ===")
            run_density_benchmark()

    elif args.command == "train-legacy":
        from .model import train_and_save
        metrics = train_and_save(args.data, args.model)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
