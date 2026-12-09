"""Reproduce the final V1 evaluation with a fixed sample of Test queries."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..config import PROCESSED_NORMALIZED_PATH, PROJECT_ROOT, SPLIT_ASSIGNMENTS_PATH
from ..data.normalization import normalize_genre_list
from ..data.split import sample_stratified_validation_queries
from ..engines.combiner import MultiAspectRecommender
from ..engines.postprocessing import RecommendationFilters, catalog_metadata, select_recommendations
from ..features.preprocessing import DimensionPreprocessor
from ..features.schema import similarity_features


TOP_K = 10
QUERY_COUNT = 500
SEED = 42


def run_holdout(output_path: Path | None = None) -> Path:
    tracks = pd.read_csv(PROCESSED_NORMALIZED_PATH)
    splits = pd.read_csv(SPLIT_ASSIGNMENTS_PATH)
    catalog = tracks.merge(splits, on="track_id", validate="one_to_one")
    if len(catalog) != len(tracks) or len(catalog) != len(splits):
        raise ValueError("Each catalog track must have exactly one split assignment.")
    if catalog["group_id"].isna().any() or catalog.groupby("group_id")["split"].nunique().gt(1).any():
        raise ValueError("Every song group must belong to exactly one split.")

    train = catalog.loc[catalog["split"] == "train"]
    test = catalog.loc[catalog["split"] == "test"]
    if train.empty or test.empty:
        raise ValueError("The holdout evaluation requires both Train and Test tracks.")
    # The sampler is split-agnostic. Supply only Test rows for this evaluation.
    queries = sample_stratified_validation_queries(test, n_queries=QUERY_COUNT, seed=SEED)
    genre_sets = {
        track_id: set(normalize_genre_list(genres))
        for track_id, genres in zip(catalog["track_id"], catalog["genres"])
    }
    test_genres = set().union(*(genre_sets[tid] for tid in test["track_id"]))
    query_genres = set().union(*(genre_sets[tid] for tid in queries["track_id"]))

    audio_columns = [name for name in similarity_features() if name != "genres"]
    train_audio = pd.MultiIndex.from_frame(train[audio_columns].round(6).drop_duplicates())
    test_audio = pd.MultiIndex.from_frame(test[audio_columns].round(6))
    shared_audio_ids = set(test.loc[test_audio.isin(train_audio), "track_id"])

    # Fit all learned transformations and exact indexes from Train only.
    engine = MultiAspectRecommender(DimensionPreprocessor().fit(train)).fit(train)
    metadata = catalog_metadata(train)
    filters = RecommendationFilters(explicit=False, remastered=False)
    eligible_filtered_ids = set(metadata.index[filters.eligible(metadata)])
    dimension_columns = {dimension: f"{dimension}_contribution" for dimension in engine.dimensions}
    profiles = (*dimension_columns, "All five", "All five, clean and non-remastered")
    audio_score_columns = [column for name, column in dimension_columns.items() if name != "genre"]
    print(f"Evaluating {len(queries):,} Test queries against {len(train):,} Train tracks.", flush=True)

    rows = []
    combined_ms = []
    # Warm up before timing scoring and default post-processing on single queries.
    engine.recommend(queries.iloc[:1], top_k=TOP_K)
    for index in queries.index:
        query = queries.loc[[index]]
        query_id = query["track_id"].iloc[0]
        start = perf_counter()
        scores = engine.score_catalog(query)
        ranked = scores.sort_values(["score", "track_id"], ascending=[False, True])
        combined = select_recommendations(ranked, metadata, query, TOP_K)
        combined_ms.append((perf_counter() - start) * 1000)
        filtered = select_recommendations(ranked, metadata, query, TOP_K, filters)
        if not set(filtered.index) <= eligible_filtered_ids:
            raise RuntimeError("Filtered recommendations include an ineligible release.")

        rankings = {"All five": combined, "All five, clean and non-remastered": filtered}
        for dimension, column in dimension_columns.items():
            ranked_dimension = scores.sort_values([column, "track_id"], ascending=[False, True])
            rankings[dimension] = select_recommendations(ranked_dimension, metadata, query, TOP_K)

        query_labels = genre_sets[query_id]
        for profile in profiles:
            recommendations = rankings[profile]
            ids = recommendations.index
            groups = metadata.loc[ids, "group_id"]
            if not groups.is_unique or query["group_id"].iloc[0] in set(groups):
                raise RuntimeError("Recommendations violate song-group deduplication.")
            intersections = [len(query_labels & genre_sets[tid]) for tid in ids]
            unions = [len(query_labels | genre_sets[tid]) for tid in ids]
            jaccard = [shared / total if total else 0 for shared, total in zip(intersections, unions)]
            audio_scores = recommendations[audio_score_columns]
            rows.append({
                "profile": profile,
                "genre_match": sum(shared > 0 for shared in intersections) / len(ids) if len(ids) else 0,
                "genre_jaccard": sum(jaccard) / len(ids) if len(ids) else 0,
                "audio_percentile": audio_scores.to_numpy().mean() * len(engine.dimensions) if len(ids) else 0,
                "full_list": len(ids) == TOP_K,
                "shared_audio": query_id in shared_audio_ids,
                "ids": set(ids),
                "groups": set(groups),
            })
        if len(combined_ms) % 100 == 0:
            print(f"Scored {len(combined_ms)} Test queries.", flush=True)

    report = Path(output_path) if output_path else PROJECT_ROOT / "reports" / "step8_holdout_evaluation_report.md"
    train_group_count = train["group_id"].nunique()
    lines = [
        "# Step 8 — Final Holdout Evaluation",
        "",
        f"Exact V1 retrieval was evaluated on {len(queries):,} genre-stratified queries sampled from "
        f"{len(test):,} Test tracks (seed {SEED}). The sample included {len(query_genres)}/{len(test_genres)} "
        f"Test genres. Preprocessing and indexes were fitted on {len(train):,} Train tracks "
        f"across {train_group_count:,} song groups. No song group spans splits.",
        "",
        "The scoring profiles use the metrics selected on Validation and equal weights for the five-aspect combination. "
        "All profiles apply the production song-group rules. The filtered profile also requires clean, non-remastered tracks.",
        "",
        "| Profile | Genre match @10 | Genre Jaccard @10 | Mean audio percentile | Full lists | Train tracks reached | Train groups reached |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    results = pd.DataFrame(rows)
    for profile, profile_rows in results.groupby("profile", sort=False):
        track_count = len(set().union(*profile_rows["ids"]))
        group_count = len(set().union(*profile_rows["groups"]))
        lines.append(
            f"| {profile} | {profile_rows.genre_match.mean():.2%} | {profile_rows.genre_jaccard.mean():.3f} "
            f"| {profile_rows.audio_percentile.mean():.2%} | {profile_rows.full_list.mean():.2%} "
            f"| {track_count:,} ({track_count / len(train):.2%}) "
            f"| {group_count:,} ({group_count / train_group_count:.2%}) |"
        )
    natural = results.loc[results["profile"] == "All five"]
    audio_clean = natural.loc[~natural["shared_audio"]]
    lines.extend([
        "",
        "Genre match is the fraction of recommendations with any shared genre. Genre Jaccard measures shared genres "
        "relative to the union. Both average across queries. Mean audio percentile averages the Mood, Acoustic, "
        "Rhythm, and Harmonic percentiles of the returned tracks against the full Train catalog. Coverage counts "
        "unique results observed across these queries. The dataset provides genre labels and audio features for "
        "offline comparison. Listener relevance would require user feedback.",
        "",
        f"Warm single-query latency for the unfiltered five-aspect profile was **{np.median(combined_ms):.2f} ms p50** "
        f"and **{np.percentile(combined_ms, 95):.2f} ms p95** on the evaluation host. This times feature transforms, "
        "exact scoring, sorting, and production deduplication after index fit. Earlier Validation timings measure "
        "lower-level KNN retrieval.",
        "",
        "## Sensitivity to shared audio vectors",
        "",
        f"Across the full holdout, {len(shared_audio_ids):,}/{len(test):,} Test tracks shared all 12 audio features "
        f"with a Train track after rounding to six decimals. This affected {natural.shared_audio.sum()} of the sampled "
        f"queries. The equal-weight profile's genre match was {natural.genre_match.mean():.2%} for all sampled queries "
        f"and {audio_clean.genre_match.mean():.2%} across the {len(audio_clean)} queries without an exact Train audio match.",
        "",
        "Reproduce from the installed package with `python -m spotify_recommender.benchmarks.holdout`. "
        "The reported run uses one BLAS and one OpenMP thread. Latency depends on the host.",
        "",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {report}", flush=True)
    return report


if __name__ == "__main__":
    run_holdout()
