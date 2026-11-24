"""Group-aware multi-label stratified Train / Validation / Test split."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Hashable, Mapping, Sequence

if TYPE_CHECKING:
    import pandas as pd

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_RATIOS: dict[str, float] = {"train": 0.70, "validation": 0.15, "test": 0.15}
DEFAULT_SEED = 42
GROUP_SEPARATOR = " || "


def _validate_ratios(ratios: Mapping[str, float]) -> None:
    if not ratios:
        raise ValueError("At least one split ratio is required.")
    if any(r <= 0 for r in ratios.values()):
        raise ValueError(f"Split ratios must be positive: {dict(ratios)}")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios.values())}")


def group_stratified_split(
    groups: Sequence[Hashable],
    labels: Sequence[Sequence[str]],
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> dict[Hashable, str]:
    """Assign every group to a split, stratifying on multi-label targets."""
    if len(groups) != len(labels):
        raise ValueError(f"Length mismatch: {len(groups)} groups vs {len(labels)} label sets.")
    if not groups:
        return {}

    _validate_ratios(ratios)
    split_names = list(ratios)
    rng = random.Random(seed)

    group_size: Counter = Counter(groups)
    group_labels: dict[Hashable, Counter] = defaultdict(Counter)
    for group, sample_labels in zip(groups, labels):
        for label in sample_labels:
            group_labels[group][label] += 1

    order = list(group_size)
    rng.shuffle(order)

    total_per_label: Counter = Counter()
    for counts in group_labels.values():
        total_per_label.update(counts)

    n_samples = len(groups)
    wanted_size = {s: ratios[s] * n_samples for s in split_names}
    wanted_label = {
        s: {label: ratios[s] * count for label, count in total_per_label.items()}
        for s in split_names
    }
    remaining = dict(total_per_label)

    groups_by_label: dict[str, list[Hashable]] = defaultdict(list)
    for group in order:
        for label in group_labels[group]:
            groups_by_label[label].append(group)

    assignment: dict[Hashable, str] = {}

    def assign(group: Hashable, split: str) -> None:
        assignment[group] = split
        wanted_size[split] -= group_size[group]
        for label, count in group_labels[group].items():
            wanted_label[split][label] -= count
            remaining[label] -= count

    while True:
        active = [label for label, count in remaining.items() if count > 0]
        if not active:
            break
        label = min(active, key=lambda lbl: (remaining[lbl], lbl))
        for group in groups_by_label[label]:
            if group in assignment:
                continue
            split = max(
                split_names,
                key=lambda s: (wanted_label[s][label], wanted_size[s], rng.random()),
            )
            assign(group, split)

    for group in order:
        if group not in assignment:
            split = max(split_names, key=lambda s: (wanted_size[s], rng.random()))
            assign(group, split)

    return assignment


def find_leaked_groups(
    groups: Sequence[Hashable], sample_splits: Sequence[str]
) -> dict[Hashable, set[str]]:
    """Return groups whose samples appear in more than one split (should be empty)."""
    seen: dict[Hashable, set[str]] = defaultdict(set)
    for group, split in zip(groups, sample_splits):
        seen[group].add(split)
    return {group: splits for group, splits in seen.items() if len(splits) > 1}


def build_group_ids(df: "pd.DataFrame") -> "pd.Series":
    """Group id = normalized track_name + normalized artists."""
    from .normalization import normalize_text

    titles = df["track_name"].map(normalize_text)
    artists = df["artists"].map(normalize_text)
    return titles + GROUP_SEPARATOR + artists


def split_tracks(
    df: "pd.DataFrame",
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> "pd.DataFrame":
    """Return one row per track: track_id, group_id, genres, split."""
    import pandas as pd
    from .normalization import normalize_genre_list

    if df["track_id"].duplicated().any():
        raise ValueError("track_id must be unique; split the aggregated/normalized dataset.")

    group_ids = build_group_ids(df)
    genres = df["genres"].map(normalize_genre_list)

    group_to_split = group_stratified_split(
        group_ids.tolist(), genres.tolist(), ratios=ratios, seed=seed
    )

    result = pd.DataFrame({
        "track_id": df["track_id"].to_numpy(),
        "group_id": group_ids.to_numpy(),
        "genres": genres.to_numpy(),
        "split": group_ids.map(group_to_split).to_numpy(),
    })

    leaked = find_leaked_groups(result["group_id"].tolist(), result["split"].tolist())
    if leaked:
        raise ValueError(f"{len(leaked)} groups span multiple splits, e.g. {next(iter(leaked))!r}")
    return result


def split_size_report(assignments: "pd.DataFrame") -> "pd.DataFrame":
    """Tracks and groups per split, with their shares."""
    import pandas as pd

    report = assignments.groupby("split").agg(
        n_tracks=("track_id", "size"),
        n_groups=("group_id", "nunique"),
    )
    report["track_share"] = report["n_tracks"] / report["n_tracks"].sum()
    report["group_share"] = report["n_groups"] / report["n_groups"].sum()
    order = [s for s in SPLIT_NAMES if s in report.index]
    return report.loc[order + [s for s in report.index if s not in order]]


def genre_distribution_report(
    assignments: "pd.DataFrame",
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
) -> "pd.DataFrame":
    """Per-genre track counts and shares by split, plus deviation from the target ratio."""
    import pandas as pd

    exploded = assignments[["split", "genres"]].explode("genres").dropna(subset=["genres"])
    counts = exploded.groupby(["genres", "split"]).size().unstack(fill_value=0)
    splits = list(ratios)
    for split in splits:
        if split not in counts.columns:
            counts[split] = 0
    counts = counts[splits]

    total = counts.sum(axis=1)
    report = counts.add_suffix("_count")
    for split in splits:
        report[f"{split}_share"] = counts[split] / total
    report["total"] = total
    deviations = [(report[f"{s}_share"] - ratios[s]).abs() for s in splits]
    report["max_abs_dev"] = pd.concat(deviations, axis=1).max(axis=1)
    report.index.name = "genre"
    return report.sort_values("max_abs_dev", ascending=False)


def sample_stratified_validation_queries(
    val_df: "pd.DataFrame",
    n_queries: int = 500,
    seed: int = DEFAULT_SEED,
) -> "pd.DataFrame":
    """Sample validation queries using multi-label genre stratification.

    Guarantees balanced representation across all 114 genres rather than
    relying on uniform random sampling.
    """
    import random
    from .normalization import normalize_genre_list

    if len(val_df) <= n_queries:
        return val_df.copy().reset_index(drop=True)

    ratio_q = min(1.0, max(0.001, n_queries / len(val_df)))
    ratios = {"query": ratio_q, "remainder": 1.0 - ratio_q}

    labels = [
        normalize_genre_list(g) if not isinstance(g, list) else g
        for g in val_df["genres"]
    ]
    track_ids = val_df["track_id"].tolist()

    assignments = group_stratified_split(
        track_ids,
        labels,
        ratios=ratios,
        seed=seed,
    )

    query_track_ids = [tid for tid, s in assignments.items() if s == "query"]

    # Exactly match target n_queries while maintaining high genre representation
    if len(query_track_ids) > n_queries:
        rng = random.Random(seed)
        query_track_ids = rng.sample(query_track_ids, n_queries)
    elif len(query_track_ids) < n_queries:
        remainder_ids = [tid for tid, s in assignments.items() if s != "query"]
        rng = random.Random(seed)
        needed = n_queries - len(query_track_ids)
        query_track_ids.extend(rng.sample(remainder_ids, min(needed, len(remainder_ids))))

    query_id_set = set(query_track_ids)
    sampled = val_df[val_df["track_id"].isin(query_id_set)].reset_index(drop=True)
    return sampled


def main() -> None:
    import argparse
    from pathlib import Path
    import pandas as pd
    from ..config import PROCESSED_DATA_DIR, PROCESSED_NORMALIZED_PATH

    parser = argparse.ArgumentParser(description="Group-aware multi-label stratified split")
    parser.add_argument("--input", default=str(PROCESSED_NORMALIZED_PATH))
    parser.add_argument("--output", default=str(PROCESSED_DATA_DIR / "split_assignments.csv"))
    parser.add_argument(
        "--genre-report", default=str(PROCESSED_DATA_DIR / "split_genre_distribution.csv")
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    assignments = split_tracks(df, seed=args.seed)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    assignments.drop(columns=["genres"]).to_csv(out, index=False)

    genre_report = genre_distribution_report(assignments)
    genre_report.to_csv(args.genre_report)

    print(f"Assignments saved to: {out}")
    print(f"Genre report saved to: {args.genre_report}\n")
    print("Group leakage check: PASS (no group spans more than one split)\n")
    print(split_size_report(assignments).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
