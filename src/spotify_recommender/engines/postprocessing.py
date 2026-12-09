"""Filter and deduplicate ranked recommendations."""

from dataclasses import dataclass

import pandas as pd

from ..data.normalization import normalize_text
from ..data.split import build_group_ids


@dataclass(frozen=True)
class RecommendationFilters:
    """Optional metadata filters. An artist match includes collaborations."""

    explicit: bool | None = None
    remastered: bool | None = None
    include_artists: tuple[str, ...] = ()
    exclude_artists: tuple[str, ...] = ()

    def eligible(self, catalog: pd.DataFrame) -> pd.Series:
        eligible = pd.Series(True, index=catalog.index)
        for column, required in (("explicit", self.explicit), ("is_remastered", self.remastered)):
            if required is not None:
                if column not in catalog:
                    raise ValueError(f"The catalog lacks the {column!r} filter field.")
                values = catalog[column].astype("string").str.strip().str.casefold()
                accepted = ("true", "1", "1.0") if required else ("false", "0", "0.0")
                eligible &= values.isin(accepted)

        if self.include_artists or self.exclude_artists:
            if "artists" not in catalog:
                raise ValueError("The catalog lacks the 'artists' filter field.")
            include = {normalize_text(name) for name in self.include_artists}
            exclude = {normalize_text(name) for name in self.exclude_artists}
            credits = catalog["artists"].fillna("").map(
                lambda value: {normalize_text(name) for name in str(value).split(";") if name.strip()}
            )
            if include:
                eligible &= credits.map(lambda names: bool(names & include))
            if exclude:
                eligible &= credits.map(lambda names: not (names & exclude))
        return eligible


def catalog_metadata(tracks: pd.DataFrame) -> pd.DataFrame:
    """Keep the metadata needed by recommendation rules, indexed by track ID."""
    columns = ("group_id", "track_name", "artists", "explicit", "is_remastered")
    metadata = tracks[[column for column in columns if column in tracks]].copy()
    metadata.index = pd.Index(tracks["track_id"].astype(str), name="track_id")
    if "group_id" not in metadata and {"track_name", "artists"} <= set(metadata.columns):
        metadata["group_id"] = build_group_ids(metadata)
    return metadata


def select_recommendations(
    ranked: pd.DataFrame,
    catalog: pd.DataFrame,
    query: pd.DataFrame,
    top_k: int,
    filters: RecommendationFilters | None = None,
) -> pd.DataFrame:
    """Keep the best eligible release per song group, then take top-k."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    seed_id = str(query["track_id"].iloc[0])
    ranked = ranked.drop(seed_id, errors="ignore")
    if filters is not None:
        eligible = filters.eligible(catalog).reindex(ranked.index)
        ranked = ranked.loc[eligible]

    if "group_id" in catalog:
        groups = catalog.loc[ranked.index, "group_id"]
        seed_metadata = catalog.loc[[seed_id]] if seed_id in catalog.index else catalog_metadata(query)
        if "group_id" in seed_metadata:
            seed_group = seed_metadata["group_id"].iloc[0]
            if pd.notna(seed_group):
                groups = groups.loc[groups.ne(seed_group).fillna(True)]
        repeated = groups.notna() & groups.duplicated()
        ranked = ranked.loc[groups.index[~repeated]]
    return ranked.head(top_k)
