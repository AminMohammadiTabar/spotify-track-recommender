"""Catalog search and online inference shared by the web interface and API."""

import re
from time import perf_counter
from urllib.parse import urlsplit

import pandas as pd

from ..config import PREPROCESSOR_PATH, PROCESSED_NORMALIZED_PATH, SPLIT_ASSIGNMENTS_PATH
from ..data.normalization import normalize_genre_list, normalize_text
from ..engines import MultiAspectRecommender, RecommendationFilters
from ..features.preprocessing import DimensionPreprocessor


SPOTIFY_ID = re.compile(r"[a-zA-Z0-9]{22}")


def track_reference(value: str) -> str | None:
    """Extract a Spotify track ID without requesting any external URL."""
    value = value.strip()
    if SPOTIFY_ID.fullmatch(value):
        return value
    if value.startswith("spotify:track:"):
        candidate = value.removeprefix("spotify:track:")
    else:
        url = urlsplit(value)
        if url.scheme not in ("https", "http") or url.netloc.lower() != "open.spotify.com":
            return None
        path = url.path.strip("/").split("/")
        if len(path) < 2 or path[-2] != "track":
            return None
        candidate = path[-1]
    return candidate if SPOTIFY_ID.fullmatch(candidate) else None


class RecommendationService:
    """Keep the frozen Train index in memory across requests."""

    def __init__(self, catalog: pd.DataFrame, preprocessor: DimensionPreprocessor) -> None:
        self.catalog = catalog.set_index("track_id", drop=False)
        if not self.catalog.index.is_unique:
            raise ValueError("The catalog must have unique track IDs.")
        train = catalog.loc[catalog["split"].eq("train")]
        self.engine = MultiAspectRecommender(preprocessor).fit(train)
        self.titles = self.catalog["track_name"].fillna("").map(normalize_text)
        self.artists = self.catalog["artists"].fillna("").map(normalize_text)
        self.search_text = self.titles + " " + self.artists
        self.genres = self.catalog["genres"].map(normalize_genre_list).to_dict()

    @classmethod
    def load(cls) -> "RecommendationService":
        tracks = pd.read_csv(PROCESSED_NORMALIZED_PATH)
        splits = pd.read_csv(SPLIT_ASSIGNMENTS_PATH)
        catalog = tracks.merge(splits, on="track_id", validate="one_to_one")
        if len(catalog) != len(tracks) or len(catalog) != len(splits):
            raise ValueError("Every track needs a split assignment. Run the catalog preparation commands.")
        return cls(catalog, DimensionPreprocessor.load(PREPROCESSOR_PATH))

    def track(self, track_id: str) -> dict:
        row = self.catalog.loc[track_id]
        return {
            "track_id": track_id,
            "title": str(row["track_name"]),
            "artists": [name.strip() for name in str(row["artists"]).split(";") if name.strip()],
            "album": str(row["album_name"]),
            "genres": self.genres[track_id],
            "spotify_url": f"https://open.spotify.com/track/{track_id}",
        }

    def search(self, query: str, limit: int) -> list[dict]:
        track_id = track_reference(query)
        if track_id is not None:
            return [self.track(track_id)] if track_id in self.catalog.index else []
        phrase = normalize_text(query)
        words = phrase.split()
        if not words:
            return []
        matches = self.search_text.str.contains(words[0], regex=False)
        for word in words[1:]:
            matches &= self.search_text.str.contains(word, regex=False)
        titles = self.titles.loc[matches]
        artists = self.artists.loc[matches]
        priorities = pd.DataFrame({
            "exact": titles.eq(phrase) | artists.eq(phrase),
            "starts": titles.str.startswith(phrase) | artists.str.startswith(phrase),
            "title": titles,
        })
        ranked = priorities.sort_values(["exact", "starts", "title", "track_id"], ascending=[False, False, True, True])
        return [self.track(tid) for tid in ranked.head(limit).index]

    def recommend(
        self,
        track_id: str,
        top_k: int,
        weights: dict[str, float] | None,
        filters: RecommendationFilters,
    ) -> dict:
        query = self.catalog.loc[[track_id]]
        start = perf_counter()
        rankings = self.engine.recommend(query, top_k, weights, filters=filters)
        latency_ms = (perf_counter() - start) * 1000
        recommendations = []
        genre_matches = 0
        jaccard_sum = 0.0
        seed_genres = set(self.genres[track_id])
        for rank, (tid, row) in enumerate(rankings.iterrows(), start=1):
            genres = set(self.genres[tid])
            common = seed_genres & genres
            union = seed_genres | genres
            genre_matches += bool(common)
            jaccard_sum += len(common) / len(union) if union else 0.0
            contributions = {
                dimension: float(row.get(f"{dimension}_contribution", 0.0))
                for dimension in self.engine.dimensions
            }
            recommendations.append({
                **self.track(tid), "rank": rank, "score": float(row["score"]),
                "contributions": contributions,
            })
        returned = len(recommendations)
        return {
            "seed": self.track(track_id),
            "recommendations": recommendations,
            "metrics": {
                "requested": top_k,
                "returned": returned,
                "genre_match_rate": genre_matches / returned if returned else None,
                "mean_genre_jaccard": jaccard_sum / returned if returned else None,
                "retrieval_latency_ms": round(latency_ms, 2),
            },
        }
