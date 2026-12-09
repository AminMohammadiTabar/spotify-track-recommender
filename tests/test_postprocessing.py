import pandas as pd
import pytest

from spotify_recommender import RecommendationFilters
from spotify_recommender import cli


class ColumnPreprocessor:
    def transform_dimension(self, tracks, dimension):
        return tracks[[dimension]].to_numpy()


@pytest.mark.parametrize("dimensions, score_column", [(None, "distance"), (["acoustic"], "score")])
def test_filters_select_eligible_releases_before_filling_top_k(
    tmp_path, monkeypatch, dimensions, score_column
):
    tracks = pd.DataFrame({
        "track_id": ["seed", "other-seed", "explicit", "clean", "clean-2", "excluded", "partial", "last"],
        "track_name": ["Seed", " seed ", "Song", "song", " SONG ", "Other", "Partial", "Last"],
        "artists": ["Band"] * 5 + ["Band;Guest", "Bandstand", "BAND;Friend"],
        "explicit": [0, 0, 1, 0, 0, 0, 0, 0],
        "is_remastered": [0, 0, 0, 0, 0, 0, 0, 0],
        "album_name": ["Album"] * 8,
        "genres": ["[]"] * 8,
        "acoustic": [0, 0, 1, 2, 3, 4, 5, 6],
    })
    tracks.to_csv(tmp_path / "tracks.csv", index=False)
    tracks[["track_id"]].assign(split="train").to_csv(tmp_path / "split.csv", index=False)
    monkeypatch.setattr(cli, "PROCESSED_NORMALIZED_PATH", tmp_path / "tracks.csv")
    monkeypatch.setattr(cli, "SPLIT_ASSIGNMENTS_PATH", tmp_path / "split.csv")
    monkeypatch.setattr(cli.DimensionPreprocessor, "load", lambda _: ColumnPreprocessor())

    query = dict(track_id="seed", dimension="acoustic", dimensions=dimensions, top_k=10)
    baseline = cli.run_recommend(**query)
    assert baseline["track_id"].tolist() == ["explicit", "excluded", "partial", "last"]

    filters = RecommendationFilters(
        explicit=False, remastered=False, include_artists=(" band ",), exclude_artists=("GUEST",)
    )
    filtered = cli.run_recommend(**query, filters=filters)
    assert filtered["track_id"].tolist() == ["clean", "last"]
    assert filtered["rank"].tolist() == [1, 2]
    assert filtered.iloc[1][score_column] == baseline.iloc[-1][score_column]

    empty = cli.run_recommend(**query, filters=RecommendationFilters(remastered=True))
    assert empty.empty and score_column in empty.columns
