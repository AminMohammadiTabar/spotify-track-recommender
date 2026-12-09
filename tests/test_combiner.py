import numpy as np
import pandas as pd
import pytest

from spotify_recommender.engines.combiner import MultiAspectRecommender


class ColumnPreprocessor:
    def transform_dimension(self, tracks, dimension):
        return tracks[[dimension]].to_numpy()


@pytest.fixture
def catalog():
    return pd.DataFrame({
        "track_id": ["acoustic", "rhythm", "balanced", "middle", "far", "far-2"],
        "acoustic": [0, 10, 1, 5, 20, 20],
        "rhythm": [10, 0, 1, 5, 20, 20],
    })


def test_combiner_uses_catalog_percentiles_before_selecting_top_k(catalog):
    engine = MultiAspectRecommender(ColumnPreprocessor(), ["acoustic", "rhythm"]).fit(catalog)
    query = pd.DataFrame({"track_id": ["seed"], "acoustic": [0], "rhythm": [0]})

    scores = engine.score_catalog(query)
    assert engine.recommend(query, top_k=1).index.tolist() == ["balanced"]
    assert engine.recommend(query, top_k=1, weights={"acoustic": 7, "rhythm": 3}).index.tolist() == [
        "acoustic"
    ]
    assert scores.loc["balanced", "score"] == pytest.approx(0.75)
    assert scores.loc["far", "score"] == scores.loc["far-2", "score"]
    np.testing.assert_allclose(scores["score"], scores.iloc[:, 1:].sum(axis=1))


def test_recommend_omits_seed_and_orders_equal_scores_by_track_id(catalog):
    engine = MultiAspectRecommender(ColumnPreprocessor(), ["acoustic"]).fit(catalog.iloc[::-1])
    result = engine.recommend(catalog.iloc[[0]], top_k=10)
    assert result.index.tolist() == ["balanced", "middle", "rhythm", "far", "far-2"]


@pytest.mark.parametrize("weights", [
    {"acoustic": 0, "rhythm": 0},
    {"acoustic": -1},
    {"acoustic": float("nan")},
    {"acoustic": float("inf")},
    {"genre": 1},
])
def test_invalid_weights(catalog, weights):
    engine = MultiAspectRecommender(ColumnPreprocessor(), ["acoustic", "rhythm"]).fit(catalog)
    with pytest.raises(ValueError, match="Weights"):
        engine.recommend(catalog.iloc[[0]], weights=weights)
