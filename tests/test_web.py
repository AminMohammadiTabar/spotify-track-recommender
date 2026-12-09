import pandas as pd
import pytest

pytest.importorskip("flask")
pytest.importorskip("pystache")

from spotify_recommender.web import create_app
from spotify_recommender.web.service import RecommendationService


SEED = "A" * 22
MATCH = "C" * 22


class ColumnPreprocessor:
    def transform_dimension(self, tracks, dimension):
        return tracks[["feature"]].to_numpy()


@pytest.fixture
def client():
    catalog = pd.DataFrame({
        "track_id": [SEED, "B" * 22, MATCH, "D" * 22],
        "track_name": ["Northern Lights", "Alternate Release", "Dawn", "Midnight"],
        "artists": ["Flora", "Flora", "Luna", "Noir"],
        "album_name": ["First", "First", "Second", "Third"],
        "genres": ["ambient", "ambient", "ambient", "rock"],
        "group_id": ["seed", "seed", "match", "other"],
        "split": ["train", "train", "train", "train"],
        "explicit": [False, False, False, True],
        "is_remastered": [False, False, False, False],
        "feature": [0, 0, 1, 2],
    })
    return create_app(RecommendationService(catalog, ColumnPreprocessor())).test_client()


def test_html_and_track_search(client):
    html = client.get("/").get_data(as_text=True)
    assert '<html lang="fa" dir="rtl">' in html
    assert "ارزیابی مدل روی Test" not in html
    assert client.get("/static/app.js").status_code == 200
    for query in ["northern flora", f"https://open.spotify.com/track/{SEED}?si=demo"]:
        response = client.get("/api/v1/tracks", query_string={"q": query})
        assert response.get_json()["tracks"][0]["track_id"] == SEED


def test_recommendations_return_filtered_tracks_and_request_metrics(client):
    body = {"track_id": SEED, "top_k": 2, "weights": {"acoustic": 1}, "filters": {"explicit": False}}
    response = client.post("/api/v1/recommendations", json=body)
    assert response.status_code == 200
    result = response.get_json()
    assert [item["track_id"] for item in result["recommendations"]] == [MATCH]
    item = result["recommendations"][0]
    assert sum(item["contributions"].values()) == pytest.approx(item["score"])
    assert result["metrics"]["requested"] == 2
    assert result["metrics"]["returned"] == 1
    assert result["metrics"]["genre_match_rate"] == 1
    assert result["metrics"]["mean_genre_jaccard"] == 1

    body["filters"] = {"include_artists": ["Missing artist"]}
    result = client.post("/api/v1/recommendations", json=body).get_json()
    assert result["recommendations"] == []
    assert result["metrics"]["genre_match_rate"] is None


@pytest.mark.parametrize(("body", "status"), [
    ({"track_id": SEED, "weights": {"mood": 0}}, 400),
    ({"track_id": SEED, "filters": {"explicit": "false"}}, 400),
    ({"track_id": SEED, "top_k": 51}, 400),
    ({"track_id": "Z" * 22}, 404),
])
def test_api_validation_returns_json_errors(client, body, status):
    response = client.post("/api/v1/recommendations", json=body)
    assert response.status_code == status
    assert response.get_json()["error"]["message"]
