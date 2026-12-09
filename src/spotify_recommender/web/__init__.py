"""Flask application serving the Mustache interface and JSON API."""

from math import isfinite
from pathlib import Path

import pystache
from flask import Flask, jsonify, request, url_for
from werkzeug.exceptions import HTTPException

from ..engines import RecommendationFilters
from ..features.schema import dimension_names
from .service import RecommendationService, track_reference


DIMENSION_LABELS = {
    "mood": "حال‌وهوا", "acoustic": "آکوستیک", "rhythm": "ریتم",
    "harmonic": "هارمونی", "genre": "ژانر",
}
FILTER_KEYS = ("explicit", "remastered", "include_artists", "exclude_artists")


def parse_recommendation(body: object) -> tuple[str, int, dict[str, float] | None, RecommendationFilters]:
    if not isinstance(body, dict) or set(body) - {"track_id", "top_k", "weights", "filters"}:
        raise ValueError("Provide a JSON object with track_id and optional top_k, weights, and filters.")
    reference = body.get("track_id")
    track_id = track_reference(reference) if isinstance(reference, str) else None
    if track_id is None:
        raise ValueError("track_id must be a Spotify track ID, URL or URI.")

    top_k = body.get("top_k", 10)
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise ValueError("top_k must be an integer between 1 and 50.")
    weights = body.get("weights")
    if weights is not None:
        if not isinstance(weights, dict) or set(weights) - set(dimension_names()):
            raise ValueError("weights must be an object keyed by similarity dimension.")
        try:
            valid = all(
                type(value) in (int, float) and value >= 0 and isfinite(value)
                for value in weights.values()
            )
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Each weight must be a finite non-negative number.")
        if not any(weights.values()):
            raise ValueError("At least one weight must be positive.")

    raw_filters = body.get("filters", {})
    if not isinstance(raw_filters, dict) or set(raw_filters) - set(FILTER_KEYS):
        raise ValueError("filters accepts explicit, remastered, include_artists, and exclude_artists.")
    filters = {}
    for name in FILTER_KEYS[:2]:
        value = raw_filters.get(name)
        if value is not None and type(value) is not bool:
            raise ValueError(f"{name} must be a boolean or null.")
        filters[name] = value
    for name in FILTER_KEYS[2:]:
        artists = raw_filters.get(name, [])
        if not isinstance(artists, list) or len(artists) > 20 or any(
            not isinstance(artist, str) or not 0 < len(artist.strip()) <= 150 for artist in artists
        ):
            raise ValueError(f"{name} must contain up to 20 non-empty artist names.")
        filters[name] = tuple(artist.strip() for artist in artists)
    return track_id, top_k, weights, RecommendationFilters(**filters)


def create_app(service: RecommendationService | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16_384
    recommender = RecommendationService.load() if service is None else service
    template = (Path(__file__).parent / "templates" / "index.mustache").read_text(encoding="utf-8")

    @app.get("/")
    def index():
        return pystache.render(template, {
            "dimensions": [{"key": key, "label": value} for key, value in DIMENSION_LABELS.items()],
            "stylesheet": url_for("static", filename="app.css"),
            "script": url_for("static", filename="app.js"),
            "search_url": url_for("search_tracks"),
            "recommend_url": url_for("recommend"),
        })

    @app.get("/api/v1/tracks")
    def search_tracks():
        query = request.args.get("q", "").strip()
        limit = request.args.get("limit", "8")
        if not query or len(query) > 200 or limit not in {str(n) for n in range(1, 31)}:
            return api_error("invalid_request", "Use a query of 1–200 characters and a limit of 1–30.", 400)
        try:
            return jsonify(tracks=recommender.search(query, int(limit)))
        except ValueError:
            return api_error("invalid_request", "The track URL is malformed.", 400)

    @app.post("/api/v1/recommendations")
    def recommend():
        try:
            track_id, top_k, weights, filters = parse_recommendation(request.get_json())
        except ValueError as error:
            return api_error("invalid_request", str(error), 400)
        if track_id not in recommender.catalog.index:
            return api_error("track_not_found", "The track is absent from the local catalog.", 404)
        return jsonify(recommender.recommend(track_id, top_k, weights, filters))

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            response = error.get_response()
            response.set_data(app.json.dumps({"error": {
                "code": error.name.lower().replace(" ", "_"), "message": error.description,
            }}))
            response.mimetype = "application/json"
            return response
        return error

    return app


def api_error(code: str, message: str, status: int):
    return jsonify(error={"code": code, "message": message}), status
