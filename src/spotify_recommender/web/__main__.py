"""Start the recommender's web service."""

import argparse

from waitress import serve

from . import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the recommender UI and JSON API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    app = create_app()
    print(f"Serving the recommender on http://{args.host}:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
