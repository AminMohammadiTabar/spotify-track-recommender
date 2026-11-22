.PHONY: install download prepare normalize split preprocess benchmark inspect train test clean

install:
	pip install -r requirements.txt
	pip install -e .

download:
	python -m spotify_recommender.cli download

prepare:
	python -m spotify_recommender.cli prepare

normalize:
	python -m spotify_recommender.cli normalize

split:
	python -m spotify_recommender.data.split

preprocess:
	python -m spotify_recommender.cli preprocess

benchmark:
	python -m spotify_recommender.benchmarks.knn

inspect:
	python -m spotify_recommender.cli inspect

train:
	python -m spotify_recommender.cli train

test:
	pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
