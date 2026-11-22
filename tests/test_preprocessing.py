"""Unit tests for leakage-free DimensionPreprocessor."""

import math
import numpy as np
import pandas as pd
import pytest

from spotify_recommender.preprocessing import (
    DimensionPreprocessor,
    KNOWN_TIME_SIGNATURES,
)


@pytest.fixture
def sample_train_df() -> pd.DataFrame:
    return pd.DataFrame({
        "track_id": ["t1", "t2", "t3", "t4"],
        "energy": [0.8, 0.2, 0.5, 0.9],
        "loudness": [-5.0, -15.0, -8.0, -4.0],
        "valence": [0.6, 0.1, 0.4, 0.8],
        "acousticness": [0.1, 0.9, 0.4, 0.05],
        "instrumentalness": [0.0, 0.85, 0.0, 0.02],
        "liveness": [0.12, 0.08, 0.35, 0.2],
        "speechiness": [0.05, 0.03, 0.15, 0.04],
        "tempo": [120.0, 80.0, 100.0, 140.0],
        "danceability": [0.7, 0.3, 0.5, 0.8],
        "time_signature": [4, 3, 4, 5],
        "key": [0, 7, 6, 2],  # C, G, F#, D
        "mode": [1, 0, 1, 0],
        "genres": [["pop", "rock"], ["classical"], ["rock", "metal"], ["pop"]],
    })


@pytest.fixture
def sample_val_df() -> pd.DataFrame:
    return pd.DataFrame({
        "track_id": ["v1", "v2"],
        "energy": [0.95, 0.1],
        "loudness": [-3.0, -20.0],
        "valence": [0.7, 0.2],
        "acousticness": [0.02, 0.95],
        "instrumentalness": [0.01, 0.9],
        "liveness": [0.18, 0.05],
        "speechiness": [0.08, 0.02],
        "tempo": [130.0, 75.0],
        "danceability": [0.75, 0.25],
        "time_signature": [4, 1],
        "key": [5, 11],  # F, B
        "mode": [1, 1],
        "genres": [["pop", "unknown_genre"], ["classical"]],
    })


def test_unfitted_raises_runtime_error(sample_train_df: pd.DataFrame) -> None:
    preprocessor = DimensionPreprocessor()
    with pytest.raises(RuntimeError, match="not fitted"):
        preprocessor.transform_dimension(sample_train_df, "mood")


def test_fit_and_transform_shapes(sample_train_df: pd.DataFrame) -> None:
    preprocessor = DimensionPreprocessor()
    preprocessor.fit(sample_train_df)

    mood = preprocessor.transform_dimension(sample_train_df, "mood")
    assert mood.shape == (4, 3)

    acoustic = preprocessor.transform_dimension(sample_train_df, "acoustic")
    assert acoustic.shape == (4, 4)

    rhythm = preprocessor.transform_dimension(sample_train_df, "rhythm")
    # tempo, danceability + 5 time signature categories
    assert rhythm.shape == (4, 2 + len(KNOWN_TIME_SIGNATURES))

    harmonic = preprocessor.transform_dimension(sample_train_df, "harmonic")
    assert harmonic.shape == (4, 3)

    genre = preprocessor.transform_dimension(sample_train_df, "genre")
    # unique genres in sample_train_df: pop, rock, classical, metal = 4
    assert genre.shape == (4, 4)

    all_dims = preprocessor.transform_all(sample_train_df)
    assert set(all_dims.keys()) == {"mood", "acoustic", "rhythm", "harmonic", "genre"}


def test_zero_data_leakage(sample_train_df: pd.DataFrame, sample_val_df: pd.DataFrame) -> None:
    preprocessor = DimensionPreprocessor()
    preprocessor.fit(sample_train_df)

    # Training set mean should be ~0 after transform
    mood_train = preprocessor.transform_dimension(sample_train_df, "mood")
    assert np.allclose(mood_train.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(mood_train.std(axis=0), 1.0, atol=1e-6)

    # Validation set should be transformed using train's mean and std, so its mean will NOT be 0
    mood_val = preprocessor.transform_dimension(sample_val_df, "mood")
    assert not np.allclose(mood_val.mean(axis=0), 0.0, atol=1e-2)


def test_harmonic_circle_of_fifths_geometry() -> None:
    # Test key pairs
    df_keys = pd.DataFrame({
        "key": [0, 7, 5, 6],  # C (0), G (7), F (5), F# (6)
        "mode": [1, 1, 1, 0],
    })
    harmonic = DimensionPreprocessor._encode_harmonic(
        df_keys["key"].to_numpy(), df_keys["mode"].to_numpy()
    )

    # Coords: x, y, mode
    c_xy = harmonic[0, :2]
    g_xy = harmonic[1, :2]
    f_xy = harmonic[2, :2]
    fsharp_xy = harmonic[3, :2]

    # C and G are adjacent on circle of fifths (30 deg apart)
    dist_c_g = np.linalg.norm(c_xy - g_xy)
    expected_step_dist = 2.0 * math.sin(math.radians(15.0))
    assert math.isclose(dist_c_g, expected_step_dist, abs_tol=1e-4)

    # C and F are also 1 step away (30 deg counterclockwise)
    dist_c_f = np.linalg.norm(c_xy - f_xy)
    assert math.isclose(dist_c_f, expected_step_dist, abs_tol=1e-4)

    # C and F# are diameter opposites on circle of fifths (180 deg)
    dist_c_fsharp = np.linalg.norm(c_xy - fsharp_xy)
    assert math.isclose(dist_c_fsharp, 2.0, abs_tol=1e-4)

    # Mode values: Major -> +1.0, Minor -> -1.0
    assert harmonic[0, 2] == 1.0
    assert harmonic[3, 2] == -1.0


def test_unseen_genre_handling(sample_train_df: pd.DataFrame, sample_val_df: pd.DataFrame) -> None:
    preprocessor = DimensionPreprocessor()
    preprocessor.fit(sample_train_df)

    genre_val = preprocessor.transform_dimension(sample_val_df, "genre")
    assert genre_val.shape == (2, len(preprocessor.genre_classes_))
    # 'unknown_genre' in v1 should simply be ignored without error,
    # while 'pop' is recognized (index where class is 'pop')
    pop_idx = preprocessor.genre_classes_.index("pop")
    assert genre_val[0, pop_idx] == 1.0


def test_save_and_load_roundtrip(tmp_path, sample_train_df: pd.DataFrame) -> None:
    preprocessor = DimensionPreprocessor()
    preprocessor.fit(sample_train_df)

    filepath = tmp_path / "preprocessor.joblib"
    preprocessor.save(filepath)

    loaded = DimensionPreprocessor.load(filepath)
    assert loaded.is_fitted

    orig_mood = preprocessor.transform_dimension(sample_train_df, "mood")
    loaded_mood = loaded.transform_dimension(sample_train_df, "mood")
    assert np.allclose(orig_mood, loaded_mood)
