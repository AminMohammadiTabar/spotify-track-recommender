"""Dimension-specific preprocessing pipeline preventing data leakage.

All scalers, encoders, and vocabularies are fitted strictly on the
training split and used downstream to transform candidates, validation,
and test sets without data leakage.

Five Independent Similarity Dimensions:
1. Mood:
   Continuous features (energy, loudness, valence) standardized with
   StandardScaler fitted on Train.
2. Acoustic:
   Continuous features (acousticness, instrumentalness, liveness, speechiness)
   standardized with StandardScaler fitted on Train.
3. Rhythm:
   Continuous features (tempo, danceability) standardized with StandardScaler,
   combined with OneHotEncoded meter (time_signature) with known classes [0, 1, 3, 4, 5].
4. Harmonic:
   Circular pitch class (key 0-11) projected onto the Circle of Fifths:
     theta = 2 * pi * ((7 * key) % 12) / 12
     (x, y) = (cos(theta), sin(theta))
   Combined with normalized mode (-1 for minor, +1 for major).
5. Genre:
   Multi-label genre set transformed into multi-hot binary vectors via
   MultiLabelBinarizer fitted strictly on Train genre vocabulary.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

from .feature_schema import SIMILARITY_DIMENSIONS
from .normalization import normalize_genre_list


KNOWN_TIME_SIGNATURES = [0, 1, 3, 4, 5]
CIRCLE_OF_FIFTHS_MULTIPLIER = 7


class DimensionPreprocessor:
    """Preprocesses music features independently per similarity dimension.

    Ensures zero data leakage by fitting all scalers and encoders exclusively
    on the training split.
    """

    def __init__(self) -> None:
        self.is_fitted: bool = False
        self.mood_scaler = StandardScaler()
        self.acoustic_scaler = StandardScaler()
        self.rhythm_scaler = StandardScaler()
        self.time_sig_encoder = OneHotEncoder(
            categories=[KNOWN_TIME_SIGNATURES],
            sparse_output=False,
            handle_unknown="ignore",
        )
        self.genre_binarizer = MultiLabelBinarizer()
        self.genre_classes_: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "DimensionPreprocessor":
        """Fit all transformers strictly using the training split.

        Parameters
        ----------
        train_df : pd.DataFrame
            DataFrame containing training track records. Must contain all
            dimension features and 'genres'.

        Returns
        -------
        DimensionPreprocessor
            The fitted preprocessor instance.
        """
        # 1. Mood: energy, loudness, valence
        mood_cols = ["energy", "loudness", "valence"]
        self.mood_scaler.fit(train_df[mood_cols].astype(float))

        # 2. Acoustic: acousticness, instrumentalness, liveness, speechiness
        acoustic_cols = ["acousticness", "instrumentalness", "liveness", "speechiness"]
        self.acoustic_scaler.fit(train_df[acoustic_cols].astype(float))

        # 3. Rhythm: tempo, danceability, time_signature
        rhythm_num_cols = ["tempo", "danceability"]
        self.rhythm_scaler.fit(train_df[rhythm_num_cols].astype(float))
        self.time_sig_encoder.fit(train_df[["time_signature"]].astype(int))

        # 4. Harmonic: key (circle of fifths) and mode are deterministic transforms,
        # no parameters need fitting, but we validate input ranges.
        valid_keys = train_df["key"].dropna().unique()
        if not set(valid_keys).issubset(set(range(12))):
            invalid = set(valid_keys) - set(range(12))
            raise ValueError(f"Found unexpected key values outside 0-11: {invalid}")

        # 5. Genre: MultiLabelBinarizer fitted strictly on train genres
        train_genres = train_df["genres"].map(normalize_genre_list)
        self.genre_binarizer.fit(train_genres)
        self.genre_classes_ = [str(c) for c in self.genre_binarizer.classes_]

        self.is_fitted = True
        return self

    def transform_dimension(self, df: pd.DataFrame, dimension: str) -> np.ndarray:
        """Transform features for a single similarity dimension.

        Parameters
        ----------
        df : pd.DataFrame
            Input tracks DataFrame.
        dimension : str
            One of 'mood', 'acoustic', 'rhythm', 'harmonic', 'genre'.

        Returns
        -------
        np.ndarray
            Transformed feature matrix of shape (n_samples, n_dimension_features),
            dtype float64.
        """
        self._check_fitted()
        dim = dimension.lower().strip()

        if dim == "mood":
            cols = ["energy", "loudness", "valence"]
            return self.mood_scaler.transform(df[cols].astype(float))

        elif dim == "acoustic":
            cols = ["acousticness", "instrumentalness", "liveness", "speechiness"]
            return self.acoustic_scaler.transform(df[cols].astype(float))

        elif dim == "rhythm":
            num_part = self.rhythm_scaler.transform(df[["tempo", "danceability"]].astype(float))
            cat_part = self.time_sig_encoder.transform(df[["time_signature"]].astype(int))
            return np.hstack([num_part, cat_part])

        elif dim == "harmonic":
            return self._encode_harmonic(df["key"].to_numpy(), df["mode"].to_numpy())

        elif dim == "genre":
            genres_series = df["genres"].map(normalize_genre_list)
            return self.genre_binarizer.transform(genres_series).astype(np.float64)

        else:
            valid = [d.name for d in SIMILARITY_DIMENSIONS]
            raise ValueError(f"Unknown similarity dimension '{dimension}'. Valid: {valid}")

    def transform_all(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Transform features for all 5 dimensions.

        Returns
        -------
        dict[str, np.ndarray]
            Mapping from dimension name to transformed numpy array.
        """
        self._check_fitted()
        return {
            dim.name: self.transform_dimension(df, dim.name)
            for dim in SIMILARITY_DIMENSIONS
        }

    def feature_names_for_dimension(self, dimension: str) -> list[str]:
        """Get the descriptive feature column names for a transformed dimension."""
        self._check_fitted()
        dim = dimension.lower().strip()
        if dim == "mood":
            return ["energy", "loudness", "valence"]
        elif dim == "acoustic":
            return ["acousticness", "instrumentalness", "liveness", "speechiness"]
        elif dim == "rhythm":
            sig_names = [f"time_sig_{k}" for k in KNOWN_TIME_SIGNATURES]
            return ["tempo", "danceability"] + sig_names
        elif dim == "harmonic":
            return ["key_circle_x", "key_circle_y", "mode_norm"]
        elif dim == "genre":
            return self.genre_classes_
        else:
            raise ValueError(f"Unknown similarity dimension '{dimension}'")

    @staticmethod
    def _encode_harmonic(keys: np.ndarray, modes: np.ndarray) -> np.ndarray:
        """Encode key onto the circle of fifths and normalize mode."""
        keys = np.asarray(keys, dtype=int)
        modes = np.asarray(modes, dtype=float)

        # Circle of fifths angle: step = (key * 7) % 12
        fifths_pos = (keys * CIRCLE_OF_FIFTHS_MULTIPLIER) % 12
        thetas = 2.0 * math.pi * (fifths_pos / 12.0)

        circle_x = np.cos(thetas)
        circle_y = np.sin(thetas)

        # Mode normalized: Major (1) -> +1.0, Minor (0) -> -1.0
        mode_norm = 2.0 * modes - 1.0

        return np.column_stack([circle_x, circle_y, mode_norm])

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("DimensionPreprocessor is not fitted. Call fit(train_df) first.")

    def save(self, path: Path | str) -> None:
        """Save fitted preprocessor to disk."""
        self._check_fitted()
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)

    @classmethod
    def load(cls, path: Path | str) -> "DimensionPreprocessor":
        """Load fitted preprocessor from disk."""
        target_path = Path(path)
        if not target_path.exists():
            raise FileNotFoundError(f"Preprocessor file not found at: {target_path}")
        loaded = joblib.load(target_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Loaded object is {type(loaded)}, expected {cls}")
        return loaded


def fit_and_save_preprocessor(
    normalized_path: Path | str,
    split_path: Path | str,
    output_path: Path | str,
) -> DimensionPreprocessor:
    """Load normalized tracks and split assignments, fit preprocessor on train only, and save."""
    norm_path = Path(normalized_path)
    s_path = Path(split_path)
    out_path = Path(output_path)

    print(f"Loading normalized data from: {norm_path}")
    df = pd.read_csv(norm_path)
    print(f"Loading split assignments from: {s_path}")
    splits = pd.read_csv(s_path)

    merged = df.merge(splits[["track_id", "split"]], on="track_id")
    train_df = merged[merged["split"] == "train"].copy()
    val_df = merged[merged["split"] == "validation"].copy()
    test_df = merged[merged["split"] == "test"].copy()

    print(f"Total tracks: {len(merged):,} (Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,})")
    print("Fitting DimensionPreprocessor strictly on Train split...")

    preprocessor = DimensionPreprocessor()
    preprocessor.fit(train_df)

    # Validation checks
    print("\n--- Dimension Summary ---")
    for dim in SIMILARITY_DIMENSIONS:
        names = preprocessor.feature_names_for_dimension(dim.name)
        train_feat = preprocessor.transform_dimension(train_df, dim.name)
        val_feat = preprocessor.transform_dimension(val_df, dim.name)
        test_feat = preprocessor.transform_dimension(test_df, dim.name)
        print(f"Dimension '{dim.name}': {train_feat.shape[1]} features | Train shape: {train_feat.shape} | Val: {val_feat.shape} | Test: {test_feat.shape}")
        if dim.name != "genre":
            print(f"   Features: {names}")
        else:
            print(f"   Genres vocabulary count: {len(names)} classes (e.g. {names[:5]}...)")

    preprocessor.save(out_path)
    print(f"\nFitted preprocessor successfully saved to: {out_path}")
    return preprocessor


def main() -> None:
    import argparse
    from .config import PREPROCESSOR_PATH, PROCESSED_NORMALIZED_PATH, SPLIT_ASSIGNMENTS_PATH

    parser = argparse.ArgumentParser(description="Fit leakage-free DimensionPreprocessor on Train split")
    parser.add_argument("--normalized", default=str(PROCESSED_NORMALIZED_PATH))
    parser.add_argument("--splits", default=str(SPLIT_ASSIGNMENTS_PATH))
    parser.add_argument("--output", default=str(PREPROCESSOR_PATH))
    args = parser.parse_args()

    fit_and_save_preprocessor(args.normalized, args.splits, args.output)


if __name__ == "__main__":
    main()
