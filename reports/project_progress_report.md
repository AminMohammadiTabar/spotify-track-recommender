# Spotify Track Recommender — Project Progress & Engineering Report

**Date:** November 2026  
**Status:** Step 1 (Preprocessing), Step 2 (KNN & Distance Metrics) & Production Packaging (v0.2.0) Complete  
**Artifact Location:** `reports/project_progress_report.md`  
**Test Suite:** 37 automated tests passing (`pytest`)  
**Package Version:** `0.2.0`  

---

## 1. Executive Summary

This report documents the ongoing engineering progress of the **Spotify Track Recommender** project. 

The system provides top-$k$ similar music recommendations across five independent, user-controllable similarity dimensions (**Mood**, **Acoustic**, **Rhythm**, **Harmonic**, **Genre**). The project follows strict machine learning best practices: zero data leakage, group-aware multi-label stratified data splitting, dimension-specific feature transformations, empirical benchmarking of similarity algorithms, and production-grade Python package modularity.

Milestones completed to date:
1. **Data Cleaning & Multi-Genre Aggregation:** Pruned corrupted rows, resolved 3-layer duplicate tracks, and aggregated multi-genre songs losslessly (89,740 unique physical tracks).
2. **Text Normalization & Version Tag Extraction:** NFKC normalization, casefolding, and metadata-preserving version extraction (`live`, `remix`, `remaster`, etc.).
3. **Feature Architecture V1 & Leakage-Free Split:** 5 independent dimensions, filter/metadata isolation, and a 70/15/15 group-aware stratified split over 81,205 song groups with 0% group leakage.
4. **Step 1 (Leakage-Free Dimension Preprocessing):** Built `DimensionPreprocessor` fitted strictly on Train (62,734 tracks) with harmonic Circle of Fifths projection and multi-hot genre binarization.
5. **Step 2 (KNN & Distance Metrics Benchmarking):** Evaluated mathematically valid combinations of Euclidean, Cosine, Mahalanobis, and Jaccard distances across all 5 dimensions on 500 validation queries searching the 62,734-track catalog.
6. **Standard Production Packaging (v0.2.0):** Modularized code into domain-focused subpackages (`data`, `features`, `engines`, `benchmarks`), registered standard console script `spotify-recommender`, exposed top-level public API, and maintained complete backward-compatibility shims.

---

## 2. Dataset Profiling & Cleaning Milestones

* **Raw Dataset:** Kaggle (`maharshipandya/-spotify-tracks-dataset`), 114,000 rows × 21 columns (~20 MB), 114 genres.
* **Corrupted Record Pruned:** Exactly one record had null metadata and `duration_ms == 0` (index `65900`, `track_id: 1kR4gIb7nGxHPI3D2ifs59`). Clean baseline: 113,999 rows.
* **Ambient Audio Validation:** 157 tracks with `tempo == 0` and `danceability == 0` verified as legitimate unmetered ambient and sleep soundscapes.
* **Duplicate Track Resolution:**
  * **Exact Duplicates:** 450 redundant duplicate rows dropped.
  * **Multi-Genre Aggregation:** 24,259 cross-genre duplicate track IDs aggregated by unique `track_id` into `data/processed/tracks_aggregated.csv` (89,740 tracks; 16,299 multi-genre tracks).
  * **Title + Artist Duplicates:** Preserved as alternate releases; grouped via `group_id` for leakage prevention.
* **Feature Engineering (`is_remastered`):** Regex pattern `(?i)\bremaster(?:ed)?\b` identified 1,601 remastered tracks.

---

## 3. Architecture V1 & Data Split

* **Feature Architecture V1:** Decoupled into 5 independent similarity dimensions; filters (`explicit`, `artists`, `is_remastered`) and metadata (`popularity`, `duration_ms`) strictly isolated from similarity calculations.
* **Group-Aware Multi-Label Stratified Split:**
  * Train: **62,734 tracks** (70.0%) across 56,843 groups.
  * Validation: **13,514 tracks** (15.0%) across 12,181 groups.
  * Test: **13,492 tracks** (15.0%) across 12,181 groups.
  * Zero group leakage; all 114 genres present in all splits with mean deviation $<0.07\%$.
  * Artifacts: `data/processed/split_assignments.csv` and `data/processed/split_genre_distribution.csv`.

---

## 4. Step 1: Leakage-Free Preprocessing Pipeline

Implemented in `src/spotify_recommender/features/preprocessing.py` and serialized to `models/dimension_preprocessor.joblib`:
* **Zero Leakage Rule:** Scalers (`StandardScaler`), encoders (`OneHotEncoder`), and vocabularies (`MultiLabelBinarizer`) are fitted **strictly on the 62,734 training tracks**.
* **Mood ($\mathbb{R}^3$):** `energy`, `loudness`, `valence` standardized to zero mean, unit variance.
* **Acoustic ($\mathbb{R}^4$):** `acousticness`, `instrumentalness`, `liveness`, `speechiness` standardized to balance skewed distributions.
* **Rhythm ($\mathbb{R}^7$):** Standardized `tempo` and `danceability` + one-hot encoded `time_signature` ($\{0, 1, 3, 4, 5\}$).
* **Harmonic ($\mathbb{R}^3$):** Continuous projection onto the **Circle of Fifths**:
  $$\text{fifths\_pos} = (7 \times \text{key}) \pmod{12}, \quad (x, y) = (\cos\theta, \sin\theta), \quad \text{mode\_norm} = 2 \times \text{mode} - 1.0$$
* **Genre ($\mathbb{R}^{114}$):** Multi-hot binary vector over 114 training genre classes.
* **Report:** Full technical writeup in `reports/step1_dimension_preprocessing_report.md`.

---

## 5. Step 2: KNN & Distance Metrics Benchmarking

Implemented in `src/spotify_recommender/engines/knn.py` and `src/spotify_recommender/benchmarks/knn.py`:
* **Evaluation Setup:** 500 stratified Validation queries evaluated across all 62,734 Train candidate tracks.
* **Key Results:**

| Dimension | Metric | Genre Match @10 (%) | Mean Similarity | Score Std @10 | Latency (ms/query) | Status / Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Mood** | Mahalanobis | **5.84%** | 0.918 | **0.0182** | **0.039 ms** | **Best:** Eliminates loudness-energy collinearity ($r=0.76$). |
| **Mood** | Euclidean | 5.76% | 0.930 | 0.0156 | 0.041 ms | Good baseline. |
| **Mood** | Cosine | 4.32% | 1.000 | 0.0001 | 0.494 ms | Suboptimal: Angular saturation (flat scores). |
| **Acoustic** | Cosine | **6.62%** | 0.999 | 0.0006 | 0.447 ms | Strong timbre balance. |
| **Acoustic** | Euclidean | 6.22% | 0.913 | **0.0164** | **0.037 ms** | Excellent dynamic range. |
| **Acoustic** | Mahalanobis | 6.40% | 0.912 | 0.0165 | 0.036 ms | Stable decorrelation. |
| **Rhythm** | Euclidean | 5.16% | 0.976 | **0.0082** | **0.035 ms** | **Best:** Direct BPM proximity and meter match. |
| **Rhythm** | Cosine | 5.28% | 1.000 | 0.0001 | 0.414 ms | Angular saturation. |
| **Harmonic** | Euclidean | 1.94% | 1.000 | 0.0000 | **0.058 ms** | Discrete degeneracy: ~2,600 identical tracks per query. Must be combined with other signals. |
| **Genre** | Cosine | **100.0%** | **0.995** | 0.0029 | **0.421 ms** | **Best:** 100% precision, 2.5x faster than Jaccard. |
| **Genre** | Jaccard | **100.0%** | 0.991 | **0.0051** | 1.063 ms | Valid set overlap metric. |

* **Report:** Full technical writeup in `reports/step2_knn_metric_benchmark_report.md`.

---

## 6. Standard Production Packaging (Version 0.2.0)

To transition from experimental scripts to a modular software product, the codebase was structured into domain subpackages:
* `spotify_recommender.data`: Ingestion, text normalization, and stratified splitting.
* `spotify_recommender.features`: Schemas, Circle of Fifths projection, and zero-leakage preprocessing.
* `spotify_recommender.engines`: Dimension-specific neighbor indexing across 4 metrics.
* `spotify_recommender.benchmarks`: Empirical evaluation runners.
* **Top-Level Public API:** `from spotify_recommender import DimensionPreprocessor, DimensionKNNEngine, ...`
* **Zero Breakage:** Deprecated module aliases retained for seamless backward compatibility.
* **Console Entrypoint:** Standard executable `spotify-recommender` registered via `pyproject.toml`.
* **Makefile Integration:** `install`, `split`, `preprocess`, `benchmark`, `test`, `clean`.

---

## 7. Test Suite & Code Quality Status

* Automated tests: **37 passing unit tests** across 6 test modules (`test_feature_schema.py`, `test_features.py`, `test_normalization.py`, `test_split.py`, `test_preprocessing.py`, `test_knn_engine.py`).
* Execution time: $\approx 5.3$ seconds.
* Zero regressions.

---

## 8. Next Steps on Project Roadmap

| Step | Activity | Target Deliverable | Status |
| :---: | :--- | :--- | :---: |
| 1 | Dimension-specific preprocessing pipeline | `features/preprocessing.py`, `step1_report.md` | **Complete** |
| 2 | KNN & Distance metrics benchmarking | `engines/knn.py`, `step2_report.md` | **Complete** |
| — | Modular production packaging (v0.2.0) | `pyproject.toml`, subpackages, CLI script | **Complete** |
| 3 | K-Means clustering evaluation (candidate filtering) | `engines/kmeans.py`, `step3_report.md` | **Next Up** |
| 4 | DBSCAN / HDBSCAN density clustering evaluation | `engines/density.py`, `step4_report.md` | Planned |
| 5 | Multi-aspect weighted combiner & inference engine | `engines/combiner.py` | Planned |
| 6 | Output deduplication & filters (`explicit`, etc.) | Post-processing rules | Planned |
| 7 | Final evaluation on Test split | Comprehensive benchmark | Planned |
