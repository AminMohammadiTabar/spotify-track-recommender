# Spotify Track Recommender — Project Progress & Engineering Report

**Last updated:** December 9, 2026

**Status:** Steps 1–8 and Packaging Complete

**Artifact Location:** `reports/project_progress_report.md`  
**Test Suite:** 58 automated tests passing (`pytest`)

**Package Version:** `0.2.0`  

---

## 1. Executive Summary

This report documents the ongoing engineering progress of the **Spotify Track Recommender** project. 

The system provides top-$k$ similar music recommendations across five independently scored, user-controllable similarity dimensions (**Mood**, **Acoustic**, **Rhythm**, **Harmonic**, **Genre**). The evaluation uses group-aware multi-label stratification and fits its feature transformations and indexes on Train.

Milestones completed to date:
1. **Data Cleaning & Multi-Genre Aggregation:** Pruned corrupted rows, resolved 3-layer duplicate tracks, and aggregated multi-genre songs losslessly (89,740 unique physical tracks).
2. **Text Normalization & Version Tag Extraction:** NFKC normalization, casefolding, and metadata-preserving version extraction (`live`, `remix`, `remaster`, etc.).
3. **Feature Architecture V1 & Leakage-Free Split:** 5 independent dimensions, filter/metadata isolation, and a 70/15/15 group-aware stratified split over 81,205 song groups with 0% group leakage.
4. **Step 1 (Leakage-Free Dimension Preprocessing):** Built `DimensionPreprocessor` fitted strictly on Train (62,734 tracks) with harmonic Circle of Fifths projection and multi-hot genre binarization.
5. **Step 2 (KNN & Distance Metrics Benchmarking):** Evaluated mathematically valid combinations of Euclidean, Cosine, Mahalanobis, and Jaccard distances across all 5 dimensions on 500 validation queries searching the 62,734-track catalog.
6. **Step 3 (K-Means Clustering & Candidate Pruning Evaluation):** Implemented `KMeansRecommenderEngine` and evaluated two-stage candidate retrieval across $K \in [10, 25, 50, 100]$ and probe depths $M \in [1, 2, 3]$. Quantified the cluster boundary penalty, inertia elbow curve, cluster size distribution, and multi-probe recovery.
7. **Step 4 (Density-Based Clustering Evaluation — DBSCAN & HDBSCAN):** Implemented `DensityClusteringEngine` and benchmarked density clustering across multiple epsilon and min_cluster_size values against Exact KNN ground truth. Formally identified the 3 fundamental failure modes (Supercluster Chaining, Noise Cold-Start Dilemma, Extreme Skew) and determined the architectural placement.
8. **Step 5 (Final Engine Comparison & Selection):** Formulated the head-to-head decision matrix across the 4 core criteria (Genre Consistency, Dimension Fidelity, Catalog Coverage & Cluster Balance, Latency). Established Multi-Metric Exact BLAS KNN as the primary V1 engine and Multi-Probe K-Means ($K=50, M=2$) as the scaling path.
9. **Standard Production Packaging (v0.2.0):** Modularized code into domain-focused subpackages (`data`, `features`, `engines`, `benchmarks`), registered standard console script `spotify-recommender`, exposed top-level public API, and maintained complete backward-compatibility shims.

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
  * Train: **62,734 tracks** (70.0%) across 56,742 groups.
  * Validation: **13,514 tracks** (15.0%) across 12,213 groups.
  * Test: **13,492 tracks** (15.0%) across 12,250 groups.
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
* **Key Findings:**
  * **Mahalanobis in Mood:** Achieved highest score dispersion (`Score Std = 0.0182`) and eliminated `energy`-`loudness` collinearity ($r=0.76$).
  * **Cosine Angular Saturation:** In low-dimensional continuous spaces, Cosine similarity suffered from flat scores ($\approx 0.9998$), confirming Euclidean/Mahalanobis superiority for continuous ranking.
  * **Harmonic Degeneracy:** 24 discrete states across 62k tracks means ~2,600 identical tracks per query ($\text{dist}=0$); must be combined with other signals.
  * **Genre:** Cosine and Jaccard both achieved 100% Genre Match Rate @ 10, with Cosine running 2.5x faster (0.42 ms).
* **Report:** Full technical writeup in `reports/step2_knn_metric_benchmark_report.md`.

---

## 6. Step 3: K-Means Clustering & Two-Stage Retrieval Evaluation

Implemented in `src/spotify_recommender/engines/kmeans.py` and `src/spotify_recommender/benchmarks/kmeans.py`:
* **Research Goal:** Evaluate K-Means as a first-stage candidate filter (Candidate Generation) to prune search space before second-stage ranking.
* **Cluster Geometry & Elbow Analysis:**
  * $K=10$: Inertia = $238,317$, Cluster size range = $[639, 11631]$ ($18.2\times$ ratio).
  * $K=25$: Inertia = $174,258$, Cluster size range = $[394, 5355]$ ($13.6\times$ ratio).
  * $K=50$: Inertia = $138,879$, Cluster size range = $[279, 2500]$ ($8.96\times$ ratio, **best balance**).
  * $K=100$: Inertia = $111,669$, Cluster size range = $[91, 1558]$ ($17.1\times$ ratio).
* **Boundary Effect Penalty & Multi-Probe Recovery:**
  * Single-cluster search ($M=1$): Achieves $75.5\%$ Recall@10 at $K=50$ (pruning $98\%$ of search space), meaning $\approx 24.5\%$ of true nearest neighbors are lost across cluster boundaries.
  * Multi-probe search ($M=2$): Restores Recall@10 to **$92.0\%$** while still pruning **$96\%$** of candidates ($2,509$ evaluated).
  * Multi-probe search ($M=3$): Pushes Recall@10 to **$96.5\%$** with $94\%$ candidate pruning.
* **Latency & Scale Architectural Verdict:**
  * On the 62,734-track catalog, vectorized NumPy BLAS global KNN executes in $0.73$ ms. Two-stage K-Means centroid overhead ($0.69 - 1.00$ ms) offers no latency speedup at 62k scale.
  * **Engineering Conclusion:** For V1 (62k tracks), exact BLAS KNN is optimal (100% fidelity, sub-millisecond). Two-stage K-Means ($K=50, M=2$) is verified as an indispensable scaling architecture (Inverted File / IVF) when catalog grows to $>1,000,000$ tracks.
* **Report:** Full technical writeup in `reports/step3_kmeans_evaluation_report.md`.

---

## 7. Step 4: Density-Based Clustering (DBSCAN & HDBSCAN) Evaluation

Implemented in `src/spotify_recommender/engines/density.py` and benchmarked in `src/spotify_recommender/benchmarks/density.py`:
* **Research Goal:** Investigate whether non-parametric density clustering (DBSCAN / HDBSCAN) can partition continuous music feature space or effectively generate candidate pools.
* **Empirical Findings:**
  * **DBSCAN ($\epsilon=0.8$):** Creates 18 small clusters, but **48.2% of songs are discarded as Noise (-1)** and 42.4% of queries have no valid cluster and must fall back to global search.
  * **DBSCAN ($\epsilon \ge 1.2$):** Forms a massive **Supercluster / Giant Component** containing **80.8% to 98.1% of the entire catalog**, completely defeating candidate pruning.
  * **HDBSCAN ($min\_size \in [25, 50, 100]$):** Consistently condenses into just 2 clusters where **98.4% of tracks belong to cluster 0** ($Max/Min\text{ ratio} = 126.2\times$).
* **Architectural Decision:**
  * **Rejected for Candidate Generation:** Music audio features form a continuous topological manifold rather than disjoint density islands. Density clustering either drops half the catalog (high noise) or merges everything into a giant supercluster (no candidate pruning).
  * **Retained for Outlier Detection:** Useful as an Exploratory Data Analysis (EDA) anomaly detector for discovering obscure/ambient tracks.
* **Report:** Full technical writeup in `reports/step4_density_clustering_report.md`.

---

## 8. Step 5: Final Multi-Criteria Comparison & Engine Selection

Detailed synthesis in `reports/step5_final_engine_comparison_report.md`:
* **Evaluation Matrix Across the 4 Core Engineering Criteria:**
  1. **Genre Consistency @ 10:** 100.0% match in Genre dimension (Cosine/Jaccard); 5.2%–6.6% in audio dimensions, confirming desirable dimension orthogonality.
  2. **Dimension Fidelity (Recall@10 vs Exact KNN):** Exact KNN is the 100% gold standard; Two-Stage K-Means ($M=2$) recovers 91.96% recall (and $M=3$ reaches 96.46%); DBSCAN/HDBSCAN nominal recall is distorted by supercluster collapse.
  3. **Catalog Coverage & Cluster Balance:** Exact KNN and K-Means achieve 100% catalog coverage; DBSCAN tight loses 48.2% to noise while loose collapses 80.8%–98.4% into a single supercluster (Max/Min ratio $>1,000\times$).
  4. **Latency:** Vectorized NumPy BLAS KNN executes in **0.035 – 0.421 ms**, outperforming two-stage K-Means (0.69 – 0.81 ms) and density projection (2.1 – 2.8 ms) at 62k catalog scale.
* **Architectural Decisions:**
  * **Primary V1 Engine ($\le 100\text{k}$ tracks):** **Multi-Metric Exact BLAS KNN** (Mahalanobis for Mood, Cosine for Genre, Euclidean for Acoustic/Rhythm/Harmonic).
  * **Scalability Tier ($> 1\text{M}$ tracks):** **Two-Stage Multi-Probe K-Means ($K=50, M=2$)** (prunes 96% search space with 92% recall recovery on continuous audio).
  * **Density Role:** Restricted exclusively to exploratory anomaly detection (EDA).
* **Methodological Scope & Query Sampling:**
  * **Clustering Dimension Scope:** Evaluated on the continuous audio subspace ($\text{Mood} + \text{Acoustic} + \text{Rhythm}$, $\mathbb{R}^{14}$). Discrete Harmonic (24 states) and sparse Genre (114-dim multi-hot) cannot be clustered via continuous Euclidean partitioning without mathematical degeneracy.
  * **Query Sampling:** Validation queries are sampled with multi-label genre stratification (`sample_stratified_validation_queries`), ensuring balanced coverage of all 114 genres.

---

## 9. Standard Production Packaging (Version 0.2.0)

The codebase follows professional modular architecture:
* `spotify_recommender.data`: Ingestion, text normalization, and stratified splitting.
* `spotify_recommender.features`: Schemas, Circle of Fifths projection, and zero-leakage preprocessing.
* `spotify_recommender.engines`: Multi-metric KNN (`knn.py`), Two-stage K-Means (`kmeans.py`), and Density Clustering (`density.py`).
* `spotify_recommender.benchmarks`: KNN benchmark (`knn.py`), K-Means benchmark (`kmeans.py`), and Density benchmark (`density.py`).
* **Top-Level Public API:** `from spotify_recommender import DimensionPreprocessor, DimensionKNNEngine, KMeansRecommenderEngine, DensityClusteringEngine, ...`
* **Zero Breakage:** Deprecated module aliases retained for seamless backward compatibility.
* **Console Entrypoint:** Standard executable `spotify-recommender` registered via `pyproject.toml`.
* **Makefile Integration:** `install`, `split`, `preprocess`, `benchmark`, `test`, `clean`.

---

## 10. Test Suite & Code Quality Status

* Automated tests include full-catalog ranking, weight normalization and validation, tied distances, and seed exclusion for combined recommendations.
* Zero regressions.

---

## 11. Next Steps on Project Roadmap

| Step | Activity | Target Deliverable | Status |
| :---: | :--- | :--- | :---: |
| 1 | Dimension-specific preprocessing pipeline | `features/preprocessing.py`, `step1_report.md` | **Complete** |
| 2 | KNN & Distance metrics benchmarking | `engines/knn.py`, `step2_report.md` | **Complete** |
| — | Modular production packaging (v0.2.0) | `pyproject.toml`, subpackages, CLI script | **Complete** |
| 3 | K-Means clustering evaluation (candidate filtering) | `engines/kmeans.py`, `step3_report.md` | **Complete** |
| 4 | DBSCAN / HDBSCAN density clustering evaluation | `engines/density.py`, `step4_report.md` | **Complete** |
| 5 | Final comparison table & best engine selection | `step5_final_comparison_report.md` | **Complete** |
| 6 | Multi-aspect weighted combiner & inference engine | `engines/combiner.py` | **Complete** |
| 7 | Output deduplication & filters (`explicit`, etc.) | Post-processing rules | **Complete** |
| 8 | Final evaluation on holdout Test split | [Holdout evaluation report](step8_holdout_evaluation_report.md) | **Complete** |

## 12. Step 6 — Weighted Multi-Aspect Inference

Each selected dimension scores all 62,734 Train candidates using its Step 5 metric. A candidate's percentile is the fraction of catalog tracks farther away plus half the fraction tied at its distance. Equal weights are the CLI default. Explicit non-negative weights are normalized to sum to one. The engine returns the weighted sum and each dimension's contribution. Recommendations exclude the seed ID and break score ties by ascending track ID.

For the dimension-score check in the architecture roadmap, 100 genre-stratified Validation queries were sampled with seed 42. For each query, Pearson correlations between the five percentile vectors were measured across the Train catalog and then averaged across queries.

| Dimension | Mood | Acoustic | Rhythm | Harmonic | Genre |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mood | 1.000 | 0.271 | 0.134 | 0.002 | 0.051 |
| Acoustic | 0.271 | 1.000 | 0.098 | 0.007 | 0.063 |
| Rhythm | 0.134 | 0.098 | 1.000 | 0.009 | 0.034 |
| Harmonic | 0.002 | 0.007 | 0.009 | 1.000 | 0.008 |
| Genre | 0.051 | 0.063 | 0.034 | 0.008 | 1.000 |

## 13. Step 7 — Output Deduplication and Filters

Single-dimension and multi-aspect exact retrieval now apply metadata filters to ranked Train candidates before selecting one release per song group. The rules exclude the seed's group, retain the highest-ranked eligible release per remaining group, and fill the requested top-k from those groups. Song identity uses the split's `group_id`, with normalized title and artist as the fallback for catalogs without saved group IDs.

The CLI supports explicit content, remaster status, artist inclusion, and artist exclusion. Artist matching uses individual credits, including collaborators. Filters preserve raw distances and combined scores, whose percentiles still use the full Train catalog. Regression tests cover eligible alternate releases, complete seed-group exclusion, collaborator filters, and empty results.

## 14. Step 8 — Final Holdout Evaluation

The evaluation used 500 genre-stratified queries spanning all 114 genres in the 13,492-track Test split. All seven profiles returned ten distinct song groups for every query. Equal-weight retrieval produced a 93.12% Genre Match@10 and a 91.50% mean audio percentile. With the clean and non-remastered filters, these metrics were 91.78% and 91.34%.

The full Test audit found 101 tracks that shared all 12 rounded audio features with a Train track. Four appeared in the query sample. Excluding those four changed equal-weight Genre Match@10 to 93.10%. The [holdout report](step8_holdout_evaluation_report.md) records the methodology, coverage, latency, and per-profile results.
