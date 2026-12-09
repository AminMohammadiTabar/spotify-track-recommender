# Spotify Track Recommender

A production-grade, multi-aspect music recommendation system built on the **Spotify Tracks Dataset** (89,740 unique physical tracks across 114 genres).

The system decouples music similarity into five independent, user-controllable dimensions (**Mood**, **Acoustic**, **Rhythm**, **Harmonic**, and **Genre**), strictly prevents data leakage across a group-aware multi-label stratified data split, and selects optimal distance metrics and retrieval paradigms through rigorous empirical benchmarking.

---

## 1. System Architecture & Similarity Dimensions

```mermaid
graph TD
    Query[Query Track ID] --> Preproc[DimensionPreprocessor Zero-Leakage]
    
    subgraph Dimensions [5 Independent Similarity Dimensions]
        Preproc --> D1["1. Mood (R^3): Energy, Loudness, Valence"]
        Preproc --> D2["2. Acoustic (R^4): Acousticness, Instrumentalness, Liveness, Speechiness"]
        Preproc --> D3["3. Rhythm (R^7): Tempo, Danceability, Time Signature (One-Hot)"]
        Preproc --> D4["4. Harmonic (R^3): Circle of Fifths (cos θ, sin θ) + Mode"]
        Preproc --> D5["5. Genre (R^114): Multi-Hot Binarized Genre Vector"]
    end
    
    D1 --> M1["Mahalanobis Distance (Decorrelates Loudness-Energy r=0.76)"]
    D2 --> M2["Standardized Euclidean Distance"]
    D3 --> M3["Standardized Euclidean Distance"]
    D4 --> M4["Circle of Fifths Harmonic Euclidean Distance"]
    D5 --> M5["Multi-Hot Cosine Distance (100% Genre Fidelity)"]
    
    M1 & M2 & M3 & M4 & M5 --> Combiner["Multi-Aspect Recommender Engine"]
    Combiner --> TopK["Top-K Recommendations (Filtered and Deduplicated)"]
```

### The 5 Similarity Dimensions

1. **Mood ($\mathbb{R}^3$):** `energy`, `loudness`, `valence`. Standardized; Mahalanobis distance removes linear collinearity between volume and intensity.
2. **Acoustic ($\mathbb{R}^4$):** `acousticness`, `instrumentalness`, `liveness`, `speechiness`. Standardized continuous acoustic profile.
3. **Rhythm ($\mathbb{R}^7$):** Standardized `tempo` and `danceability` + one-hot encoded `time_signature` ($\{0, 1, 3, 4, 5\}$).
4. **Harmonic ($\mathbb{R}^3$):** Continuous projection onto the **Circle of Fifths**:
   $$\text{fifths\_pos} = (7 \times \text{key}) \pmod{12}, \quad (x, y) = (\cos\theta, \sin\theta), \quad \text{mode\_norm} = 2 \times \text{mode} - 1.0$$
   Keys with harmonic compatibility (e.g. C Major and G Major) are adjacent ($\Delta\theta = 30^\circ$); antipodal keys are at $180^\circ$.
5. **Genre ($\mathbb{R}^{114}$):** Multi-hot binary indicator over 114 training genre classes. Evaluated via Cosine distance.

*Metadata isolation:* Popularity, duration, explicit flag, and artist names are isolated from similarity metrics and used exclusively for post-filtering and deduplication.

---

## 2. Project Structure

```text
spotify_track_recommender/
├── data/
│   ├── raw/                 # Raw Kaggle CSV dataset (ignored in Git)
│   └── processed/           # Processed datasets (tracked in Git)
│       ├── tracks_aggregated.csv  # Lossless multi-genre aggregated tracks (89,740 tracks)
│       ├── tracks_normalized.csv  # Text-normalized catalog with version tags
│       ├── split_assignments.csv  # Group-aware stratified split assignments
│       └── split_genre_distribution.csv  # Genre balance verification report
├── models/                  # Serialized preprocessors and whitening matrices
│   └── dimension_preprocessor.joblib
├── reports/                 # Empirical benchmarking reports & figures
│   ├── duplicate_track_feature_analysis.md      # Deep dive on title+artist duplicates
│   ├── similarity_architecture_and_split_report.md  # V1 similarity architecture & data split
│   ├── step1_dimension_preprocessing_report.md  # Zero-leakage dimension preprocessing report
│   ├── step2_knn_metric_benchmark_report.md     # KNN & distance metrics benchmark report
│   ├── step3_kmeans_evaluation_report.md        # K-Means clustering & candidate pruning report
│   ├── step4_density_clustering_report.md       # DBSCAN & HDBSCAN density clustering report
│   ├── step5_final_engine_comparison_report.md  # Final multi-criteria engine selection report
│   └── project_progress_report.md               # Milestone tracking & executive summary
├── src/
│   └── spotify_recommender/
│       ├── __init__.py      # Package entry & public API exports
│       ├── config.py        # Project root, paths, and global configurations
│       ├── cli.py           # Unified Command-Line Interface (spotify-recommender)
│       ├── data/            # Data ingestion, text normalization, and stratified splitting
│       │   ├── loader.py         # Download, load, and lossless aggregation
│       │   ├── normalization.py  # NFKC text normalization & version tag extraction
│       │   └── split.py          # Group-aware multi-label stratified split & query sampler
│       ├── features/        # Feature schemas & dimension transformers
│       │   ├── schema.py         # V1 dimensions, feature kinds, filters & metadata
│       │   ├── preprocessing.py  # Zero-leakage DimensionPreprocessor & Circle of Fifths
│       │   └── legacy.py         # Legacy baseline feature builders
│       ├── engines/         # Similarity & candidate retrieval engines
│       │   ├── knn.py            # DimensionKNNEngine (Euclidean, Cosine, Mahalanobis, Jaccard)
│       │   ├── kmeans.py         # KMeansRecommenderEngine (Two-stage multi-probe retrieval)
│       │   └── density.py        # DensityClusteringEngine (DBSCAN / HDBSCAN)
│       └── benchmarks/      # Empirical benchmarking suites
│           ├── knn.py            # Dimension-by-dimension KNN distance benchmark
│           ├── kmeans.py         # K-Means two-stage candidate pruning benchmark
│           └── density.py        # Density clustering & outlier benchmark
├── tests/                   # Automated unit test suite (49 passing tests)
│   ├── test_feature_schema.py    # Unit tests for feature architecture rules
│   ├── test_features.py          # Unit tests for feature extraction and aggregation
│   ├── test_normalization.py     # Unit tests for text normalization & version tags
│   ├── test_split.py             # Unit tests for leakage-free stratified splitting & query sampling
│   ├── test_preprocessing.py     # Unit tests for dimension preprocessor & Circle of Fifths
│   ├── test_knn_engine.py        # Unit tests for multi-metric KNN engines
│   ├── test_kmeans_engine.py     # Unit tests for two-stage K-Means engine
│   └── test_density_engine.py    # Unit tests for density clustering engine
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## 3. Installation

Python 3.10+ is required.

```bash
# Clone the repository and enter directory
cd spotify_track_recommender

# Create and activate virtual environment
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Install package and dependencies in editable mode
pip install -r requirements.txt
pip install -e .
```

Alternatively, use the `Makefile`:
```bash
make install
```

---

## 4. Quickstart: CLI Usage

The package registers the console command `spotify-recommender`:

### Step A: Dataset Preparation & Preprocessing

```bash
# 1. Download Kaggle dataset (requires Kaggle API credentials)
spotify-recommender download

# 2. Clean corrupt rows and aggregate multi-genre tracks (89,740 tracks)
spotify-recommender prepare

# 3. Apply NFKC normalization and extract version tags (live, remix, remaster)
spotify-recommender normalize

# 4. Generate leakage-free 70/15/15 group-aware stratified split
spotify-recommender split

# 5. Fit DimensionPreprocessor strictly on Train split (zero leakage)
spotify-recommender preprocess
```

### Step B: Recommending Tracks

Retrieve recommendations for any track ID across specific similarity dimensions:

```bash
# Recommend by Mood (energy, loudness, valence via Mahalanobis distance)
spotify-recommender recommend --track-id "5SuOikwiRyPMVoIQDJUgSV" --dimension mood --top-k 10

# Recommend by Genre (114-class multi-hot Cosine distance)
spotify-recommender recommend --track-id "5SuOikwiRyPMVoIQDJUgSV" --dimension genre --top-k 10

# Recommend by Acoustic properties (Euclidean distance)
spotify-recommender recommend --track-id "5SuOikwiRyPMVoIQDJUgSV" --dimension acoustic --top-k 10

# Combine Mood, Rhythm, and Genre with equal weights
spotify-recommender recommend --track-id "5SuOikwiRyPMVoIQDJUgSV" --dimensions mood rhythm genre --top-k 10

# Give Genre twice the weight of Mood and Rhythm
spotify-recommender recommend --track-id "5SuOikwiRyPMVoIQDJUgSV" --dimensions mood rhythm genre --weights 1 1 2 --top-k 10

# Recommend clean, non-remastered tracks and exclude a credited artist
spotify-recommender recommend --track-id "0000vdREvCVMxbQTkS888c" --dimensions mood genre --explicit clean --remastered no --exclude-artist "LUVRE47"
```

Combined recommendations score the full Train catalog in each selected dimension. Each dimension uses the midrank percentile of its distance, with higher scores indicating closer tracks. Weights follow the order of `--dimensions` and are normalized to sum to one. The output includes each weighted contribution and their sum in `score`.

Exact recommendations exclude the seed's song group and return the highest-ranked eligible release for each remaining group. Use `--explicit all|clean|explicit` and `--remastered all|yes|no` to filter by track metadata. Repeat `--include-artist` to accept any of the listed artists or repeat `--exclude-artist` to reject tracks with any listed credit. Artist matching uses full names across all credits, ignoring case and extra spaces. Exclusion takes precedence. Results can contain fewer than `--top-k` tracks when fewer eligible groups exist.

### Step C: Running Algorithmic Benchmarks

```bash
# Run KNN distance metric benchmark across all 5 dimensions
spotify-recommender benchmark --suite knn

# Run K-Means two-stage candidate retrieval benchmark
spotify-recommender benchmark --suite kmeans

# Run DBSCAN & HDBSCAN density clustering benchmark
spotify-recommender benchmark --suite density
```

The final V1 evaluation uses the held-out Test split. Run it separately with
`python -m spotify_recommender.benchmarks.holdout`. The command refits on Train
and writes the [holdout evaluation report](reports/step8_holdout_evaluation_report.md).

---

## Web app and JSON API

With the prepared catalog and preprocessor from Step A in place, install and
start the Mustache interface and API from the repository root:

```bash
python -m pip install -e ".[web]"
spotify-recommender-web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Search by title, artist,
Spotify track link, URI, or ID. Choose a catalog track, set the weights and
filters, then expand a recommendation to see its score contributions. The
service accepts catalog references and serves recommendations from the Train
partition. The server binds to localhost by default. Use `--host` and
`--port` to choose the bind address for a deployment.

### API v1

| Method and route | Input | Response |
| --- | --- | --- |
| `GET /api/v1/tracks` | `q` (title, artist, or Spotify track reference), optional `limit` (1–30, default 8) | `tracks` |
| `POST /api/v1/recommendations` | JSON with `track_id`, optional `top_k` (1–50, default 10), `weights`, and `filters` | `seed`, `recommendations`, `metrics` |

Example request body for recommendations:

```json
{
  "track_id": "0000vdREvCVMxbQTkS888c",
  "top_k": 10,
  "weights": {"mood": 1, "rhythm": 1, "genre": 2},
  "filters": {
    "explicit": false,
    "remastered": false,
    "include_artists": [],
    "exclude_artists": ["LUVRE47"]
  }
}
```

When omitted, `weights` defaults to equal weights across all five dimensions.
In an explicit mapping omitted dimensions carry zero weight. Supported keys are
`mood`, `acoustic`, `rhythm`, `harmonic`, and `genre`. Filters accept boolean
values or `null` for `explicit` and `remastered`, and arrays of artist names for
inclusion and exclusion. Unknown tracks return `404` and invalid parameters
return `400` with an `error` object.

Each recommendation includes its rank, similarity score and per-dimension
contributions on the 0–1 scale. Request metrics include the genre-match rate,
mean genre Jaccard overlap, result count, and retrieval latency in milliseconds.
The two overlap values are `null` when the list is empty. The app's interface
shows the recommendation list and track-level explanations.

## 5. Algorithmic Benchmarking & Architectural Findings

Empirical evaluations across 62,734 training tracks and genre-stratified validation queries yielded the following conclusions (detailed in `reports/`):

### 1. Distance Metrics per Dimension (Step 2)
* **Mood:** **Mahalanobis distance** decorrelates the strong `energy`-`loudness` collinearity ($r = 0.76$) and achieves a 16% wider score dispersion than Euclidean, preventing score crowding.
* **Cosine Angular Saturation:** In continuous low-dimensional spaces, Cosine distance suffers from angular saturation ($\text{similarity} \ge 0.9998$). Euclidean/Mahalanobis are strictly superior for continuous audio ranking.
* **Genre:** Cosine similarity and Jaccard distance achieve **100% Genre Match Rate @ 10**. Cosine is $2.5\times$ faster (0.42 ms vs 1.06 ms).

### 2. K-Means Two-Stage Candidate Retrieval (Step 3)
* **Cluster Boundary Effect:** Single-cluster search ($M=1, K=50$) prunes 98% of candidates but loses 24.5% of true nearest neighbors across Voronoi boundaries.
* **Multi-Probe Recovery:** Probing $M=2$ clusters restores Recall@10 to **92.0%** while retaining 96% candidate pruning.
* *Note on Continuous Audio Scope:* K-Means was benchmarked on the continuous audio subspace ($\text{Mood} + \text{Acoustic} + \text{Rhythm}$). Discrete Harmonic (24 states) and sparse Genre (114 binary dimensions) are mathematically degenerate under Euclidean K-Means.

### 3. Density Clustering Failure Modes (Step 4)
* **DBSCAN / HDBSCAN are REJECTED for recommender candidate filtering:**
  1. *Supercluster Dilemma:* At $\epsilon \ge 1.2$, density connectivity merges 80% to 98% of the catalog into a single giant component, defeating candidate pruning.
  2. *Noise Dilemma:* At $\epsilon = 0.8$, **48.2% of songs are discarded as Noise (-1)**, preventing cluster recommendations for half the catalog.
* *Retained Scope:* Retained exclusively as an offline EDA anomaly detector for ambient and acoustic outliers.

### 4. Final Engine Selection (Step 5)
* **Primary Engine ($\le 100\text{k}$ tracks):** **Multi-Metric Exact BLAS KNN** ($0.035 - 0.421\text{ ms}$ latency, 100% fidelity, 100% catalog coverage, seamless weight interpolation).
* **Scaling Tier ($> 1\text{M}$ tracks):** **Two-Stage Multi-Probe K-Means ($K=50, M=2$)** Inverted File (IVF) index.

---

## 6. Testing & Quality Assurance

Run the automated test suite with pytest:

```bash
pytest
# or: make test
```

The test suite covers:
* Preprocessing zero-leakage constraints
* Harmonic Circle of Fifths trigonometry & antipode checks
* Group-aware multi-label stratified splitting & query sampling
* Multi-metric KNN calculations & whitening matrices
* Two-stage K-Means indexing & multi-probe query retrieval
* Density clustering noise handling and 1-NN fallback
