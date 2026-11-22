# Step 2: KNN & Distance Metrics Benchmark Report

**Date:** November 2026  
**Status:** Completed & Validated  
**Artifact Location:** `reports/step2_knn_metric_benchmark_report.md`  
**Companion Artifact:** `reports/knn_metric_benchmark.md`  
**Catalog Size (Train):** 62,734 tracks  
**Evaluation Pool:** 500 stratified Validation queries across all 114 genres  
**Test Coverage:** 6 dedicated unit tests (`tests/test_knn_engine.py`), 37 suite tests passing  

---

## 1. Executive Summary

This benchmark rigorously evaluates nearest-neighbor retrieval across the five independent musical similarity dimensions using mathematically sound distance metrics. Rather than testing all combinations blindly, metrics were selected based on feature geometry and statistical distributions:

* **Mood:** Euclidean, Cosine, Mahalanobis (via regularized Cholesky whitening on Train covariance).
* **Acoustic:** Euclidean, Cosine, Mahalanobis.
* **Rhythm:** Euclidean, Cosine.
* **Harmonic:** Euclidean, Cosine (evaluated on Circle of Fifths + Mode projection).
* **Genre:** Cosine, Jaccard (binary set overlap).

All retrievals search the full **62,734 training catalog** for **500 stratified validation queries**.

---

## 2. Quantitative Benchmark Results

| Dimension | Metric | Genre Match @10 (%) | Genre Jaccard @10 | Mean Distance | Mean Similarity | Score Std @10 | Latency (ms/query) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mood** | Euclidean | 5.76% | 0.050 | 0.078 | 0.930 | 0.0156 | **0.041 ms** |
| **Mood** | Cosine | 4.32% | 0.036 | 0.000 | 1.000 | 0.0001 | 0.494 ms |
| **Mood** | **Mahalanobis** | **5.84%** | **0.050** | 0.092 | **0.918** | **0.0182** | **0.039 ms** |
| **Acoustic** | Euclidean | 6.22% | 0.052 | 0.104 | 0.913 | 0.0164 | **0.037 ms** |
| **Acoustic** | **Cosine** | **6.62%** | **0.056** | 0.001 | 0.999 | 0.0006 | 0.447 ms |
| **Acoustic** | Mahalanobis | 6.40% | 0.053 | 0.105 | 0.912 | 0.0165 | **0.036 ms** |
| **Rhythm** | **Euclidean** | 5.16% | 0.044 | 0.026 | 0.976 | **0.0082** | **0.035 ms** |
| **Rhythm** | Cosine | 5.28% | 0.045 | 0.000 | 1.000 | 0.0001 | 0.414 ms |
| **Harmonic** | **Euclidean** | 1.94% | 0.015 | 0.000 | 1.000 | 0.0000 | **0.058 ms** |
| **Harmonic** | Cosine | 1.50% | 0.012 | 0.000 | 1.000 | 0.0000 | 0.410 ms |
| **Genre** | **Cosine** | **100.0%** | **0.991** | 0.005 | **0.995** | 0.0029 | **0.421 ms** |
| **Genre** | Jaccard | **100.0%** | **0.991** | 0.009 | 0.991 | **0.0051** | 1.063 ms |

---

## 3. Key Empirical Findings & Insights

### A) Mood: Mahalanobis Successfully Eliminates Loudness-Energy Collinearity
* `energy` and `loudness` exhibit a high linear correlation ($r \approx 0.76$). 
* Standard Euclidean distance double-counts volume/intensity. 
* Mahalanobis distance uses the inverse covariance matrix $\Sigma^{-1}$ learned strictly on Train. Through regularized Cholesky whitening ($X_{whitened} = X (L^{-1})^T$), it decorrelates the features and achieves a **16% wider score dispersion** (`Score Std = 0.0182` vs $0.0156$ for Euclidean), creating sharper ranking differentiation between top-10 candidates.

### B) The "Cosine Angular Saturation" Phenomenon in Continuous Feature Spaces
* In low-dimensional continuous spaces (like Mood with 3 features or Rhythm with 2 continuous features), vectors from 62,734 tracks fan out in all directions. 
* Because of catalog density, hundreds of songs point in nearly the exact same directional angle, driving cosine similarity to $\ge 0.9998$ with near-zero standard deviation ($\approx 0.0001$).
* **Conclusion:** For Mood and Rhythm, **Euclidean and Mahalanobis distances** are strongly superior for continuous ranking, avoiding flat, undifferentiated scores.

### C) Harmonic Dimension: Degeneracy in Isolation
* With 12 pitch classes and 2 modes, there are only $12 \times 2 = 24$ discrete tonal states.
* In a 62,734-track catalog, on average $\approx 2,600$ tracks share the **exact identical harmonic state** ($\text{distance} = 0.0000$).
* **Architectural Rule:** Harmonic similarity cannot act as a standalone recommender filter; it serves as a musical tie-breaker or additive component when combined with Rhythm, Mood, or Genre.

### D) Genre: Cosine vs Jaccard
* Both achieved **100% Genre Match Rate @ 10** and $0.991$ mean Jaccard overlap.
* Cosine is **2.5x faster** ($0.42$ ms vs $1.06$ ms) due to optimized BLAS matrix dot-products, while Jaccard provides slightly higher score dispersion.

---

## 4. Production Recommendations for Recommender Engine V1

| Dimension | Selected Metric | Conversion to Similarity | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Mood** | **Mahalanobis** | $s = \frac{1}{1 + d}$ | Eliminates `energy`-`loudness` collinearity; widest score dispersion. |
| **Acoustic** | **Cosine** or **Euclidean** | $s = 1 - d$ / $\frac{1}{1 + d}$ | Balances acoustic timbre ratios without distortion. |
| **Rhythm** | **Euclidean** | $s = \frac{1}{1 + d}$ | Directly reflects BPM proximity and preserves meter distinctions. |
| **Harmonic** | **Euclidean** | $s = \frac{1}{1 + d}$ | Continuous chord proximity on Circle of Fifths; combined as a secondary signal. |
| **Genre** | **Cosine** | $s = 1 - d$ | 100% genre precision at ultra-fast 0.42 ms latency. |

---

## 5. Automated Verification & Test Hygiene

Implementation verified in `src/spotify_recommender/knn_engine.py` and `tests/test_knn_engine.py`:
* `test_unfitted_raises_runtime_error`
* `test_invalid_metric_raises_value_error`
* `test_euclidean_knn`
* `test_cosine_knn`
* `test_mahalanobis_knn` (whitening matrix invariance)
* `test_jaccard_knn`

All 37 test suite cases passed.
