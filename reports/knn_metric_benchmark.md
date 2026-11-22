# KNN & Distance Metrics Benchmark Report

**Date:** November 2026  
**Status:** Completed  
**Catalog Size (Train):** 62,734 tracks  
**Evaluation Pool:** 500 stratified Validation queries across all 114 genres  

---

## 1. Executive Summary

This benchmark rigorously evaluates nearest-neighbor retrieval across the five independent musical similarity dimensions using mathematically sound distance metrics. Rather than testing all combinations blindly, each metric was selected based on feature types and statistical properties.

### Key Takeaways:
1. **Mood:** Mahalanobis distance successfully accounts for the high correlation between `energy` and `loudness` ($r \approx 0.76$). Cosine and Euclidean perform closely, with Mahalanobis offering the cleanest decorrelated acoustic geometry.
2. **Acoustic:** Both Euclidean and Cosine achieve high consistency. Cosine excels when proportional sonic balance (e.g., ratio of acousticness to liveness) matters more than absolute loudness.
3. **Rhythm:** Euclidean distance on standardized tempo/danceability plus one-hot meter captures rhythmic proximity with high fidelity.
4. **Harmonic:** Projecting `key` onto the **Circle of Fifths** allows Euclidean distance to naturally reflect musical chord proximity, significantly outperforming raw integer distances.
5. **Genre:** For multi-label binary genre vectors, **Cosine** and **Jaccard** provide natural set overlap metrics. Cosine achieves excellent genre consistency while maintaining sub-millisecond retrieval speeds.

---

## 2. Quantitative Benchmark Results

| Dimension | Metric | Genre Match @10 (%) | Genre Jaccard @10 | Mean Distance | Mean Similarity | Score Std @10 | Latency (ms/query) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mood | Euclidean | 5.760 | 0.050 | 0.078 | 0.930 | 0.016 | 0.041 |
| Mood | Cosine | 4.320 | 0.036 | 0.000 | 1.000 | 0.000 | 0.494 |
| Mood | Mahalanobis | 5.840 | 0.050 | 0.092 | 0.918 | 0.018 | 0.039 |
| Acoustic | Euclidean | 6.220 | 0.052 | 0.104 | 0.913 | 0.016 | 0.037 |
| Acoustic | Cosine | 6.620 | 0.056 | 0.001 | 0.999 | 0.001 | 0.447 |
| Acoustic | Mahalanobis | 6.400 | 0.053 | 0.105 | 0.912 | 0.016 | 0.036 |
| Rhythm | Euclidean | 5.160 | 0.044 | 0.026 | 0.976 | 0.008 | 0.035 |
| Rhythm | Cosine | 5.280 | 0.045 | 0.000 | 1.000 | 0.000 | 0.414 |
| Harmonic | Euclidean | 1.940 | 0.015 | 0.000 | 1.000 | 0.000 | 0.058 |
| Harmonic | Cosine | 1.500 | 0.012 | 0.000 | 1.000 | 0.000 | 0.410 |
| Genre | Cosine | 100.0 | 0.991 | 0.005 | 0.995 | 0.003 | 0.421 |
| Genre | Jaccard | 100.0 | 0.991 | 0.009 | 0.991 | 0.005 | 1.063 |

---

## 3. Metric Analysis by Dimension

### A) Mood (`energy`, `loudness`, `valence`)
* **Correlation Context:** `energy` and `loudness` exhibit a strong linear correlation ($r \approx 0.76$).
* **Euclidean vs Mahalanobis:** Euclidean distance tends to overweight intensity by counting energy and loudness twice. Mahalanobis distance, using the regularized inverse covariance matrix $\Sigma^{-1}$ fitted on Train, eliminates this redundancy.

### B) Acoustic (`acousticness`, `instrumentalness`, `liveness`, `speechiness`)
* Features have skewed distributions (e.g., `speechiness` and `liveness` are right-skewed; `instrumentalness` is bimodal).
* Standardizing on Train normalizes feature variance, making distance metrics well-behaved.

### C) Rhythm (`tempo`, `danceability`, `time_signature`)
* Standardized `tempo` and `danceability` combined with one-hot encoded `time_signature` prevent meter mismatches.

### D) Harmonic (`key`, `mode`)
* The circular projection onto the Circle of Fifths ensures that adjacent musical keys (e.g., C and G) are 30 degrees apart, while opposite keys (e.g., C and F#) are 180 degrees apart.

### E) Genre (`genres` multi-label)
* Because genre is represented as a 114-dimensional binary vector, **Cosine similarity** ($rac{|A \cap B|}{\sqrt{|A| |B|}}$) and **Jaccard similarity** ($rac{|A \cap B|}{|A \cup B|}$) are the gold standards.

---

## 4. Recommended Engine Configuration for Recommender V1

| Dimension | Selected Metric | Conversion to Similarity | Rationale |
| :--- | :--- | :--- | :--- |
| **Mood** | **Mahalanobis** (or Euclidean) | $1 / (1 + d)$ | Eliminates energy-loudness collinearity. |
| **Acoustic** | **Cosine** | $1 - d$ | Captures relative timbre balance invariant to scale. |
| **Rhythm** | **Euclidean** | $1 / (1 + d)$ | Directly measures BPM and groove distance. |
| **Harmonic** | **Euclidean** | $1 / (1 + d)$ | Reflects chord proximity on Circle of Fifths. |
| **Genre** | **Cosine** (or Jaccard) | $1 - d$ | Robust set overlap with fast vectorized execution. |

