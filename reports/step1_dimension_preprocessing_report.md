# Step 1: Leakage-Free Dimension Preprocessing & Feature Transformation Report

**Date:** November 2026  
**Status:** Completed & Validated  
**Artifact Location:** `reports/step1_dimension_preprocessing_report.md`  
**Serialized Preprocessor:** `models/dimension_preprocessor.joblib`  
**Test Coverage:** 6 dedicated unit tests (`tests/test_preprocessing.py`), 37 suite tests passing  

---

## 1. Executive Summary

This report documents the design, mathematical foundations, and empirical validation of **Step 1: Dimension-Specific Preprocessing**. 

To prevent data leakage, all feature scalers, encoders, and vocabularies are **fitted strictly on the Training split** (62,734 tracks) derived from `split_assignments.csv`. The validation and test splits (as well as future user queries) are transformed using these pre-fitted parameters without refitting or distribution leakage.

The preprocessor maps raw track attributes into five decoupled, mathematically well-conditioned vector spaces corresponding to the V1 similarity dimensions: **Mood**, **Acoustic**, **Rhythm**, **Harmonic**, and **Genre**.

---

## 2. Leakage-Free Architecture & Split Protocol

```text
Full Normalized Catalog (89,740 tracks)
       │
       ▼
Group-Aware Multi-Label Stratified Split (split_assignments.csv)
       ├── Train Split (62,734 tracks, 70%) ──► DimensionPreprocessor.fit()
       ├── Validation Split (13,514 tracks, 15%) ─► DimensionPreprocessor.transform()
       └── Test Split (13,492 tracks, 15%) ───────► DimensionPreprocessor.transform()
```

### Zero Data Leakage Guarantees:
* `StandardScaler` parameters ($\mu_{train}, \sigma_{train}$) are computed solely from the 62,734 training tracks.
* Genre vocabulary ($114$ classes) is learned strictly from the training split. Unseen genres in validation or test are safely ignored without crashing (`MultiLabelBinarizer` behavior).
* Time signature categories (`[0, 1, 3, 4, 5]`) are explicitly bounded.
* Serialized as a single immutable pipeline in `models/dimension_preprocessor.joblib`.

---

## 3. Transformation Design by Dimension

### A) Dimension: Mood (3 features)
* **Raw Features:** `energy` $[0, 1]$, `loudness` $[-49.53, +4.53]$ dB, `valence` $[0, 1]$.
* **Problem:** `loudness` has an absolute range of ~55 dB with variance $\approx 25$, whereas `energy` and `valence` have variances $\approx 0.04 - 0.06$. Without scaling, raw distance metrics would be $>98\%$ dominated by `loudness`.
* **Transformation:** `StandardScaler` fitted on Train.
* **Output:** $\mathbb{R}^3$, zero mean and unit variance.

### B) Dimension: Acoustic (4 features)
* **Raw Features:** `acousticness` $[0, 1]$, `instrumentalness` $[0, 1]$, `liveness` $[0, 1]$, `speechiness` $[0, 1]$.
* **Characteristics:** Highly skewed distributions (median `speechiness` is $0.0488$; median `instrumentalness` is $0.000058$).
* **Transformation:** `StandardScaler` fitted on Train. Standardizing divides each feature by its sample standard deviation, equalizing acoustic weight and amplifying subtle contrasts in speechiness and liveness.
* **Output:** $\mathbb{R}^4$, zero mean and unit variance.

### C) Dimension: Rhythm (7 features)
* **Raw Features:** `tempo` $[0, 243.37]$ BPM, `danceability` $[0, 1]$, `time_signature` $\{0, 1, 3, 4, 5\}$.
* **Transformation:** 
  * Continuous features (`tempo`, `danceability`): `StandardScaler` fitted on Train.
  * Categorical meter (`time_signature`): `OneHotEncoder(categories=[[0, 1, 3, 4, 5]], sparse_output=False, handle_unknown="ignore")`.
* **Output:** $\mathbb{R}^7$ (2 continuous + 5 binary meter indicators).

### D) Dimension: Harmonic (3 features)
* **Raw Features:** `key` $\{0, 1, \dots, 11\}$ (pitch class), `mode` $\{0, 1\}$ (Major/Minor).
* **The Musical Circle of Fifths Problem:**
  Pitch class is inherently circular. Key 11 (B) is 1 semitone away from Key 0 (C). Raw numeric subtraction yields $|11 - 0| = 11$, implying maximum dissimilarity between adjacent semitones. Moreover, in tonal music theory, the **Circle of Fifths** dictates harmonic compatibility: C major is closest to G major and F major.
* **Continuous Harmonic Projection:**
  $$\text{fifths\_pos} = (7 \times \text{key}) \pmod{12}$$
  $$\theta = 2\pi \cdot \frac{\text{fifths\_pos}}{12}$$
  $$x = \cos(\theta), \quad y = \sin(\theta)$$
  $$\text{mode\_norm} = 2 \times \text{mode} - 1.0 \quad (\text{Major} \to +1.0, \text{Minor} \to -1.0)$$
* **Geometric Verification:**
  * C (Key 0) and G (Key 7): $\Delta \theta = 30^\circ$, Euclidean distance $= 2 \sin(15^\circ) \approx 0.5176$.
  * C (Key 0) and F (Key 5): $\Delta \theta = -30^\circ$, Euclidean distance $\approx 0.5176$.
  * C (Key 0) and F# (Key 6, tritone): $\Delta \theta = 180^\circ$, Euclidean distance $= 2.0000$ (antipodal diameter).
* **Output:** $\mathbb{R}^3$ (Circle of Fifths coordinates $(x, y)$ + normalized mode).

### E) Dimension: Genre (114 features)
* **Raw Features:** Multi-label list of strings (e.g., `['alt-rock', 'indie', 'rock']`).
* **Transformation:** `MultiLabelBinarizer` fitted strictly on normalized genre strings in Train.
* **Output:** $\{0, 1\}^{114}$ multi-hot sparse binary vector.

---

## 4. Empirical Summary of Processed Dimensions

| Dimension | Number of Features | Train Shape | Val Shape | Test Shape | Feature Names / Schema |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mood** | 3 | $(62734, 3)$ | $(13514, 3)$ | $(13492, 3)$ | `energy`, `loudness`, `valence` |
| **Acoustic** | 4 | $(62734, 4)$ | $(13514, 4)$ | $(13492, 4)$ | `acousticness`, `instrumentalness`, `liveness`, `speechiness` |
| **Rhythm** | 7 | $(62734, 7)$ | $(13514, 7)$ | $(13492, 7)$ | `tempo`, `danceability`, `time_sig_0`, `time_sig_1`, `time_sig_3`, `time_sig_4`, `time_sig_5` |
| **Harmonic** | 3 | $(62734, 3)$ | $(13514, 3)$ | $(13492, 3)$ | `key_circle_x`, `key_circle_y`, `mode_norm` |
| **Genre** | 114 | $(62734, 114)$ | $(13514, 114)$ | $(13492, 114)$ | 114 multi-hot genre classes |

---

## 5. Automated Verification & Test Hygiene

The implementation in `src/spotify_recommender/preprocessing.py` is accompanied by automated unit tests in `tests/test_preprocessing.py`:
1. `test_unfitted_raises_runtime_error`: Enforces lifecycle discipline.
2. `test_fit_and_transform_shapes`: Confirms output dimensions across all 5 spaces.
3. `test_zero_data_leakage`: Mathematically asserts $\mu_{train} \approx 0, \sigma_{train} \approx 1$ while $\mu_{val} \neq 0$.
4. `test_harmonic_circle_of_fifths_geometry`: Verifies exact chord and tritone trigonometric distances.
5. `test_unseen_genre_handling`: Validates out-of-vocabulary robustness.
6. `test_save_and_load_roundtrip`: Confirms lossless joblib serialization.

Full test suite: **37 passed in 3.12s**.
