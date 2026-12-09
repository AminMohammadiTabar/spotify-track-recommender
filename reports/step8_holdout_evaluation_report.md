# Step 8 — Final Holdout Evaluation

Exact V1 retrieval was evaluated on 500 genre-stratified queries sampled from 13,492 Test tracks (seed 42). The sample included 114/114 Test genres. Preprocessing and indexes were fitted on 62,734 Train tracks across 56,742 song groups. No song group spans splits.

The scoring profiles use the metrics selected on Validation and equal weights for the five-aspect combination. All profiles apply the production song-group rules. The filtered profile also requires clean, non-remastered tracks.

| Profile | Genre match @10 | Genre Jaccard @10 | Mean audio percentile | Full lists | Train tracks reached | Train groups reached |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mood | 5.44% | 0.046 | 67.80% | 100.00% | 4,803 (7.66%) | 4,793 (8.45%) |
| acoustic | 6.74% | 0.057 | 68.33% | 100.00% | 4,793 (7.64%) | 4,785 (8.43%) |
| rhythm | 5.50% | 0.047 | 65.49% | 100.00% | 4,778 (7.62%) | 4,767 (8.40%) |
| harmonic | 1.34% | 0.009 | 63.01% | 100.00% | 240 (0.38%) | 240 (0.42%) |
| genre | 100.00% | 0.993 | 61.08% | 100.00% | 1,634 (2.60%) | 1,632 (2.88%) |
| All five | 93.12% | 0.768 | 91.50% | 100.00% | 4,727 (7.53%) | 4,713 (8.31%) |
| All five, clean and non-remastered | 91.78% | 0.756 | 91.34% | 100.00% | 4,688 (7.47%) | 4,671 (8.23%) |

Genre match is the fraction of recommendations with any shared genre. Genre Jaccard measures shared genres relative to the union. Both average across queries. Mean audio percentile averages the Mood, Acoustic, Rhythm, and Harmonic percentiles of the returned tracks against the full Train catalog. Coverage counts unique results observed across these queries. The dataset provides genre labels and audio features for offline comparison. Listener relevance would require user feedback.

Warm single-query latency for the unfiltered five-aspect profile was **111.16 ms p50** and **116.34 ms p95** on the evaluation host. This times feature transforms, exact scoring, sorting, and production deduplication after index fit. Earlier Validation timings measure lower-level KNN retrieval.

## Sensitivity to shared audio vectors

Across the full holdout, 101/13,492 Test tracks shared all 12 audio features with a Train track after rounding to six decimals. This affected 4 of the sampled queries. The equal-weight profile's genre match was 93.12% for all sampled queries and 93.10% across the 496 queries without an exact Train audio match.

Reproduce from the installed package with `python -m spotify_recommender.benchmarks.holdout`. The reported run uses one BLAS and one OpenMP thread. Latency depends on the host.
