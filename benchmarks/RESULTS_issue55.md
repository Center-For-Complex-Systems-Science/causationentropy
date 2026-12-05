# kNN discovery sensitivity results

Results from upstream main at `bdc777e` (including #53 and #33),
with the benchmark implementation from Vivian0108 in #65 integrated locally.

## Reproduction

```bash
python -m benchmarks.run_knn_sensitivity --n 5 --lengths 300 500 --ks 2 5 --seeds 0 1 2 3 4 5 6 7 8 9 --max-lag 2 --n-shuffles 50 --output benchmark-results/knn-sensitivity
```

The sweep uses five variables, ten seeds per configuration, and 50 shuffles.
The synthetic generator uses rho=0.7, p=0.2 and epsilon=0.1.
The estimator uses Chebyshev distance; conditioned shuffle tests use the
default five-neighbor permutation neighborhood. Both significance levels are 0.05.
Edge matching requires exact (source, target, lag) equality. Self-lags are
excluded from the reported cross-link metrics. Counts are summed across
seeds before computing precision, recall and F1. Runtime is the median.

## Results

| n | T | k | seeds | median runtime (s) | TP | FP | FN | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 300 | 2 | 10 | 8.84 | 21 | 0 | 19 | 1.000 | 0.525 | 0.689 |
| 5 | 300 | 5 | 10 | 10.09 | 29 | 1 | 11 | 0.967 | 0.725 | 0.829 |
| 5 | 500 | 2 | 10 | 27.54 | 26 | 0 | 14 | 1.000 | 0.650 | 0.788 |
| 5 | 500 | 5 | 10 | 26.64 | 29 | 1 | 11 | 0.967 | 0.725 | 0.829 |

## Observations

- At both tested lengths, k=5 achieved higher cross-link F1 than k=2.
- Increasing T from 300 to 500 improved F1 for k=2; F1 for k=5 was unchanged.
- Compared with the matched pre-#33 sweep reported in #55, pooled true
  positives decreased from 116 to 105 and false positives from 6 to 2.
- Seed 0 generated no true cross-links and was retained.

The findings are descriptive and limited to these synthetic networks and
parameter settings. Runtime depends on the execution environment.
The larger full profile was not evaluated.
