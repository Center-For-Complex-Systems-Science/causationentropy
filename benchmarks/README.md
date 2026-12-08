# Benchmark harness for issue #18

Reproducible runtime/accuracy comparison: CausationEntropy Gaussian oCSE
vs Tigramite PCMCI + ParCorr on identical synthetic data.

## Quick start

From the repository root, install the development dependencies to include Tigramite:

```bash
pip install -e ".[dev]"
```

If Tigramite is unavailable, the benchmark reports a warning and continues with CausationEntropy only.

```bash
python -m benchmarks.run --profile quick --output benchmark-results
python -m benchmarks.run --profile full --output benchmark-results
```

## kNN sensitivity (#55)

The kNN discovery sweep varies sample length and neighbor count while reusing
the same seeded graph generator, exact edge scoring, and result-file
conventions:

```bash
python -m benchmarks.run_knn_sensitivity --profile quick
python -m benchmarks.run_knn_sensitivity --profile full
```

The full profile tests `T=300, 500, 1000`, `k=2, 5, 10`, and five fixed seeds
on a five-variable network. It can be expensive; override the sweep to run a
smaller experiment, for example:

```bash
python -m benchmarks.run_knn_sensitivity \
  --n 5 --lengths 300 500 --ks 2 5 --seeds 0 1 2 --n-shuffles 50
```

The estimator uses Chebyshev distance explicitly. Runtime is summarized by
the median across seeds, while precision, recall, and F1 are micro-averaged.
Raw per-seed CSV, aggregate JSON, and a Markdown table are written to
`benchmark-results/knn-sensitivity/` by default. Full sweeps are local-only;
CI tests the sweep helpers on tiny, mocked cases.
The post-merge ten-seed results are documented in
[`RESULTS_issue55.md`](RESULTS_issue55.md), including the
conditional permutation changes from #33.

The quick profile uses 30 shuffles so that significance at
alpha=0.05 is attainable. It is intended as a smoke test,
not an accuracy benchmark.

## Conventions (answers to the open questions on #18)

* **Generator:** `linear_stochastic_gaussian_process(rho=0.7, p=0.2)`,
  explicit `erdos_renyi_graph(n, p, seed, directed=True)` ground truth.
  With `p=0.2`, `n=20` yields ~77 true edges, matching the issue report.
* **Edge matching:** exact `(source, target, lag)`; all ground-truth
  edges are lag 1, so lag-2 discoveries count as false positives.
* **Self-lags:** reported separately from cross-links. Standard oCSE
  conditions on the target's own lags, so it cannot discover self-lags
  by construction; counting them in the main score would penalise it on
  generators with autoregression. Cross-links are the main metric.
* **CE config:** `method="standard"`, Gaussian, serial (`n_jobs=1`),
  `alpha_forward=alpha_backward=0.05`, profile-dependent `n_shuffles`.
* **PCMCI config:** `ParCorr`, `tau_max=max_lag`, `pc_alpha=0.05`.
  Only directed links at lag >= 1 count; undirected/conflicting and
  contemporaneous links are ignored.
* **Significance comparability:** end-to-end defaults (permutation vs
  analytical). An analytical Gaussian backend is out of scope here.
* **Repetitions:** fixed seeds; runtime = median, accuracy =
  micro-averaged (TP/FP/FN summed across seeds).
* **Execution:** serial comparison is primary. Parallel (`n_jobs`) results
  from #28 can be added as a separate table later.
* **Profiles:** `quick` (smoke), `small` (accuracy signal),
  `full` (the issue table: `n=5,10,20`, `T=500`, 5 seeds).

## Outputs

`--output` receives `run_results.csv` (per-seed rows), `summary.json`
(config + aggregates), and `SUMMARY.md` (the comparison table).
Raw result directories are local artifacts (see `.gitignore`); copy the
final table to `benchmarks/RESULTS_issue18.md` when publishing.

## CI

The full benchmark does not run in CI. CI covers the generators,
adapters, and metrics on a tiny dataset via
`causationentropy/tests/test_benchmark_harness.py`.
