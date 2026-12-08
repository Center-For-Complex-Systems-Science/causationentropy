## [Unreleased]
### Added
- `random_state` parameter for `discover_network` to seed the permutation tests (#26).
- `only_return_significant` parameter for `discover_network`; with `False`, tested but non-significant links are returned as well and `network_to_dataframe` adds a `Significant` column (#36).
- `plot_delay_analysis` for plotting CMI against lag for each directed pair (#36).
- `linear_gaussian_from_graph` for generating synthetic data from a chosen `networkx` graph (#39).
- Block-bootstrap confidence intervals: `moving_block_bootstrap_indices`, `stationary_bootstrap_indices`, `bootstrap_confidence_interval` and `bootstrap_cmi_confidence_interval` (#40).
- Optional futility early stopping in `shuffle_test` (`early_stop=True`). It is only available when calling `shuffle_test` directly (#41).
- Multiple-testing corrections `bonferroni_correction`, `benjamini_hochberg_correction`, `benjamini_yekutieli_correction`, `adaptive_bh_correction` and `estimate_null_proportion`, plus `apply_test_correction` to correct the p-values of a discovered network after discovery (adds a `P_Adjusted` column to `network_to_dataframe`). Discovery itself does not apply a correction (#37).
- Tutorials and expanded theory documentation (#30, #49, #50).
- Reproducible Gaussian oCSE versus PCMCI benchmark with fixed seeds, graph-recovery metrics and runtime measurements (#56).
- Equation discovery with entropic regression (AlMomani, Sun and Bollt, Chaos, 2020): `EntropicRegression` finds a sparse equation for each state variable in a polynomial library, with `entropic_regression`, `polynomial_library` and `central_difference` in the new `causationentropy.core.estimators` module (#8). By default (`selection_aware=True`) the forward shuffle test also repeats the fits and the choice of the best candidate on every permuted target and uses the corrected permutation p-value, so on independent samples it selects a false term in at most about `alpha` of the runs; `selection_aware=False` gives the forward test of the paper, run with `shuffle_test` (corrected p-value; local shuffle when there is a conditioning output).

### Changed
- NumPy 2 is now required (#34), so Python 3.8 is no longer supported.
- Tigramite is now a development-only dependency, installed with `pip install causationentropy[dev]` (#24, #35).
- The k-NN conditional mutual information estimator uses Chebyshev distance by default; `metric` now defaults to `None` in `discover_network` and `conditional_mutual_information`, which picks each estimator's own default. This changes results for `information="knn"` (#48).
- `causationentropy` no longer imports its `tests` package (#34).

### Performance
- Gaussian shuffle tests now cache invariant correlation blocks across surrogate evaluations. The implementation supports repeated donor indices in conditional permutations and falls back to the existing Gaussian CMI calculation when necessary (#66).
- Conditioned Gaussian CMI now computes one joint correlation matrix and extracts the required submatrices (#43).

### Fixed
- Conditional CMI significance tests now use local donor reassignment within neighborhoods of the conditioning variables, while unconditional tests retain global permutations. Monte Carlo p-values use the add-one correction, and non-finite statistics no longer produce false significance (#33).
- kNN MI and CMI estimators use deterministic tie-breaking noise to handle repeated observations. Marginal kNN MI also defaults to Chebyshev distance (#53).
- Returning non-significant links no longer changes the significant edges through additional random number consumption (#54).
- Poisson entropy no longer truncates mixed-rate inputs prematurely and handles zero probabilities without producing NaN from 0 * log(0) (#68).
- KDE entropy with `bandwidth="silverman"` or `"scott"` now scales features by a robust spread estimate and applies the entropy Jacobian correction, making MI/CMI invariant to measurement units (#62). Explicit numeric bandwidths remain in the original data units.
- `Compute_TPR_FPR` no longer counts diagonal entries as false positives, which could push the FPR above 1. This changes reported FPR values (#38).
- `kde_entropy` now stays in log space, so low-density samples no longer turn the entropy into `-inf` (#42).
- The conditional Poisson estimator now uses full covariance submatrices (`np.ix_`) instead of only their diagonal entries, which changes its values (#42). The sign change made in the same PR broke Poisson discovery and is reverted in #51.
- Compatibility with current NumPy and Matplotlib releases (#25).

### Documentation
- Document stationarity assessment, data preparation, and current limitations for symbolic analysis before `discover_network` (#58, #63).
- Corrected the sequential-testing description to match standard and alternative oCSE behavior (#67).

### CI
- Run the Python 3.9 job on `ubuntu-22.04`; `ubuntu-latest` (Ubuntu 26.04)
  no longer has a Python 3.9 build available through `actions/setup-python`.

## [0.1.0] - 2025-09-15
### Added
- All math code parsed to new API

## [1.0.0] - 2025-10-01
### Added
- Full test coverage.
- Full API design

## [1.1.0] - 2025-11-12
### Added
- Added support for converting causal networks to pandas DataFrames.
- Added utility for importing and processing Tigramite network structures.
- Added companion matrix calculation for better FPR/TPR calculations.
- Added plot_causal_network function that implements some automated graph layout algorithms to plot causal networks.
- Enforce non-negative conditional mututal information and non-negative mutual information.
