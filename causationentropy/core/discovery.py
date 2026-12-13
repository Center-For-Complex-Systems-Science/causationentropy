"""
Author: Kevin Slote
Email: kslote@clarkson.edu
version = 1.1.0
"""

import copy
import math
import warnings
from typing import Dict, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata
from sklearn.linear_model import Lasso, LassoCV, LassoLarsIC

from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
    gaussian_conditional_mutual_information,
)
from causationentropy.core.information.gaussian_shuffle_cache import (
    GaussianShuffleCache,
)


def discover_network(
    data: Union[np.ndarray, pd.DataFrame],
    method: str = "standard",
    information: str = "gaussian",
    max_lag: int = 5,
    alpha_forward: float = 0.05,
    alpha_backward: float = 0.05,
    metric: Union[str, None] = None,
    bandwidth="silverman",
    k_means: int = 5,
    n_shuffles: int = 200,
    n_jobs=-1,
    random_state: Union[int, np.random.Generator, None] = 42,
    only_return_significant: bool = True,
    information_lasso_conditioning: str = "auto",
    information_lasso_conditioning_size: int = 25,
    information_lasso_conditioning_repeats: int = 3,
    screen_retention: Union[float, None] = None,
    screen_mode: str = "auto",
    screen_shadow_quantile: float = 0.85,
    screen_n_shadows: int = 25,
    screen_early_stop: bool = True,
) -> nx.MultiDiGraph:
    r"""
    Infer a causal graph via Optimal Causation Entropy (oCSE).

    This function implements the optimal Causation Entropy algorithm for causal network discovery
    from multivariate time series data. The algorithm uses conditional mutual information to
    identify causal relationships between variables across different time lags.

    The core principle is based on the Causation Entropy framework, which quantifies causal
    relationships using information-theoretic measures. For variables :math:`X_i` and :math:`X_j`
    with lag :math:`\\tau`, the conditional mutual information is computed as:

    .. math::

        I\!\left(X_j^{(t-\tau)}; X_i^{(t)} \,\middle|\, \mathbf{Z}_i^{(t)}\right)
        \;=\;
        H\!\left(X_i^{(t)} \,\middle|\, \mathbf{Z}_i^{(t)}\right)
        \;-\;
        H\!\left(X_i^{(t)} \,\middle|\, X_j^{(t-\tau)}, \mathbf{Z}_i^{(t)}\right)

    where :math:`\mathbf{Z}_i^{(t)}` represents the conditioning set for variable :math:`i` at time :math:`t`.

    The algorithm proceeds in two main phases:

    1. **Forward Selection**: Iteratively selects predictors that maximize conditional mutual
       information with the target variable, conditioned on already selected predictors.

    2. **Backward Elimination**: Removes predictors that do not maintain statistical significance
       when conditioned on all other selected predictors.

    Statistical significance is assessed via permutation tests, where the null hypothesis assumes
    no causal relationship exists between variables.

    Parameters
    ----------
    data : array-like of shape (T, n) or DataFrame
        Multivariate time series data where T is the number of time points and n is the number
        of variables. Variables correspond to columns.
    method : str, default='standard'
        Causal discovery algorithm variant. Options:

        - 'standard': Uses initial conditioning set of lagged target variables
        - 'alternative': No initial conditioning set
        - 'information_lasso': Information-theoretic variant with LASSO regularization
        - 'information_screened': Shadow-calibrated adaptive screening with conditional
          rescue (and multi-fidelity nonlinear screening for nonparametric estimators)
          followed by restricted standard oCSE refinement
        - 'lasso': Pure LASSO-based selection
    information : str, default='gaussian'
        Information measure estimator type. Options:

        - 'gaussian': Assumes Gaussian distributions
        - 'knn': k-nearest neighbor estimator
        - 'kde': Kernel density estimation
        - 'geometric_knn': Geometric mean k-NN estimator
        - 'poisson': Poisson distribution assumption
    max_lag : int, default=5
        Maximum time lag to consider in causal relationships. The algorithm examines
        lags from 1 to max_lag (inclusive).
    k_means : int, default=5
        Number of clusters for k-means based estimators (when applicable).
    alpha_forward : float, default=0.05
        Significance level for forward selection permutation tests. Lower values
        require stronger evidence for causal relationships.
    alpha_backward : float, default=0.05
        Significance level for backward elimination permutation tests.
    metric : str, default='euclidean'
        Distance metric for k-NN based estimators.
    n_shuffles : int, default=200
        Number of permutations for statistical significance testing. Higher values
        provide more accurate p-value estimates but increase computational cost.
    n_jobs : int, default=-1
        Number of parallel jobs for computation. -1 uses all available processors.
    random_state : int, numpy.random.Generator, or None, default=42
        Controls permutation tests and sampled Information-LASSO conditioning.
        An integer seed is
        converted with ``numpy.random.default_rng`` and is reproducible across
        calls. The default of 42 preserves historical bit-reproducible
        behavior. Pass a different integer or ``None`` for independent
        replicates (``None`` draws entropy from the OS). A
        ``numpy.random.Generator`` is used as-is and advanced in place.
    only_return_significant : bool, default=True
        If True (default), only statistically significant links are added to
        the returned graph. If False, every tested ``(source, lag)`` candidate
        for each target is added, with insignificant links marked by the
        ``significant=False`` edge attribute. This is intended for small
        networks only (e.g. delay-analysis plots), since it runs a CMI +
        shuffle test for all ``n * max_lag`` candidates per target.
    information_lasso_conditioning : str, default='auto'
        Weight conditioning strategy for Information-LASSO only: 'auto',
        'full', 'marginal', or 'sampled'. Auto uses full conditioning within the configured budget and
        Gaussian sample-count limit; otherwise it samples conditioning sets.
    information_lasso_conditioning_size : int, default=25
        Maximum number of other lagged predictors in auto or sampled mode.
    information_lasso_conditioning_repeats : int, default=3
        Number of independently sampled sets per candidate. Uses random_state.
    screen_retention : float or None, default=None
        Candidate retention control for ``method='information_screened'`` only.
        When ``None`` (default), uses shadow-calibrated adaptive noise-floor
        screening (retaining candidates above the null floor, capped at 40%).
        When a float in ``(0, 1]``, uses that explicit soft target fraction of
        external lagged candidates. Appended to preserve positional calls.
    screen_mode : str, default='auto'
        Screening estimator mode for ``method='information_screened'``:
        ``'auto'`` uses exact screening for ``information='gaussian'`` and fast
        multi-fidelity normal-score polynomial screening for nonparametric
        estimators; ``'exact'`` always screens with ``information``;
        ``'multifidelity'`` always uses the normal-score polynomial basis.
    screen_shadow_quantile : float, default=0.85
        Upper quantile of circular-shifted shadow scores defining the adaptive
        noise floor when ``screen_retention=None``. Must lie in ``(0, 1)``.
    screen_n_shadows : int, default=25
        Number of shadow surrogates used to calibrate the adaptive noise floor.
    screen_early_stop : bool, default=True
        Enable futility early stopping in ``shuffle_test`` during the restricted
        oCSE refinement phase of ``method='information_screened'``.

    Returns
    -------
    G : networkx.MultiDiGraph
        Multi-directed graph representing the discovered causal network. Nodes correspond to
        variables and edges represent causal relationships. Multiple edges between the same
        node pair represent relationships at different time lags. Edge attributes include:

        - 'lag': Time delay :math:`\tau` of the causal relationship
        - 'cmi': Conditional mutual information value for this edge
        - 'p_value': Empirical p-value from permutation test
        - 'significant': Whether the link passed the significance test
          (only present when ``only_return_significant=False`` adds
          insignificant links; significant links are then marked
          ``significant=True``)

    Raises
    ------
    NotImplementedError
        If an unsupported method or information type is specified.
    ValueError
        If the time series is too short for the chosen max_lag.

    Notes
    -----
    The input is assumed to be a **stationary** time series. Remove trend and
    seasonality before calling this function; a unit-root or strongly seasonal
    process can produce spurious links. Check the prepared series with a
    diagnostics such as ADF or KPSS alongside other evidence. No single test
    proves stationarity. Variables may require different transformations;
    keep their timestamps aligned after preprocessing.

    The currently supported estimators do not implement symbolic entropy
    estimation. For symbolic analysis with a compatible estimator, keep each
    variable's partition fixed across time and lags; partitions may differ
    between variables. Check the estimator's documentation to determine
    whether it symbolizes internally or expects precomputed symbols.

    The algorithm's computational complexity is approximately :math:`O(T \cdot n^2 \cdot \tau_{max} \cdot N_{shuffle})`,
    where :math:`T` is the time series length, :math:`n` is the number of variables,
    :math:`\tau_{max}` is the maximum lag, and :math:`N_{shuffle}` is the number of permutations.

    For optimal performance with high-dimensional data, consider:

    - Reducing max_lag for shorter time series
    - Using 'gaussian' information type for continuous data
    - Adjusting n_shuffles based on desired statistical precision

    Examples
    --------
    >>> import numpy as np
    >>> from causationentropy.core.discovery import discover_network
    >>>
    >>> # Generate sample time series data
    >>> T, n = 1000, 3
    >>> data = np.random.randn(T, n)
    >>>
    >>> # Discover causal network
    >>> G = discover_network(data, max_lag=3, alpha_forward=0.01)
    >>>
    >>> # Independent shuffle-test replicate
    >>> G_rep = discover_network(data, max_lag=3, random_state=0)

    References
    ----------
    .. [1] Sun, J., Bollt, E.M. Causation entropy identifies indirect influences, dominance of
           neighbors and anticipatory couplings. Physica D 267, 49-57 (2014).

    .. [2] Schreiber, T. Measuring information transfer. Physical Review Letters 85, 461 (2000).
    """
    rng = np.random.default_rng(random_state)

    if method not in [
        "standard",
        "alternative",
        "information_lasso",
        "information_screened",
        "lasso",
    ]:
        raise NotImplementedError(f"discover_network: method={method} not supported.")
    supported_information_types = ["gaussian", "knn", "kde", "geometric_knn", "poisson"]
    if information not in supported_information_types:
        raise NotImplementedError(
            f"discover_network: information={information} not supported. "
            f"Supported types: {supported_information_types}"
        )

    # Convert DataFrame to ndarray while keeping column labels
    if isinstance(data, pd.DataFrame):
        series = data.values
        var_names = list(data.columns)
    else:
        series = np.asarray(data)
        var_names = [f"X{i}" for i in range(series.shape[1])]

    T, n = series.shape
    if T <= max_lag + 2:
        raise ValueError("Time series too short for chosen max_lag.")

    indices = np.arange(max_lag, T - 1)
    # Step 1: Create lagged predictors and corresponding labels
    X_lagged = []
    feature_names = []  # stores (var_idx, lag)
    for j in range(n):  # variable index
        for tau in range(1, max_lag + 1):  # lag from 1 to max_lag
            col = series[max_lag - tau : T - tau, j]
            X_lagged.append(col)
            feature_names.append((j, tau))

    X_lagged = np.column_stack(X_lagged)  # shape: (T - max_lag, n * max_lag)
    Y_all = series[max_lag:, :]  # aligned target matrix

    # Step 2: Initialize causal graph
    G = nx.MultiDiGraph()
    G.add_nodes_from(var_names)

    # Step 3: Loop over each variable and infer parents from lagged predictors
    selected_sets = []
    for i in range(n):
        print(f"Estimating edges for node {i} ({var_names[i]})")

        Y = Y_all[:, [i]]  # shape: (T - max_lag, 1)
        output_base = None
        report_candidate_ids = None
        if method == "standard":
            Z_init = []
            for tau in range(1, max_lag + 1):
                Z_init.append(series[max_lag - tau : T - tau, i])  # lagged Y_i
            Z_init = np.column_stack(Z_init)  # shape: (T - max_lag, max_lag)
            S = standard_optimal_causation_entropy(
                X_lagged,
                Y,
                Z_init,
                rng,
                alpha_forward,
                alpha_backward,
                n_shuffles,
                information,
                metric,
                k_means,
                bandwidth,
            )
        if method == "alternative":
            S = alternative_optimal_causation_entropy(
                X_lagged,
                Y,
                rng,
                alpha_forward,
                alpha_backward,
                n_shuffles,
                information,
                metric,
                k_means,
                bandwidth,
            )
        if method == "information_lasso":
            S = information_lasso_optimal_causation_entropy(
                X_lagged,
                Y,
                rng,
                information=information,
                metric=metric,
                k_means=k_means,
                bandwidth=bandwidth,
                conditioning=information_lasso_conditioning,
                conditioning_size=information_lasso_conditioning_size,
                conditioning_repeats=information_lasso_conditioning_repeats,
            )
        if method == "information_screened":
            Z_init = np.column_stack(
                [series[max_lag - tau : T - tau, i] for tau in range(1, max_lag + 1)]
            )
            candidate_ids = [
                idx for idx, (source, _lag) in enumerate(feature_names) if source != i
            ]
            screened_local = information_screened_optimal_causation_entropy(
                X_lagged[:, candidate_ids],
                Y,
                Z_init,
                rng,
                retention=screen_retention,
                alpha_forward=alpha_forward,
                alpha_backward=alpha_backward,
                n_shuffles=n_shuffles,
                information=information,
                metric=metric,
                k_means=k_means,
                bandwidth=bandwidth,
                screen_mode=screen_mode,
                shadow_quantile=screen_shadow_quantile,
                n_shadows=screen_n_shadows,
                early_stop=screen_early_stop,
            )
            S = [candidate_ids[int(local_idx)] for local_idx in screened_local]
            output_base = Z_init
            report_candidate_ids = candidate_ids
        if method == "lasso":
            S = lasso_optimal_causation_entropy(X_lagged, Y, rng)
        for s in S:
            src_var, src_lag = feature_names[s]

            # Compute CMI and p-value for this edge
            X_predictor = X_lagged[:, [s]]  # predictor at this lag
            Y_target = Y  # target variable

            # Conditioning set: all other selected predictors for this target.
            # Screened oCSE preserves the target-history baseline used during
            # forward/backward refinement; legacy methods keep their semantics.
            other_selected = [idx for idx in S if idx != s]
            Z_selected = X_lagged[:, other_selected] if other_selected else None
            if output_base is None:
                Z_cond = Z_selected
            elif Z_selected is None:
                Z_cond = output_base
            else:
                Z_cond = np.hstack((output_base, Z_selected))

            # Compute conditional mutual information
            cmi = conditional_mutual_information(
                X_predictor,
                Y_target,
                Z_cond,
                method=information,
                metric=metric,
                k=k_means,
                bandwidth=bandwidth,
            )

            # Compute p-value using shuffle test
            test_result = shuffle_test(
                X_predictor,
                Y_target,
                Z_cond,
                cmi,
                alpha=alpha_backward,  # Use backward elimination alpha
                rng=rng,
                n_shuffles=n_shuffles,
                information=information,
                metric=metric,
                k_means=k_means,
                bandwidth=bandwidth,
            )

            if only_return_significant:
                G.add_edge(
                    var_names[src_var],
                    var_names[i],
                    lag=src_lag,
                    cmi=cmi,
                    p_value=test_result["P_value"],
                )
            else:
                G.add_edge(
                    var_names[src_var],
                    var_names[i],
                    lag=src_lag,
                    cmi=cmi,
                    p_value=test_result["P_value"],
                    significant=True,
                )

        selected_sets.append((i, Y, list(S), output_base, report_candidate_ids))

    # Report the remaining candidates only after every target is done, so the
    # extra shuffle tests below don't change the random stream used by the
    # forward/backward selection of later targets.
    if not only_return_significant:
        for i, Y, S, output_base, report_candidate_ids in selected_sets:
            # Report every tested candidate, including insignificant links,
            # so delay-analysis plots can show CMI versus lag. Conditioning
            # matches the significant edges above (selected set, minus the
            # candidate itself when it is selected).
            selected = set(S)
            n_features = len(feature_names)
            candidates_to_report = (
                report_candidate_ids
                if report_candidate_ids is not None
                else range(n_features)
            )
            for cand in candidates_to_report:
                if cand in selected:
                    continue
                src_var, src_lag = feature_names[cand]
                X_predictor = X_lagged[:, [cand]]
                Z_selected = X_lagged[:, S] if S else None
                if output_base is None:
                    Z_cond = Z_selected
                elif Z_selected is None:
                    Z_cond = output_base
                else:
                    Z_cond = np.hstack((output_base, Z_selected))

                cmi = conditional_mutual_information(
                    X_predictor,
                    Y,
                    Z_cond,
                    method=information,
                    metric=metric,
                    k=k_means,
                    bandwidth=bandwidth,
                )

                test_result = shuffle_test(
                    X_predictor,
                    Y,
                    Z_cond,
                    cmi,
                    alpha=alpha_backward,
                    rng=rng,
                    n_shuffles=n_shuffles,
                    information=information,
                    metric=metric,
                    k_means=k_means,
                    bandwidth=bandwidth,
                )

                G.add_edge(
                    var_names[src_var],
                    var_names[i],
                    lag=src_lag,
                    cmi=cmi,
                    p_value=test_result["P_value"],
                    significant=False,
                )

    return G


def standard_optimal_causation_entropy(
    X,
    Y,
    Z_init,
    rng,
    alpha1=0.05,
    alpha2=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    *,
    preserve_history=False,
    early_stop=False,
):
    r"""
    Execute the standard optimal Causation Entropy algorithm with initial conditioning set.

    This function implements the standard oCSE algorithm that begins with a non-empty
    initial conditioning set (typically lagged target variables). The algorithm combines
    forward selection and backward elimination phases to identify significant causal predictors.

    The conditional mutual information for candidate predictor :math:`X_j` given current
    conditioning set :math:`\mathbf{Z}` is:

    .. math::

        I(X_j; Y | \mathbf{Z}) = \sum_{x_j,y,\mathbf{z}} p(x_j,y,\mathbf{z}) \log \frac{p(x_j,y|\mathbf{z})}{p(x_j|\mathbf{z})p(y|\mathbf{z})}

    Parameters
    ----------
    X : array-like of shape (T, n)
        Predictor variables matrix.
    Y : array-like of shape (T, 1)
        Target variable column.
    Z_init : array-like of shape (T, p)
        Initial conditioning set (e.g., lagged target values).
    rng : numpy.random.Generator
        Random number generator for reproducible results.
    alpha1 : float, default=0.05
        Significance level for forward selection phase.
    alpha2 : float, default=0.05
        Significance level for backward elimination phase.
    n_shuffles : int, default=200
        Number of permutations for statistical testing.
    information : str, default='gaussian'
        Information measure estimator type.

    Returns
    -------
    S : list of int
        Indices of selected predictor variables that passed both forward and backward phases.
    """

    forward_pass = standard_forward(
        X,
        Y,
        Z_init,
        rng,
        alpha1,
        n_shuffles,
        information,
        metric,
        k_means,
        bandwidth,
        early_stop=early_stop,
    )

    S = backward(
        X,
        Y,
        forward_pass,
        rng,
        alpha2,
        n_shuffles,
        information,
        metric,
        k_means,
        bandwidth,
        Z_init=Z_init if preserve_history else None,
        early_stop=early_stop,
    )

    return S


def alternative_optimal_causation_entropy(
    X,
    Y,
    rng,
    alpha1=0.05,
    alpha2=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
):
    """
    Execute the alternative optimal Causation Entropy algorithm without initial conditioning.

    This variant of the oCSE algorithm starts with an empty conditioning set, building
    causal relationships purely from the forward selection process. This approach may
    be more suitable when no prior knowledge about lagged dependencies exists.

    Parameters
    ----------
    X : array-like of shape (T, n)
        Predictor variables matrix.
    Y : array-like of shape (T, 1)
        Target variable column.
    rng : numpy.random.Generator
        Random number generator for reproducible results.
    alpha1 : float, default=0.05
        Significance level for forward selection phase.
    alpha2 : float, default=0.05
        Significance level for backward elimination phase.
    n_shuffles : int, default=200
        Number of permutations for statistical testing.
    information : str, default='gaussian'
        Information measure estimator type.

    Returns
    -------
    S : list of int
        Indices of selected predictor variables.
    """

    forward_pass = alternative_forward(
        X, Y, rng, alpha1, n_shuffles, information, metric, k_means, bandwidth
    )

    S = backward(
        X,
        Y,
        forward_pass,
        rng,
        alpha2,
        n_shuffles,
        information,
        metric,
        k_means,
        bandwidth,
    )

    return S


def information_lasso_optimal_causation_entropy(
    X,
    Y,
    rng,
    criterion="bic",
    max_lambda=100,
    cross_val=10,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    conditioning: str = "auto",
    conditioning_size: int = 25,
    conditioning_repeats: int = 3,
):
    r"""
    Select predictors with information-weighted LASSO.

    With full conditioning, each candidate receives conditional mutual information
    given all other lagged predictors (including target history when it
    is not the candidate):

    .. math::

        w_j = \frac{I(X_j; Y \mid X_{-j})}{\sum_k I(X_k; Y \mid X_{-k})}.

    Auto uses full conditioning when the number of other predictors is within
    conditioning_size and the Gaussian sample count permits; otherwise it samples.
    Marginal MI and sampled CMI are explicit alternatives. Sampled CMI
    averages over independently drawn subsets of other predictors; it
    is not generally equal to full CMI.

    The weighted-LASSO objective is

    .. math::

        \min_{\boldsymbol{\beta}}
        \frac{1}{2n}\|\mathbf{y}-\mathbf{X}\boldsymbol{\beta}\|_2^2
        + \lambda \sum_j \frac{1}{w_j}|\beta_j|.

    It is solved with the standard scikit-learn LASSO solvers by scaling
    feature j by w_j. This is the usual reparameterization of a weighted
    l1 penalty. Candidates with zero information weight receive an infinite
    effective penalty and cannot enter the model.

    Parameters
    ----------
    X : array-like of shape (T, n)
        Predictor variables matrix.
    Y : array-like of shape (T, 1)
        Target variable column.
    rng : numpy.random.Generator
        Random number generator for reproducible sampled conditioning.
    criterion : str, default='bic'
        Information criterion used by LassoLarsIC when there are enough
        samples relative to predictors.
    max_lambda : int, default=100
        Maximum solver iterations for LassoLarsIC. LassoCV uses at least 1000
        iterations to avoid premature convergence in high dimensions.
    cross_val : int, default=10
        Number of cross-validation folds used by LassoCV in the
        high-dimensional regime.
    information : str, default='gaussian'
        Information estimator passed to conditional_mutual_information.
    metric : str, default='euclidean'
        Distance metric used by k-NN information estimators.
    k_means : int, default=5
        Number of neighbors used by k-NN information estimators.
    bandwidth : str or float, default='silverman'
        Bandwidth used by KDE information estimators.

    conditioning : str, default='auto'
        Full conditioning within conditioning_size and the Gaussian sample-count
        limit; otherwise sampled conditioning. Explicit modes: 'full', 'marginal', 'sampled'.
    conditioning_size : int, default=25
        Maximum number of other predictors in auto or each sampled set.
        Explicit full conditioning ignores this budget.
    conditioning_repeats : int, default=3
        Number of independent conditioning subsets per candidate.

    Returns
    -------
    S : list of int
        Indices of predictors with non-zero weighted-LASSO coefficients.

    Notes
    -----
    LassoLarsIC is used when the information criterion is identifiable from
    the sample size. When predictors are at least as numerous as the available
    samples, LassoCV uses the existing cross_val parameter to choose the
    regularization strength instead of falling back to a fixed default penalty.
    Ill-conditioned Gaussian conditioning emits a warning: accurate information
    weights do not guarantee reliable sparse support under near collinearity.
    """
    n_samples, n_features = X.shape
    if conditioning not in ("auto", "full", "marginal", "sampled"):
        raise ValueError("Unknown Information-LASSO conditioning strategy.")
    for name, argument in (
        ("conditioning_size", conditioning_size),
        ("conditioning_repeats", conditioning_repeats),
    ):
        if (
            isinstance(argument, (bool, np.bool_))
            or not isinstance(argument, (int, np.integer))
            or argument < 1
        ):
            raise ValueError(f"{name} must be a positive integer.")

    if n_features == 0:
        return []

    mode = conditioning
    if mode == "auto":
        exceeds_budget = n_features - 1 > conditioning_size
        insufficient_samples = information == "gaussian" and n_samples <= n_features + 1
        mode = "sampled" if exceeds_budget or insufficient_samples else "full"

    size = min(conditioning_size, n_features - 1)
    if information == "gaussian" and n_features > 1:
        # Centering leaves at most n_samples - 1 independent dimensions.
        # A joint covariance for scalar X_j, Y and Z requires |Z| + 2.
        max_size = n_samples - 3
        if mode == "full" and n_features - 1 > max_size:
            raise ValueError(
                "Full Gaussian CMI requires more samples than predictors "
                "plus one; use sampled conditioning or more observations."
            )
        if mode == "sampled":
            size = min(size, max_size)
            if size < 1:
                raise ValueError("Too few samples for nonempty Gaussian conditioning.")

    if mode == "sampled":
        rng = np.random.default_rng(rng)

    def check_gaussian_rank(joint: np.ndarray):
        """Reject an undefined Gaussian conditional covariance."""
        centered = joint - np.mean(joint, axis=0)
        scale = np.linalg.norm(centered, axis=0)
        message = (
            "Information-LASSO Gaussian conditioning has a singular "
            "joint covariance; remove redundant predictors or use "
            "smaller sampled conditioning sets."
        )
        if (
            not np.isfinite(centered).all()
            or not np.isfinite(scale).all()
            or np.any(scale == 0)
        ):
            raise ValueError(message)
        singular_values = np.linalg.svd(centered / scale, compute_uv=False)
        eps = np.finfo(singular_values.dtype).eps
        if (
            singular_values.size < joint.shape[1]
            or singular_values[-1] <= singular_values[0] * max(joint.shape) * eps
        ):
            raise ValueError(message)
        if singular_values[-1] <= singular_values[0] * np.sqrt(eps):
            warnings.warn(
                "Information-LASSO Gaussian conditioning is ill-conditioned; "
                "weighted-LASSO support may be unreliable even when Gaussian "
                "CMI can be evaluated stably.",
                RuntimeWarning,
                stacklevel=2,
            )

    if information == "gaussian" and mode == "full" and n_features > 1:
        check_gaussian_rank(np.column_stack((X, Y)))

    information_values = np.empty(n_features, dtype=float)
    candidates = np.arange(n_features)
    for j in candidates:
        others = candidates[candidates != j]
        if mode == "marginal" or others.size == 0:
            sets = [None]
        elif mode == "full" or size >= others.size:
            sets = [others]
        else:
            sets = [
                np.sort(rng.choice(others, size=size, replace=False))
                for _ in range(conditioning_repeats)
            ]

        values = []
        for indices in sets:
            Z = None if indices is None else X[:, indices]
            if information == "gaussian" and mode == "sampled" and Z is not None:
                check_gaussian_rank(np.column_stack((X[:, [j]], Y, Z)))
            value = conditional_mutual_information(
                X[:, [j]],
                Y,
                Z,
                method=information,
                metric=metric,
                k=k_means,
                bandwidth=bandwidth,
            )
            if not np.isfinite(value):
                raise ValueError(
                    "Information-LASSO received a non-finite information weight "
                    f"for predictor {j}."
                )
            values.append(max(0.0, value))
        information_values[j] = np.mean(values)

    total_information = information_values.sum()
    if total_information <= 0:
        return []

    weights = information_values / total_information
    X_weighted = X * weights.reshape(1, -1)

    if X.shape[0] > n_features + 1:
        model = LassoLarsIC(criterion=criterion, max_iter=max_lambda).fit(
            X_weighted, Y.flatten()
        )
    else:
        cv_folds = min(cross_val, X.shape[0])
        if cv_folds < 2:
            raise ValueError(
                "Information-LASSO requires at least two samples for "
                "high-dimensional cross-validation."
            )
        model = LassoCV(cv=cv_folds, max_iter=max(1000, max_lambda)).fit(
            X_weighted, Y.flatten()
        )

    return np.flatnonzero(model.coef_ != 0).tolist()


def _normal_score_polynomial_basis(A: np.ndarray) -> np.ndarray:
    """Map each column to standardized normal-score Hermite basis [z, z^2-1, z^3-3z]."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_samples, n_cols = arr.shape
    cols = []
    for j in range(n_cols):
        col = arr[:, j]
        if not np.all(np.isfinite(col)) or np.ptp(col) == 0.0:
            cols.append(np.zeros(n_samples, dtype=float))
            continue
        u = rankdata(col, method="average") / (n_samples + 1.0)
        z = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
        cols.extend([z, z**2 - 1.0, z**3 - 3.0 * z])
    return np.column_stack(cols) if cols else np.zeros((n_samples, 1), dtype=float)


def _circular_shadow(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create a temporal-dependence-preserving shadow copy by circular shift."""
    n_samples = arr.shape[0]
    min_shift = max(1, min(max(10, n_samples // 10), n_samples // 2))
    if n_samples - min_shift <= min_shift:
        return arr[rng.permutation(n_samples)]
    shift = int(rng.integers(min_shift, n_samples - min_shift))
    return np.roll(arr, shift, axis=0)


def _shadow_noise_floor(
    candidate_reps,
    Y_rep,
    Z_rep,
    rng: np.random.Generator,
    n_shadows: int,
    shadow_quantile: float,
    score_fn,
) -> float:
    """Calibrate an empirical conditional-independence noise floor using shadow copies."""
    n_candidates = len(candidate_reps)
    shadow_scores = np.empty(n_shadows, dtype=float)
    for m in range(n_shadows):
        col_idx = int(rng.integers(0, n_candidates))
        x_shadow = _circular_shadow(candidate_reps[col_idx], rng)
        val = score_fn(x_shadow, Y_rep, Z_rep)
        shadow_scores[m] = float(val) if np.isfinite(val) else 0.0
    return float(np.quantile(shadow_scores, shadow_quantile))


def information_screened_optimal_causation_entropy(
    X,
    Y,
    Z_init,
    rng,
    retention=None,
    alpha_forward=0.05,
    alpha_backward=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    screen_mode="auto",
    shadow_quantile=0.85,
    n_shadows=25,
    early_stop=True,
    min_rescue=2,
    max_adaptive_retention=0.40,
):
    r"""Screen with information-guided proposal and conditional rescue, then refine.

    ``X`` contains only external candidate predictors for one target. Target
    history is supplied separately through ``Z_init`` and is preserved in both
    conditional rescue and restricted oCSE refinement.

    When ``retention is None`` (default), candidate selection uses a
    shadow-calibrated adaptive noise floor (retaining candidates exceeding the
    ``shadow_quantile`` of circular-shifted shadow scores, bounded by
    ``min_rescue`` and ``max_adaptive_retention``). When ``retention`` is a
    float in ``(0, 1]``, an explicit soft retention target is used.

    When ``screen_mode='auto'``, ``information='gaussian'`` uses exact Gaussian
    Information-LASSO plus conditional Gaussian rescue, whereas nonparametric
    estimators (``'knn'``, ``'kde'``, ``'geometric_knn'``, ``'poisson'``) use
    fast multi-fidelity normal-score polynomial screening before exact
    nonparametric oCSE refinement.
    """
    if retention is not None and not 0 < retention <= 1:
        raise ValueError("retention must be None or in (0, 1].")
    if screen_mode not in ("auto", "exact", "multifidelity"):
        raise ValueError("screen_mode must be 'auto', 'exact', or 'multifidelity'.")
    if not 0 < shadow_quantile < 1:
        raise ValueError("shadow_quantile must be in (0, 1).")
    if (
        isinstance(n_shadows, (bool, np.bool_))
        or not isinstance(n_shadows, (int, np.integer))
        or n_shadows < 1
    ):
        raise ValueError("n_shadows must be a positive integer.")
    if (
        isinstance(min_rescue, (bool, np.bool_))
        or not isinstance(min_rescue, (int, np.integer))
        or min_rescue < 1
    ):
        raise ValueError("min_rescue must be a positive integer.")
    if not 0 < max_adaptive_retention <= 1:
        raise ValueError("max_adaptive_retention must be in (0, 1].")

    n_features = X.shape[1]
    if n_features == 0:
        return []

    rng = np.random.default_rng(rng)
    use_multifidelity = (
        screen_mode == "multifidelity"
        or (screen_mode == "auto" and information != "gaussian")
    )

    if use_multifidelity:
        phi_Y = _normal_score_polynomial_basis(Y)
        phi_Z0 = (
            _normal_score_polynomial_basis(Z_init) if Z_init is not None else None
        )
        phi_X = [_normal_score_polynomial_basis(X[:, [j]]) for j in range(n_features)]

        def _mf_score(x_rep, y_rep, z_rep):
            val = gaussian_conditional_mutual_information(x_rep, y_rep, z_rep)
            return float(val) if np.isfinite(val) else -np.inf

        stage1_scored = [
            (_mf_score(phi_X[j], phi_Y, phi_Z0), j) for j in range(n_features)
        ]
        stage1_scored.sort(key=lambda item: (-item[0], item[1]))
        floor1 = _shadow_noise_floor(
            phi_X, phi_Y, phi_Z0, rng, n_shadows, shadow_quantile, _mf_score
        )
        max_proposal = min(5, n_features)
        endpoint = [j for sc, j in stage1_scored if sc >= floor1][:max_proposal]
        selected = set(endpoint)

        remaining = [j for j in range(n_features) if j not in selected]
        if remaining:
            if endpoint:
                z_parts = ([phi_Z0] if phi_Z0 is not None else []) + [
                    phi_X[j] for j in endpoint
                ]
                phi_Z_rescue = np.hstack(z_parts)
            else:
                phi_Z_rescue = phi_Z0

            scored = [
                (_mf_score(phi_X[j], phi_Y, phi_Z_rescue), j) for j in remaining
            ]
            scored.sort(key=lambda item: (-item[0], item[1]))

            if retention is not None:
                target_size = int(math.ceil(retention * n_features))
                if len(selected) < n_features:
                    target_size = max(target_size, len(selected) + 1)
                target_size = min(n_features, target_size)
                n_add = max(0, target_size - len(selected))
                selected.update(j for _sc, j in scored[:n_add])
            else:
                floor2 = _shadow_noise_floor(
                    phi_X,
                    phi_Y,
                    phi_Z_rescue,
                    rng,
                    n_shadows,
                    shadow_quantile,
                    _mf_score,
                )
                max_cap = min(
                    n_features,
                    max(
                        len(selected) + min_rescue,
                        int(math.ceil(max_adaptive_retention * n_features)),
                    ),
                )
                max_add = max(0, max_cap - len(selected))
                above = [j for sc, j in scored if sc >= floor2]
                if len(above) < min_rescue:
                    chosen = [j for _sc, j in scored[: min(min_rescue, len(scored))]]
                else:
                    chosen = above[:max_add]
                selected.update(chosen)
    else:
        endpoint = information_lasso_optimal_causation_entropy(
            X,
            Y,
            rng,
            information=information,
            metric=metric,
            k_means=k_means,
            bandwidth=bandwidth,
            conditioning="marginal",
        )
        endpoint = [int(j) for j in endpoint]
        selected = set(endpoint)

        remaining = [j for j in range(n_features) if j not in selected]
        if remaining:
            Z_rescue = np.hstack((Z_init, X[:, endpoint])) if endpoint else Z_init

            def _exact_score(x_rep, y_rep, z_rep):
                val = conditional_mutual_information(
                    x_rep,
                    y_rep,
                    z_rep,
                    method=information,
                    metric=metric,
                    k=k_means,
                    bandwidth=bandwidth,
                )
                return float(val) if np.isfinite(val) else -np.inf

            scored = [(_exact_score(X[:, [j]], Y, Z_rescue), j) for j in remaining]
            scored.sort(key=lambda item: (-item[0], item[1]))

            if retention is not None:
                target_size = int(math.ceil(retention * n_features))
                if len(selected) < n_features:
                    target_size = max(target_size, len(selected) + 1)
                target_size = min(n_features, target_size)
                n_add = max(0, target_size - len(selected))
                selected.update(j for _sc, j in scored[:n_add])
            else:
                col_reps = [X[:, [j]] for j in range(n_features)]
                floor2 = _shadow_noise_floor(
                    col_reps,
                    Y,
                    Z_rescue,
                    rng,
                    n_shadows,
                    shadow_quantile,
                    _exact_score,
                )
                max_cap = min(
                    n_features,
                    max(
                        len(selected) + min_rescue,
                        int(math.ceil(max_adaptive_retention * n_features)),
                    ),
                )
                max_add = max(0, max_cap - len(selected))
                above = [j for sc, j in scored if sc >= floor2]
                if len(above) < min_rescue:
                    chosen = [j for _sc, j in scored[: min(min_rescue, len(scored))]]
                else:
                    chosen = above[:max_add]
                selected.update(chosen)

    screened = sorted(selected)
    refined_local = standard_optimal_causation_entropy(
        X[:, screened],
        Y,
        Z_init,
        rng,
        alpha1=alpha_forward,
        alpha2=alpha_backward,
        n_shuffles=n_shuffles,
        information=information,
        metric=metric,
        k_means=k_means,
        bandwidth=bandwidth,
        preserve_history=True,
        early_stop=early_stop,
    )
    return [screened[int(local_idx)] for local_idx in refined_local]


def lasso_optimal_causation_entropy(
    X, Y, rng, criterion="bic", max_lambda=100, cross_val=10
):
    r"""
    Execute LASSO-based variable selection for causal discovery.

    This method uses LASSO (Least Absolute Shrinkage and Selection Operator) regression
    for variable selection in causal discovery. The LASSO objective function is:

    .. math::

        \min_{\boldsymbol{\beta}} \frac{1}{2n} ||\mathbf{y} - \mathbf{X}\boldsymbol{\beta}||_2^2 + \lambda ||\boldsymbol{\beta}||_1

    where :math:`\lambda` is the regularization parameter that controls sparsity.

    Parameters
    ----------
    X : array-like of shape (T, n)
        Predictor variables matrix.
    Y : array-like of shape (T, 1)
        Target variable column.
    rng : numpy.random.Generator
        Random number generator (unused in current implementation).
    criterion : str, default='bic'
        Information criterion for regularization parameter selection.
    max_lambda : int, default=100
        Maximum number of LASSO iterations.
    cross_val : int, default=10
        Cross-validation folds (currently unused).

    Returns
    -------
    S : list of int
        Indices of variables with non-zero LASSO coefficients.

    Notes
    -----
    Uses LassoLarsIC when the number of samples exceeds the number of predictors plus one,
    otherwise falls back to standard LASSO regression.
    """

    n = X.shape[1]
    if X.shape[0] > n + 1:
        lasso = LassoLarsIC(criterion=criterion, max_iter=max_lambda).fit(
            X, Y.flatten()
        )
    else:
        lasso = Lasso(max_iter=max_lambda).fit(X, Y.flatten())
    S = np.where(lasso.coef_ != 0)[0].tolist()
    return S


def alternative_forward(
    X_full,
    Y,
    rng,
    alpha=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
):
    r"""
    Forward selection phase of oCSE without initial conditioning set.

    This function implements the forward selection phase starting with an empty conditioning
    set. At each step, it evaluates the conditional mutual information between each remaining
    candidate predictor and the target, conditioned on already selected predictors.

    The selection criterion at each step is:

    .. math::

        j^* = \arg\max_{j \in \text{candidates}} I(X_j^{(t)}; Y^{(t+\tau)} | \mathbf{S}^{(t)})

    where :math:`\mathbf{S}^{(t)}` represents the current set of selected predictors.

    Parameters
    ----------
    X_full : array-like of shape (T, n)
        Complete predictor matrix containing values at time t.
    Y : array-like of shape (T, 1)
        Target variable column containing values at time t+τ.
    rng : numpy.random.Generator
        Random number generator for permutation tests.
    alpha : float, default=0.05
        Significance level for permutation tests. Predictors must achieve
        conditional mutual information above the (1-α) percentile of the null distribution.
    n_shuffles : int, default=200
        Number of permutations to generate for statistical testing.
    information : str, default='gaussian'
        Information measure estimator type used for conditional mutual information computation.

    Returns
    -------
    S : list of int
        Indices of selected predictor variables that passed the significance test.

    Notes
    -----
    The algorithm terminates when no remaining candidate achieves statistical significance
    or when all candidates have been evaluated. Each selection updates the conditioning
    set for subsequent iterations.
    """
    n = X_full.shape[1]
    candidates = np.arange(n)
    S = []  # selected predictors
    Z = None  # current conditioning set

    while True:
        remaining = np.setdiff1d(candidates, S)
        if remaining.size == 0:
            break

        # 1. evaluate each remaining variable
        ent_values = np.zeros(remaining.size)
        for k, j in enumerate(remaining):
            Xj = X_full[:, [j]]  # keep 2-D shape
            ent_values[k] = conditional_mutual_information(
                Xj,
                Y,
                Z,
                method=information,
                metric=metric,
                k=k_means,
                bandwidth=bandwidth,
            )

        # 2. pick best
        j_best = remaining[ent_values.argmax()]
        X_best = X_full[:, [j_best]]
        mi_best = ent_values.max()

        # 3. permutation (shuffle) test
        passed = shuffle_test(
            X_best,
            Y,
            Z,
            mi_best,
            alpha,
            rng=rng,
            n_shuffles=n_shuffles,
            information=information,
            metric=metric,
            k_means=k_means,
            bandwidth=bandwidth,
        )["Pass"]
        if not passed:
            break

        # 4. accept and update conditioning set
        S.append(j_best)
        Z = X_full[:, S] if len(S) else None

    return S


def standard_forward(
    X_full,
    Y,
    Z_init,
    rng,
    alpha=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    early_stop=False,
):
    r"""
    Standard forward selection phase of oCSE with initial conditioning set.

    This function implements forward selection starting with a non-empty initial conditioning
    set Z_init, typically consisting of lagged values of the target variable. This approach
    incorporates prior knowledge about temporal dependencies in the causal discovery process.

    At each iteration, the algorithm selects the predictor that maximizes conditional mutual
    information with the target, given the current conditioning set:

    .. math::

        j^* = \arg\max_{j \in \text{candidates}} I(X_j^{(t)}; Y^{(t+\tau)} | \mathbf{Z}^{(t)})

    where :math:`\mathbf{Z}^{(t)} = \mathbf{Z}_{\text{init}} \cup \mathbf{S}^{(t)}` combines the initial
    conditioning set with currently selected predictors.

    Parameters
    ----------
    X_full : array-like of shape (T, n)
        Complete predictor matrix at time t.
    Y : array-like of shape (T, 1)
        Target variable at time t+τ.
    Z_init : array-like of shape (T, p)
        Initial conditioning set, typically containing lagged target values.
    rng : numpy.random.Generator
        Random number generator for permutation tests.
    alpha : float, default=0.05
        Forward selection significance threshold for permutation tests.
    n_shuffles : int, default=200
        Number of shuffles for significance testing.
    information : str, default='gaussian'
        Information measure estimator type.

    Returns
    -------
    S : list of int
        Indices of selected predictor variables from X_full.

    Notes
    -----
    The initial conditioning set Z_init remains constant throughout the forward selection,
    while newly selected predictors are added to form the complete conditioning set for
    subsequent iterations.
    """
    n = X_full.shape[1]
    candidates = list(range(n))
    S = []
    Z = Z_init.copy() if Z_init is not None else None

    while candidates:
        # 1. compute CMI for every remaining candidate
        ent_values = np.empty(len(candidates))
        for k, j in enumerate(candidates):
            Xj = X_full[:, [j]]  # (T,1)  keep 2‑D
            ent_values[k] = conditional_mutual_information(
                Xj,
                Y,
                Z,
                method=information,
                metric=metric,
                k=k_means,
                bandwidth=bandwidth,
            )

        # 2. take the arg‑max
        k_best = int(ent_values.argmax())
        j_best = candidates[k_best]
        X_best = X_full[:, [j_best]]
        mi_best = ent_values[k_best]

        # 3. permutation (shuffle) test
        passed = shuffle_test(
            X_best,
            Y,
            Z,
            mi_best,
            alpha=alpha,
            rng=rng,
            n_shuffles=n_shuffles,
            information=information,
            metric=metric,
            k_means=k_means,
            bandwidth=bandwidth,
            early_stop=early_stop,
        )["Pass"]

        if not passed:
            candidates.pop(k_best)
            continue

        # 4. accept predictor, update conditioning set / candidate list
        S.append(j_best)
        Z = np.hstack([Z, X_best]) if Z is not None else X_best
        candidates.pop(k_best)

    return S


def backward(
    X_full,
    Y,
    S_init,
    rng,
    alpha=0.05,
    n_shuffles=200,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    Z_init=None,
    early_stop=False,
):
    r"""
    Backward elimination phase of optimal Causation Entropy.

    This function performs backward elimination to remove spurious causal relationships
    identified during forward selection. For each predictor selected in the forward phase,
    it tests whether the predictor maintains statistical significance when conditioned on
    all other selected predictors.

    For each predictor :math:`X_j` in the selected set, the test evaluates:

    .. math::

        I(X_j^{(t)}; Y^{(t+\tau)} | \mathbf{S}_{-j}^{(t)}) > \text{threshold}

    where :math:`\mathbf{S}_{-j}^{(t)}` represents all selected predictors except :math:`X_j`.

    Parameters
    ----------
    X_full : array-like of shape (T, n)
        Complete predictor matrix at time t, unchanged throughout the process.
    Y : array-like of shape (T, 1)
        Target variable at time t+τ.
    S_init : list of int
        Indices of predictor variables selected during the forward phase.
    rng : numpy.random.Generator
        Random number generator for permutation order and significance testing.
    alpha : float, default=0.05
        Significance level for backward elimination tests.
    n_shuffles : int, default=200
        Number of permutation shuffles for statistical testing.
    information : str, default='gaussian'
        Information measure estimator type.

    Returns
    -------
    S_final : list of int
        Subset of S_init containing predictors that maintained statistical significance
        during backward elimination.

    Notes
    -----
    Predictors are evaluated in random order to avoid selection bias. A predictor is
    removed if its conditional mutual information with the target, given all other
    selected predictors, falls below the significance threshold.

    The backward phase is essential for controlling false positive rates in causal
    discovery, as forward selection may include predictors that become redundant
    when considered alongside other selected variables.
    """
    S = copy.deepcopy(S_init)  # working copy

    for j in rng.permutation(S_init):
        other_ids = [k for k in S if k != j]
        Z_selected = X_full[:, other_ids] if other_ids else None
        if Z_init is None:
            Z = Z_selected
        elif Z_selected is None:
            Z = Z_init
        else:
            Z = np.hstack((Z_init, Z_selected))

        Xj = X_full[:, [j]]
        cmij = conditional_mutual_information(
            Xj, Y, Z, method=information, metric=metric, k=k_means, bandwidth=bandwidth
        )

        passed = shuffle_test(
            Xj,
            Y,
            Z,
            cmij,
            alpha=alpha,
            rng=rng,
            n_shuffles=n_shuffles,
            information=information,
            metric=metric,
            k_means=k_means,
            bandwidth=bandwidth,
            early_stop=early_stop,
        )["Pass"]
        if not passed:
            S.remove(j)  # prune j

    return S


def _build_z_neighbors(Z, shuffle_neighbors, rng):
    """Build local donor sets in rank-normalized conditioning space."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n_samples = Z.shape[0]
    if n_samples == 0:
        raise ValueError("Z must contain at least one sample.")
    if shuffle_neighbors < 1:
        raise ValueError("shuffle_neighbors must be at least 1.")
    if not np.isfinite(Z).all():
        raise ValueError("Z must contain only finite values.")
    k = min(int(shuffle_neighbors), n_samples)
    Z_search = rankdata(Z, axis=0, method="average") / n_samples
    Z_search += 1e-10 * rng.standard_normal(Z_search.shape)
    tree = cKDTree(Z_search)
    neighbors = tree.query(Z_search, k=k, p=np.inf, eps=0.0)[1]
    neighbors = np.asarray(neighbors, dtype=np.int64)
    if neighbors.ndim == 1:
        neighbors = neighbors.reshape(-1, 1)
    return neighbors


def _restricted_permutation(neighbors, rng):
    """Choose local donor indices while minimizing duplicate reuse."""
    n_samples = neighbors.shape[0]
    shuffled_neighbors = neighbors.copy()
    for row in shuffled_neighbors:
        rng.shuffle(row)
    order = rng.permutation(n_samples)
    permutation = np.empty(n_samples, dtype=np.int64)
    used = set()
    for sample_index in order:
        candidates = shuffled_neighbors[sample_index]
        chosen = None
        for candidate in candidates:
            candidate = int(candidate)
            if candidate not in used:
                chosen = candidate
                break
        if chosen is None:
            chosen = int(candidates[-1])
        permutation[sample_index] = chosen
        used.add(chosen)
    return permutation


def _indeterminate_shuffle_result(observed_cmi, n_completed=0, exceedances=0):
    """Report undefined significance without asserting a spurious discovery."""
    return {
        "Threshold": float("nan"),
        "Value": observed_cmi,
        "Pass": False,
        "P_value": float("nan"),
        "N_Completed": n_completed,
        "Early_Stopped": False,
        "N_Exceeded": exceedances,
    }


def shuffle_test(
    X,
    Y,
    Z,
    observed_cmi,
    alpha=0.05,
    n_shuffles=500,
    rng=None,
    information="gaussian",
    metric="euclidean",
    k_means=5,
    bandwidth="silverman",
    early_stop=False,
    shuffle_neighbors=5,
):
    r"""Test conditional mutual information with permutation surrogates.

    When the conditioning set Z is non-empty, surrogate predictors are generated
    by reassigning rows of X among nearest neighbors in rank-normalized Z-space.
    Small random jitter breaks distance ties in the neighbor search. This
    approximately preserves the X-Z dependence structure under the conditional
    independence null. When Z is absent, the function falls back to an ordinary
    global row permutation.

    For a completed test, the Monte Carlo p-value uses the finite-sample add-one
    correction

    .. math::

        p = \frac{1 + \#\{T_{null} \ge T_{obs}\}}{n_{shuffles} + 1}.

    Parameters
    ----------
    X : array-like of shape (T, k_x)
        Predictor variable(s) under test.
    Y : array-like of shape (T, 1)
        Target variable.
    Z : array-like of shape (T, k_z) or None
        Conditioning set. Local restricted shuffling is used when Z is non-empty.
    observed_cmi : float
        CMI value computed on the unshuffled data.
    alpha : float, default=0.05
        Significance level.
    n_shuffles : int, default=500
        Number of surrogate draws. A warning is issued if the minimum
        attainable corrected p-value exceeds alpha.
    rng : int, numpy.random.Generator, or None
        Random seed or generator.
    information : str, default='gaussian'
        Information estimator used to recompute surrogate CMI values.
    metric : str, default='euclidean'
        Metric forwarded to the information estimator.
    k_means : int, default=5
        Neighbor parameter forwarded to kNN-based estimators.
    bandwidth : str or float, default='silverman'
        Bandwidth forwarded to KDE-based estimators.
    early_stop : bool, default=False
        Opt-in futility stopping. Drawing stops once the smallest possible
        full-budget corrected p-value is already greater than alpha, so the
        candidate cannot pass even if every remaining shuffle is below the
        observed statistic.
    shuffle_neighbors : int, default=5
        Number of nearest neighbors in Z-space available as local X donors.

    Returns
    -------
    dict
        Dictionary containing:

        - 'Threshold': the (1-alpha) percentile of the completed null values
        - 'Value': the observed conditional mutual information
        - 'Pass': whether the corrected permutation p-value passes alpha
        - 'P_value': corrected p-value over the completed shuffles
        - 'N_Completed': number of shuffles actually drawn
        - 'Early_Stopped': whether drawing stopped before the full budget
        - 'N_Exceeded': completed null values greater than or equal to observed

    Notes
    -----
    For a full-budget run, ``Pass`` is defined by the corrected Monte Carlo
    p-value rather than the percentile threshold. This keeps the reported
    p-value and the significance decision consistent, including tied null
    statistics.

    When ``early_stop`` truncates the run, ``Threshold`` and ``P_value`` are
    based only on the completed shuffles and are therefore partial statistics.
    The stopping decision uses the full-budget lower bound

    ``(1 + N_Exceeded) / (n_shuffles + 1)``.

    Once this bound exceeds ``alpha``, the final corrected p-value cannot pass,
    regardless of the remaining shuffles.

    Early stopping consumes fewer random draws than a full run, so subsequent
    tests sharing the same generator observe a shifted random stream. Repeated
    runs with the same seed remain reproducible.

    Non-finite observed or surrogate CMI values make the significance test
    indeterminate. In that case, ``Pass`` is False, ``P_value`` and ``Threshold``
    are NaN, and ``N_Completed`` counts the surrogate draws attempted.

    References
    ----------
    Runge, J. (2018). Conditional independence testing based on a nearest-neighbor
    estimator of conditional mutual information. AISTATS/PMLR 84.

    Phipson, B. and Smyth, G. K. (2010). Permutation P-values should never be zero.
    Statistical Applications in Genetics and Molecular Biology, 9(1).
    """
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1.")
    if shuffle_neighbors < 1:
        raise ValueError("shuffle_neighbors must be at least 1.")
    minimum_p_value = 1 / (n_shuffles + 1)
    if minimum_p_value > alpha:
        warnings.warn(
            f"n_shuffles={n_shuffles} is too small for alpha={alpha}: "
            "the minimum attainable p-value exceeds alpha. No candidate "
            "can pass this test; increase n_shuffles.",
            UserWarning,
            stacklevel=2,
        )
    if not np.isfinite(observed_cmi):
        return _indeterminate_shuffle_result(observed_cmi)

    rng = np.random.default_rng(rng)
    null_cmi = np.empty(n_shuffles)
    neighbors = None

    if Z is not None:
        Z_array = np.asarray(Z)
        if Z_array.size > 0 and shuffle_neighbors < len(X):
            neighbors = _build_z_neighbors(Z_array, shuffle_neighbors, rng)

    gaussian_cache = (
        GaussianShuffleCache.build(X, Y, Z) if information == "gaussian" else None
    )

    exceedances = 0
    n_completed = n_shuffles

    for i in range(n_shuffles):
        if neighbors is None:
            permutation = rng.permutation(len(X))
        else:
            permutation = _restricted_permutation(neighbors, rng)

        if gaussian_cache is None:
            X_perm = X[permutation, :]
            null_cmi[i] = conditional_mutual_information(
                X_perm,
                Y,
                Z,
                method=information,
                metric=metric,
                k=k_means,
                bandwidth=bandwidth,
            )
        else:
            null_cmi[i] = gaussian_cache.evaluate(
                permutation,
                is_permutation=neighbors is None,
                observed_cmi=observed_cmi,
            )
        if not np.isfinite(null_cmi[i]):
            return _indeterminate_shuffle_result(observed_cmi, i + 1, exceedances)

        if null_cmi[i] >= observed_cmi:
            exceedances += 1

        if early_stop:
            full_budget_p_lower_bound = (1 + exceedances) / (n_shuffles + 1)
            if full_budget_p_lower_bound > alpha:
                n_completed = i + 1
                break

    null_cmi = null_cmi[:n_completed]
    threshold = np.percentile(null_cmi, 100 * (1 - alpha))
    p_value = (1 + exceedances) / (n_completed + 1)

    if n_completed < n_shuffles:
        passed = False
    else:
        passed = p_value <= alpha

    return {
        "Threshold": float(threshold),
        "Value": observed_cmi,
        "Pass": bool(passed),
        "P_value": float(p_value),
        "N_Completed": n_completed,
        "Early_Stopped": n_completed < n_shuffles,
        "N_Exceeded": exceedances,
    }


if __name__ == "__main__":
    from causationentropy.datasets.synthetic import logisic_dynamics

    data, A = logisic_dynamics()
    G = discover_network(data)
    print(data.shape)
    print(G)
