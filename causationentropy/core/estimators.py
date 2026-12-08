"""Equation discovery with entropic regression (AlMomani, Sun and Bollt, 2020)."""

import warnings
from itertools import combinations_with_replacement

import numpy as np

from causationentropy.core.discovery import shuffle_test
from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
)


def polynomial_library(X, degree=2, include_bias=False, feature_names=None):
    r"""
    Build a library of monomial basis functions of the state variables.

    For :math:`d` state variables the library holds every monomial
    :math:`x_0^{p_0} x_1^{p_1} \cdots x_{d-1}^{p_{d-1}}` with
    :math:`1 \le p_0 + \dots + p_{d-1} \le` ``degree`` (plus the constant 1 when
    ``include_bias=True``), i.e. the standard polynomial basis of Eq. (3) in
    AlMomani, Sun and Bollt (2020).

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        State samples. A 1-D array is treated as a single variable.
    degree : int, default=2
        Highest total degree of the monomials. Must be at least 1.
    include_bias : bool, default=False
        If True, the first column is the constant 1.
    feature_names : list of str or None, default=None
        Names of the state variables, used in the term names. Defaults to
        ``['x0', 'x1', ...]``.

    Returns
    -------
    Phi : np.ndarray of shape (n_samples, n_terms)
        Basis functions evaluated at each sample.
    names : list of str
        Name of each column of ``Phi``, e.g. ``'x0'``, ``'x0^2'``, ``'x0 x1'``.

    Raises
    ------
    ValueError
        If ``degree < 1`` or ``feature_names`` has the wrong length.

    Examples
    --------
    >>> import numpy as np
    >>> Phi, names = polynomial_library(np.array([[2.0, 3.0]]), degree=2)
    >>> names
    ['x0', 'x1', 'x0^2', 'x0 x1', 'x1^2']
    >>> Phi.tolist()
    [[2.0, 3.0, 4.0, 6.0, 9.0]]

    References
    ----------
    A. A. R. AlMomani, J. Sun, and E. Bollt, "How entropic regression beats
    the outliers problem in nonlinear system identification," Chaos 30,
    013107 (2020). arXiv:1905.08061.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}.")
    n_samples, n_features = X.shape
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(n_features)]
    if len(feature_names) != n_features:
        raise ValueError(
            f"feature_names has {len(feature_names)} names for {n_features} variables."
        )

    columns, names = [], []
    if include_bias:
        columns.append(np.ones(n_samples))
        names.append("1")
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            columns.append(np.prod(X[:, combo], axis=1))
            powers = [(i, combo.count(i)) for i in sorted(set(combo))]
            names.append(
                " ".join(
                    feature_names[i] if p == 1 else f"{feature_names[i]}^{p}"
                    for i, p in powers
                )
            )
    return np.column_stack(columns), names


def central_difference(X, dt):
    r"""
    Estimate time derivatives with second-order central differences.

    .. math::

        \dot x(t_k) \approx \frac{x(t_{k+1}) - x(t_{k-1})}{2\,\Delta t},

    as used for the vector field estimates in AlMomani, Sun and Bollt (2020).
    The first and last samples have no central difference, so ``n_samples - 2``
    rows are returned; they belong to the states ``X[1:-1]``.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Uniformly sampled states. A 1-D array is treated as a single variable.
    dt : float
        Sampling interval. Must be positive.

    Returns
    -------
    np.ndarray of shape (n_samples - 2, n_features)
        Derivative estimates at ``X[1:-1]``.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.arange(5) * 0.5
    >>> central_difference(t**2, dt=0.5).ravel().tolist()
    [1.0, 2.0, 3.0]

    References
    ----------
    A. A. R. AlMomani, J. Sun, and E. Bollt, "How entropic regression beats
    the outliers problem in nonlinear system identification," Chaos 30,
    013107 (2020). arXiv:1905.08061.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}.")
    if X.shape[0] < 3:
        raise ValueError("central_difference needs at least 3 samples.")
    return (X[2:] - X[:-2]) / (2.0 * dt)


def _least_squares(Phi, f, S, intercept):
    """Least-squares fit of ``f`` on the columns ``S``; returns (coef, b0, output)."""
    if not S:
        b0 = float(np.mean(f)) if intercept else 0.0
        return np.zeros(0), b0, np.full(f.shape, b0)
    A = Phi[:, S]
    if intercept:
        # Fit the varying part separately from the intercept.  Appending a
        # column of ones to an uncentred target can lose the small variations
        # of f when its mean is large (for example, 1e6 + 1e-5 * x).
        A_mean = np.mean(A, axis=0)
        f_mean = float(np.mean(f))
        coef = np.linalg.lstsq(A - A_mean, f - f_mean, rcond=None)[0]
        b0 = f_mean - float(A_mean @ coef)
    else:
        coef = np.linalg.lstsq(A, f, rcond=None)[0]
        b0 = 0.0
    return coef, b0, A @ coef + b0


def _warn_if_alpha_unreachable(alpha, n_shuffles, selection_aware, stacklevel):
    # The smallest corrected p-value is 1 / (n_shuffles + 1).
    if selection_aware and 1 / (n_shuffles + 1) > alpha:
        warnings.warn(
            f"n_shuffles={n_shuffles} is too small for alpha={alpha}: the "
            "minimum attainable p-value exceeds alpha, so the selection-aware "
            "forward test can never accept a term; increase n_shuffles.",
            UserWarning,
            stacklevel=stacklevel,
        )


def entropic_regression(
    f,
    Phi,
    alpha=0.05,
    n_shuffles=100,
    information="knn",
    k=2,
    metric=None,
    bandwidth="silverman",
    fit_intercept=False,
    rng=None,
    selection_aware=True,
):
    r"""
    Select a sparse set of basis functions for ``f`` with entropic regression.

    Entropic regression (ER), introduced by AlMomani, Sun and Bollt (2020),
    solves the linear inverse problem
    :math:`f = \Phi a + \xi` by greedy forward selection and backward elimination,
    like optimal causation entropy, but scores each basis function by the
    information its least-squares model output carries about ``f``. Write
    :math:`R(\Phi, f, S) = \Phi_S^\dagger f` for the least-squares coefficients on
    the columns :math:`S` and :math:`z_S = \Phi_S R(\Phi, f, S)` for the model output.

    *Forward stage.* Starting from :math:`S = \emptyset`, add the column

    .. math::

        p = \arg\max_{j \notin S} I(z_{S \cup \{j\}}; f \mid z_S)

    while that value passes a shuffle test (for :math:`S = \emptyset` the
    conditioning is dropped and the mutual information is used).

    *Backward stage.* Repeatedly find the column

    .. math::

        p = \arg\min_{j \in S} I(z_S; f \mid z_{S \setminus \{j\}})

    and remove it while that value fails the shuffle test.

    The coefficients are the least-squares solution on the final set.

    Parameters
    ----------
    f : array-like of shape (n_samples,)
        Target values, e.g. one component of the estimated vector field.
    Phi : array-like of shape (n_samples, n_terms)
        Basis functions evaluated at each sample.
    alpha : float, default=0.05
        Significance level of the shuffle tests. The paper's confidence
        parameter corresponds to ``1 - alpha``.
    n_shuffles : int, default=100
        Number of permutations per shuffle test (at least 1).
    information : str, default='knn'
        Conditional mutual information estimator, passed as ``method`` to
        :func:`~causationentropy.core.information.conditional_mutual_information.conditional_mutual_information`.
    k : int, default=2
        Number of neighbours for the k-NN estimators (the paper uses k = 2).
    metric : str or None, default=None
        Distance metric for the k-NN estimators. None uses ``'chebyshev'`` for
        ``information='knn'``, as in the KSG estimator, so the first forward step
        (no conditioning) and the later steps use the same distance; for the other
        estimators None picks the estimator default.
    bandwidth : str or float, default='silverman'
        Bandwidth for the KDE estimator.
    fit_intercept : bool, default=False
        If True, every least-squares fit also includes a constant term. The
        constant is always kept and is not selected by ER (see Notes).
    rng : int, np.random.Generator or None, default=None
        Seed or generator for the shuffle tests.
    selection_aware : bool, default=True
        If True, the forward stage uses a shuffle test that also repeats the
        least-squares fits and the choice of the best candidate on every
        permuted ``f`` (see Notes). When ``f`` is independent of ``Phi`` and
        the samples are exchangeable, the chance of selecting any term is then
        at most ``alpha``. It costs about one estimate per remaining candidate
        per shuffle instead of one per shuffle. Set it to False for the forward
        test of the paper (SI.3, Algorithm 2), run with the p-value rule and
        shuffles of :func:`~causationentropy.core.discovery.shuffle_test` (see
        Notes). The backward stage is the same in both cases.

    Returns
    -------
    support : list of int
        Selected column indices of ``Phi``, in increasing order.
    coef : np.ndarray of shape (n_terms,)
        Least-squares coefficients on ``support``; zero for all other columns.
    intercept : float
        Fitted constant (0.0 when ``fit_intercept=False``).

    Notes
    -----
    As in the dynamic tolerance of the paper (SI.3, Algorithm 2), each forward
    step accepts the best candidate only if its conditional mutual information
    is significant against values obtained after shuffling ``f``. The backward
    stage applies a shuffle test to the weakest term. All tests accept a term
    when the corrected permutation p-value :math:`(1 + N_{\geq}) / (B + 1)` is
    at most ``alpha``, where :math:`N_{\geq}` is the number of the :math:`B`
    shuffled values that are at least the observed one [PhipsonSmyth2010]_. The
    paper compares with the :math:`(1-\alpha)` percentile of the shuffled values
    instead. Even when the shuffled values follow the exact null distribution,
    that rule passes slightly more often than ``alpha`` with few shuffles (about
    6.7% for ``alpha=0.05`` and 50 shuffles), while the corrected p-value passes
    at most ``alpha`` of the time.

    The backward stage, and the forward stage with ``selection_aware=False``,
    use :func:`~causationentropy.core.discovery.shuffle_test`. When there is a
    conditioning output, it gives each sample the ``f`` value of a sample with a
    similar conditioning output (a local shuffle; a value can be used twice when
    all nearby samples are taken), which keeps the dependence of ``f`` on that
    output approximately. With no conditioning output it permutes all samples.
    The paper permutes all samples in every step. So ``selection_aware=False``
    follows the forward test of the paper, but not exactly: it differs in the
    p-value rule and, in steps with a conditioning output, in the shuffle.

    The test of the paper (``selection_aware=False``) keeps the model outputs
    fitted on the original ``f`` and tests only the candidate that was already
    chosen as the best one. It does not account for the fitting or for picking
    the best of several candidates, so on data where ``f`` is independent of
    ``Phi`` it selects at least one term more often than ``alpha``. With
    ``selection_aware=True`` (the default), the forward stage instead permutes
    ``f``, refits every least-squares model on the permuted values, and records
    the largest score over all remaining candidates; the observed best score is
    accepted if its corrected p-value against these maxima is at most ``alpha``.
    This follows the idea of the maximum-statistic test of Novelli et al.
    [Novelli2019]_ (used in IDTxl) and the max-T test of Westfall and Young
    [WestfallYoung1993]_: the null takes the maximum over all candidates. Unlike
    IDTxl, which permutes each candidate source, it permutes ``f`` and refits
    the models, because the ER score depends on the fit. Unlike
    :func:`~causationentropy.core.discovery.shuffle_test`, it permutes all
    samples of ``f``, as the paper does, also when some terms are already
    selected; the permutation then breaks the dependence of ``f`` on the
    selected terms, so in later steps the test is approximate. The backward
    stage tests the weakest term, and choosing the weakest makes it easier, not
    harder, to remove a term, so it uses
    :func:`~causationentropy.core.discovery.shuffle_test` in both cases
    (Novelli et al. use a minimum-statistic test there, which keeps terms more
    easily). An undefined (NaN) score is never chosen as the best candidate, and
    an undefined shuffled value makes the selection-aware test reject the term.
    An infinite score, which the Gaussian estimator gives when a model fits
    ``f`` exactly, is the largest possible score, and the term is kept.

    Both tests permute the samples, so they assume the samples are
    exchangeable. Samples from a time series usually are not: neighbouring
    samples are similar, permuting destroys this, and the null values become
    too small.

    In checks with 6 features, ``alpha=0.05`` and 100 shuffles, where ``f``
    was independent of ``Phi`` (independent normal samples), at least one term
    was selected in 4.8%, 3.5%, 4.0% and 2.5% of the runs with
    ``selection_aware=True`` for 200, 500, 1000 and 2000 samples (400, 400, 400
    and 200 runs), and in 18.2%, 17.2%, 14.0% and 20.0% with the test of the
    paper. With ``f = 0.5 x_0 - 0.5 x_3 + e`` (100 runs each), exactly the two
    true terms were selected in 14%, 58% and 96% of the runs with
    ``selection_aware=True`` for 200, 500 and 1000 samples, and in 25%, 70%
    and 96% with the test of the paper: the selection-aware test needs more
    samples to find weak terms. The cost can be larger for a weak term next to
    a strong one, likely because permuting all samples also breaks the
    dependence of ``f`` on the selected strong term: with
    ``f = 5 x_0 + 0.25 x_1 + e`` (standard normal ``e``, 200 samples, 40 runs),
    ``x_1`` was selected in 1 run with ``selection_aware=True`` and in 15 runs
    with the test of the paper (``x_0`` in all runs). With series of 1000
    samples where ``f`` and
    every column of ``Phi`` were independent AR(1) series with coefficient 0.8,
    at least one term was selected in 10.0% (selection-aware) and 29.0%
    (paper) of 200 runs, so neither test is exact for time series.
    The same limitation applies to the shuffle test of
    :func:`~causationentropy.core.discovery.discover_network`.

    Before every estimate, ``f`` and the model outputs are divided by the
    standard deviation of ``f``. Dividing all arguments by the same number does
    not change the k-NN neighbour counts or the Gaussian estimate, so these
    estimates are unchanged; a numeric KDE ``bandwidth`` applies to the divided
    values (rule-based bandwidths are not affected).

    Mutual information does not change when a constant is added to a variable,
    so a column of ones alone carries no information about ``f`` and is never
    the first term selected. Once other terms are selected it can still be
    selected, because it changes their least-squares fit. A constant offset is
    therefore best handled with ``fit_intercept`` instead of a column of ones in
    ``Phi``.

    The conditional mutual information is set to zero in two exact cases,
    where the true value is zero but an estimate on nearly identical vectors is
    not: when the new model output differs from the conditioning output only by
    a constant (up to 1e-12 times the standard deviation of ``f``), for example
    when a candidate column is a copy or a multiple of a selected one; and when
    ``f`` minus the conditioning output is constant (standard deviation below
    1e-10 times that of ``f``), so that ``f`` is a function of the conditioning
    output. Both tolerances, and the one for a constant output, also allow for
    a few units in the last place of ``f``. This accounts for input
    quantization when ``f`` has a large mean without hiding weak terms. This
    stops the forward stage and lets the backward stage remove redundant terms
    on exact data. With noise-free states and numerical derivatives, ER can
    still add terms with tiny coefficients that fit the finite-difference error;
    exact derivatives (``X_dot``) or a smaller time step avoid this.

    The authors' MATLAB package ERFit (version 1.1.0) makes different default
    choices: a static tolerance, computed once per equation as the 0.99 quantile
    of :math:`I(f; f_\pi)` over 200 permutations :math:`\pi`; the constant term
    always added back after the backward stage and dropped again if its
    coefficient is smaller than the time step; and extra forward stopping rules.
    ``alpha=0.01`` and ``n_shuffles=200`` use the same level and number of
    permutations here, in the dynamic test with the corrected p-value.

    Each shuffle test costs ``n_shuffles`` estimates; with ``selection_aware=True``
    a forward test costs ``n_shuffles`` times the number of remaining candidates
    (plus the least-squares refits). The k-NN estimator builds
    full distance matrices, so the cost per estimate grows as
    :math:`O(n^2)` in the number of samples.

    References
    ----------
    A. A. R. AlMomani, J. Sun, and E. Bollt, "How entropic regression beats
    the outliers problem in nonlinear system identification," Chaos 30,
    013107 (2020). arXiv:1905.08061.

    .. [Novelli2019] L. Novelli, P. Wollstadt, P. Mediano, M. Wibral, and
       J. T. Lizier, "Large-scale directed network inference with
       multivariate transfer entropy and hierarchical statistical testing,"
       Network Neuroscience 3(3), 827-847 (2019).
    .. [WestfallYoung1993] P. H. Westfall and S. S. Young, Resampling-Based
       Multiple Testing: Examples and Methods for p-Value Adjustment, Wiley
       (1993).
    .. [PhipsonSmyth2010] B. Phipson and G. K. Smyth, "Permutation P-values
       should never be zero: calculating exact P-values when permutations are
       randomly drawn," Statistical Applications in Genetics and Molecular
       Biology 9(1) (2010). doi:10.2202/1544-6115.1585.
    """
    f = np.asarray(f, dtype=float).ravel()
    Phi = np.asarray(Phi, dtype=float)
    if Phi.ndim == 1:
        Phi = Phi.reshape(-1, 1)
    if Phi.shape[0] != f.size:
        raise ValueError(f"Phi has {Phi.shape[0]} rows but f has {f.size} samples.")
    rng = np.random.default_rng(rng)
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1.")
    _warn_if_alpha_unreachable(alpha, n_shuffles, selection_aware, stacklevel=3)
    if metric is None and information == "knn":
        metric = "chebyshev"
    scale = np.std(f)
    if scale == 0:
        scale = 1.0

    def col(v):
        return None if v is None else (v / scale).reshape(-1, 1)

    F = col(f)
    # Even after a centred fit, values such as 1e6 + 1e-5*x are quantized at
    # the spacing of numbers near 1e6.  Allow a few ULPs for that representation
    # error; a broad multiple of eps*max|f| would also hide real weak terms.
    max_abs_f = np.max(np.abs(f))
    rounding = 8.0 * np.spacing(max_abs_f)

    def cmi(out, cond, target=f):
        if np.ptp(out) <= 1e-12 * scale + rounding:
            return 0.0  # a constant output carries no information about f
        if cond is not None:
            if np.ptp(out - cond) <= 1e-12 * scale + rounding:
                return 0.0  # out is a function of cond, so I(out; f | cond) = 0
            if np.std(target - cond) <= 1e-10 * scale + rounding:
                return 0.0  # f is a function of cond, so I(out; f | cond) = 0
        return conditional_mutual_information(
            col(out),
            F if target is f else col(target),
            col(cond),
            method=information,
            metric=metric,
            k=k,
            bandwidth=bandwidth,
        )

    def significant(out, cond, value):
        if value <= 0.0:
            return False
        if value == np.inf:
            # Infinite estimate (Gaussian estimator, out fits f exactly): f is
            # a function of out, so the term is kept. shuffle_test would treat
            # the infinite value as undefined.
            return True
        result = shuffle_test(
            F,
            col(out),
            col(cond),
            value,
            alpha=alpha,
            n_shuffles=n_shuffles,
            rng=rng,
            information=information,
            metric=metric,
            k_means=k,
            bandwidth=bandwidth,
        )
        return bool(result["Pass"])

    def output(S, target=f):
        return _least_squares(Phi, target, S, fit_intercept)[2] if S else None

    def significant_selection_aware(S, candidates, value):
        # Null of the whole forward step: permute f, refit every model on the
        # permuted values, and keep the largest score over the candidates.
        if np.isnan(value) or value <= 0.0:
            return False
        null = np.empty(n_shuffles)
        for b in range(n_shuffles):
            fp = f[rng.permutation(f.size)]
            zp = output(S, fp)
            # np.max (not max) so that a NaN score is not silently dropped.
            null[b] = np.max([cmi(output(S + [j], fp), zp, fp) for j in candidates])
        if np.any(np.isnan(null)):
            # Undefined null values: no decision, as in shuffle_test.
            return False
        # Corrected permutation p-value (Phipson and Smyth, 2010), the same
        # rule as shuffle_test: under an exact null it passes at most alpha
        # of the time.
        p_value = (1 + np.sum(null >= value)) / (n_shuffles + 1)
        return bool(p_value <= alpha)

    # Forward ER (Algorithm 1, lines 5-14).
    S = []
    while len(S) < Phi.shape[1]:
        z = output(S)
        candidates = [j for j in range(Phi.shape[1]) if j not in S]
        outs = [output(S + [j]) for j in candidates]
        values = [cmi(o, z) for o in outs]
        # An undefined (NaN) score cannot be the best candidate; an infinite
        # one (exact fit) is the best.
        best = int(np.argmax(np.where(np.isnan(values), -np.inf, values)))
        if selection_aware:
            passed = significant_selection_aware(S, candidates, values[best])
        else:
            passed = significant(outs[best], z, values[best])
        if not passed:
            break
        S.append(candidates[best])

    # Backward ER (Algorithm 1, lines 16-27).
    while S:
        full = output(S)
        values = [cmi(full, output([i for i in S if i != j])) for j in S]
        worst = int(np.argmin(values))
        cond = output([i for i in S if i != S[worst]])
        if significant(full, cond, values[worst]):
            break
        S.pop(worst)

    S = sorted(S)
    coef = np.zeros(Phi.shape[1])
    sol, intercept, _ = _least_squares(Phi, f, S, fit_intercept)
    coef[S] = sol
    return S, coef, intercept


class EntropicRegression:
    r"""
    Discover the equations of a dynamical system with entropic regression.

    For states :math:`x(t) \in \mathbb{R}^d` with :math:`\dot x = F(x)`, each
    component :math:`F_i` is written in a library of basis functions,
    :math:`F_i(x) = \sum_k a_{ik} \phi_k(x)`, and the sparse coefficients
    :math:`a_{ik}` are found separately for every :math:`i` with
    :func:`entropic_regression` [1]_. The default library is the monomials up to
    ``degree`` (:func:`polynomial_library`), and derivatives are estimated with
    :func:`central_difference` unless they are given.

    Parameters
    ----------
    degree : int, default=2
        Highest total degree of the polynomial library.
    fit_intercept : bool, default=False
        Fit a constant term in every equation (see :func:`entropic_regression`).
    alpha : float, default=0.05
        Significance level of the shuffle tests.
    n_shuffles : int, default=100
        Number of permutations per shuffle test.
    information : str, default='knn'
        Conditional mutual information estimator.
    k : int, default=2
        Number of neighbours for the k-NN estimators.
    metric : str or None, default=None
        Distance metric for the k-NN estimators (see :func:`entropic_regression`).
    bandwidth : str or float, default='silverman'
        Bandwidth for the KDE estimator.
    random_state : int, np.random.Generator or None, default=None
        Seed for the shuffle tests.
    selection_aware : bool, default=True
        Use the selection-aware shuffle test in the forward stage (see
        :func:`entropic_regression`). False uses the forward test of the paper,
        run with :func:`~causationentropy.core.discovery.shuffle_test` (see the
        Notes of :func:`entropic_regression`).

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features, n_terms)
        Coefficient of each library term (columns) in each equation (rows).
    intercept_ : np.ndarray of shape (n_features,)
        Constant term of each equation (zero unless ``fit_intercept=True``).
    support_ : list of list of int
        Selected library columns for each equation.
    terms_ : list of str
        Names of the library terms.
    feature_names_ : list of str
        Names of the state variables.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.linspace(0, 4, 201)
    >>> X = np.column_stack([np.exp(-0.5 * t), np.exp(-2.0 * t)])
    >>> X_dot = np.column_stack([-0.5 * X[:, 0], -2.0 * X[:, 1]])
    >>> model = EntropicRegression(degree=2, n_shuffles=50, random_state=0)
    >>> model = model.fit(X, X_dot=X_dot)
    >>> print("\n".join(model.equations(precision=2)))
    x0' = -0.50 x0
    x1' = -2.00 x1

    References
    ----------
    .. [1] A. A. R. AlMomani, J. Sun, and E. Bollt, "How entropic regression beats
           the outliers problem in nonlinear system identification," Chaos 30,
           013107 (2020). arXiv:1905.08061.
    """

    def __init__(
        self,
        degree=2,
        fit_intercept=False,
        alpha=0.05,
        n_shuffles=100,
        information="knn",
        k=2,
        metric=None,
        bandwidth="silverman",
        random_state=None,
        selection_aware=True,
    ):
        self.degree = degree
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.n_shuffles = n_shuffles
        self.information = information
        self.k = k
        self.metric = metric
        self.bandwidth = bandwidth
        self.random_state = random_state
        self.selection_aware = selection_aware

    def fit(self, X, dt=None, X_dot=None, feature_names=None):
        """
        Fit one sparse equation per state variable.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Uniformly sampled states. A 1-D array is treated as a single variable.
        dt : float or None, default=None
            Sampling interval, used to estimate derivatives with
            :func:`central_difference` when ``X_dot`` is None. The first and
            last samples are then dropped.
        X_dot : array-like of shape (n_samples, n_features) or None, default=None
            Known derivatives (or any target with one column per state variable,
            e.g. the next state of a map). Takes precedence over ``dt``.
        feature_names : list of str or None, default=None
            Names of the state variables. Defaults to ``['x0', 'x1', ...]``.

        Returns
        -------
        self : EntropicRegression
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X_dot is None:
            if dt is None:
                raise ValueError("Pass either dt or X_dot.")
            X_dot = central_difference(X, dt)
            X = X[1:-1]
        else:
            X_dot = np.asarray(X_dot, dtype=float)
            if X_dot.ndim == 1:
                X_dot = X_dot.reshape(-1, 1)
            if X_dot.shape != X.shape:
                raise ValueError(
                    f"X_dot has shape {X_dot.shape} but X has shape {X.shape}."
                )

        Phi, self.terms_ = polynomial_library(
            X, self.degree, feature_names=feature_names
        )
        self.feature_names_ = (
            list(feature_names)
            if feature_names is not None
            else [f"x{i}" for i in range(X.shape[1])]
        )
        rng = np.random.default_rng(self.random_state)
        self.coef_ = np.zeros((X.shape[1], Phi.shape[1]))
        self.intercept_ = np.zeros(X.shape[1])
        self.support_ = []
        _warn_if_alpha_unreachable(
            self.alpha, self.n_shuffles, self.selection_aware, stacklevel=3
        )
        for i in range(X.shape[1]):
            with warnings.catch_warnings():
                # Already warned once above, at the caller of fit.
                warnings.filterwarnings("ignore", message="n_shuffles=.* too small")
                S, coef, b0 = entropic_regression(
                    X_dot[:, i],
                    Phi,
                    alpha=self.alpha,
                    n_shuffles=self.n_shuffles,
                    information=self.information,
                    k=self.k,
                    metric=self.metric,
                    bandwidth=self.bandwidth,
                    fit_intercept=self.fit_intercept,
                    rng=rng,
                    selection_aware=self.selection_aware,
                )
            self.support_.append(S)
            self.coef_[i] = coef
            self.intercept_[i] = b0
        return self

    def predict(self, X):
        """
        Evaluate the discovered vector field at the states ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            States at which to evaluate the equations.

        Returns
        -------
        np.ndarray of shape (n_samples, n_features)
            Predicted derivatives.
        """
        Phi, _ = polynomial_library(X, self.degree)
        return Phi @ self.coef_.T + self.intercept_

    def equations(self, precision=3):
        """
        Return the discovered equations as strings, one per state variable.

        Parameters
        ----------
        precision : int, default=3
            Number of decimals for the coefficients.

        Returns
        -------
        list of str
            For example ``"x0' = -10.000 x0 + 10.000 x1"``.
        """
        lines = []
        for i, name in enumerate(self.feature_names_):
            parts = []
            if self.fit_intercept:
                parts.append(f"{self.intercept_[i]:.{precision}f}")
            for j in self.support_[i]:
                parts.append(f"{self.coef_[i, j]:.{precision}f} {self.terms_[j]}")
            rhs = " + ".join(parts).replace("+ -", "- ") if parts else "0"
            lines.append(f"{name}' = {rhs}")
        return lines
