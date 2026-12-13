import numpy as np
import pytest

from causationentropy.core.discovery import (
    _normal_score_polynomial_basis,
    discover_network,
    information_screened_optimal_causation_entropy,
)
from causationentropy.datasets.synthetic import linear_stochastic_gaussian_process


def test_discover_network_information_screened_gaussian_adaptive():
    """Adaptive shadow-calibrated Path B v2 recovers true causal links on Gaussian VAR."""
    rng = np.random.default_rng(7)
    T = 300
    X = np.zeros((T, 6))
    X[0] = rng.standard_normal(6)
    for t in range(1, T):
        eps = 0.3 * rng.standard_normal(6)
        X[t, 0] = 0.5 * X[t - 1, 0] + eps[0]
        X[t, 1] = 0.4 * X[t - 1, 1] + 0.7 * X[t - 1, 0] + eps[1]
        X[t, 2] = 0.4 * X[t - 1, 2] + 0.7 * X[t - 1, 1] + eps[2]
        X[t, 3:] = 0.4 * X[t - 1, 3:] + eps[3:]

    G = discover_network(
        X,
        method="information_screened",
        information="gaussian",
        max_lag=1,
        n_shuffles=80,
        random_state=42,
    )
    edges = {(u, v, d["lag"]) for u, v, d in G.edges(data=True)}
    assert ("X0", "X1", 1) in edges
    assert ("X1", "X2", 1) in edges
    # Target-history self-loops are conditioned on via Z_init, not emitted as external candidates
    assert all(u != v for u, v, _ in edges)


def test_discover_network_explicit_retention_backward_compat():
    """Explicit float screen_retention preserves PR #46 soft-retention behavior."""
    X_data, _ = linear_stochastic_gaussian_process(rho=0.6, n=6, T=180, p=0.25, seed=11)
    G = discover_network(
        X_data,
        method="information_screened",
        information="gaussian",
        max_lag=1,
        n_shuffles=50,
        random_state=42,
        screen_retention=0.40,
        screen_mode="exact",
        screen_early_stop=False,
    )
    assert set(G.nodes()) == {f"X{i}" for i in range(6)}


def test_discover_network_positional_args_backward_compat():
    """Appending screen_* kwargs preserves historical positional discover_network calls."""
    X_data, _ = linear_stochastic_gaussian_process(rho=0.5, n=4, T=120, p=0.3, seed=3)
    G = discover_network(
        X_data,
        "standard",
        "gaussian",
        1,
        0.05,
        0.05,
        None,
        "silverman",
        5,
        40,
        1,
        42,
        True,
    )
    assert len(G.nodes()) == 4


def test_only_return_significant_false_reports_external_candidates():
    """only_return_significant=False reports all external (source != target) lagged pairs."""
    X_data, _ = linear_stochastic_gaussian_process(rho=0.5, n=4, T=120, p=0.2, seed=5)
    G = discover_network(
        X_data,
        method="information_screened",
        information="gaussian",
        max_lag=2,
        n_shuffles=40,
        random_state=0,
        only_return_significant=False,
    )
    # 4 targets * (4 - 1) external sources * 2 lags = 24 edges
    assert G.number_of_edges() == 24
    for u, v, d in G.edges(data=True):
        assert u != v
        assert "significant" in d


def test_validation_errors():
    """Invalid screening parameters raise clear ValueError."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 4))
    Y = rng.standard_normal((80, 1))
    Z = rng.standard_normal((80, 1))

    with pytest.raises(ValueError, match="retention"):
        information_screened_optimal_causation_entropy(X, Y, Z, rng, retention=0.0)
    with pytest.raises(ValueError, match="retention"):
        information_screened_optimal_causation_entropy(X, Y, Z, rng, retention=1.5)
    with pytest.raises(ValueError, match="screen_mode"):
        information_screened_optimal_causation_entropy(
            X, Y, Z, rng, screen_mode="invalid"
        )
    with pytest.raises(ValueError, match="shadow_quantile"):
        information_screened_optimal_causation_entropy(
            X, Y, Z, rng, shadow_quantile=1.0
        )
    with pytest.raises(ValueError, match="n_shadows"):
        information_screened_optimal_causation_entropy(X, Y, Z, rng, n_shadows=0)
    with pytest.raises(ValueError, match="min_rescue"):
        information_screened_optimal_causation_entropy(X, Y, Z, rng, min_rescue=0)
    with pytest.raises(ValueError, match="max_adaptive_retention"):
        information_screened_optimal_causation_entropy(
            X, Y, Z, rng, max_adaptive_retention=0.0
        )


def test_empty_candidate_matrix():
    """Empty external candidate matrix returns an empty selection."""
    rng = np.random.default_rng(0)
    X = np.empty((60, 0))
    Y = rng.standard_normal((60, 1))
    Z = rng.standard_normal((60, 1))
    assert information_screened_optimal_causation_entropy(X, Y, Z, rng) == []


def test_conditional_rescue_recovers_hidden_suppression_parent():
    """Conditional rescue recovers a marginally cancelled parent."""
    rng = np.random.default_rng(123)
    T = 400
    X_hidden = rng.standard_normal((T, 1))
    X_obs = X_hidden + 0.5 * rng.standard_normal((T, 1))
    Y = 1.5 * (X_obs - X_hidden) + 0.25 * rng.standard_normal((T, 1))
    Z_init = rng.standard_normal((T, 1))
    X_noise = rng.standard_normal((T, 14))
    X_ext = np.hstack([X_obs, X_hidden, X_noise])

    selected = information_screened_optimal_causation_entropy(
        X_ext,
        Y,
        Z_init,
        rng,
        n_shuffles=80,
        information="gaussian",
        screen_mode="auto",
        early_stop=True,
    )
    assert 0 in selected
    assert 1 in selected


def test_multifidelity_knn_recovers_nonlinear_parent():
    """Multi-fidelity screening (screen_mode='auto' with knn) recovers nonlinear quadratic parent."""
    rng = np.random.default_rng(77)
    T = 350
    X_noise = rng.standard_normal((T, 8))
    X_true = rng.standard_normal((T, 1))
    Z_init = rng.standard_normal((T, 1))
    # Pure nonlinear quadratic coupling: linear correlation is ~0
    Y = X_true**2 - 1.0 + 0.2 * rng.standard_normal((T, 1))
    X_ext = np.hstack([X_true, X_noise])

    selected = information_screened_optimal_causation_entropy(
        X_ext,
        Y,
        Z_init,
        rng,
        n_shuffles=60,
        information="knn",
        k_means=5,
        screen_mode="auto",
        early_stop=True,
    )
    assert 0 in selected


def test_normal_score_polynomial_basis_handles_constant_column():
    """Constant columns do not produce NaNs in the normal-score basis."""
    arr = np.column_stack([np.ones(50), np.linspace(0, 1, 50)])
    basis = _normal_score_polynomial_basis(arr)
    assert np.all(np.isfinite(basis))
    assert basis.shape == (50, 4)
