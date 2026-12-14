from unittest.mock import Mock

import numpy as np
import pytest

from causationentropy.core.discovery import discover_network, shuffle_test
from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
)
from causationentropy.core.information.vine_copula import (
    BivariateBSplineCopula,
    VineConditioningCache,
    to_pseudo_observations,
    vine_copula_conditional_mutual_information,
    vine_copula_shuffle_test,
)


def test_bivariate_bspline_copula_constraints_and_mi():
    """Fitted B-spline copula satisfies 2-increasing constraints and detects dependence."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(400)
    y_dep = 0.8 * x + 0.3 * rng.standard_normal(400)
    y_ind = rng.standard_normal(400)

    cop = BivariateBSplineCopula(n_internal=5, deg=3, lam=1.5e-2, grid_size=25)
    u = to_pseudo_observations(x)
    v_dep = to_pseudo_observations(y_dep)
    v_ind = to_pseudo_observations(y_ind)

    cop.fit(u, v_dep)
    inner = cop.Theta_opt[1:-1, 1:-1].ravel()
    assert np.all(cop._A @ inner + cop._b >= -1e-6)
    mi_dep = cop.mutual_information(u, v_dep)

    cop.fit(u, v_ind)
    mi_ind = cop.mutual_information(u, v_ind)
    assert mi_dep > mi_ind + 0.2


def _uncached_dvine_reference(u_target, conditioning, cop):
    """Fit the full D-vine triangle, independently of the cache."""
    variables = [*conditioning, u_target]
    left = {(i, i): u for i, u in enumerate(variables)}
    right = left.copy()
    for width in range(1, len(variables)):
        for i in range(len(variables) - width):
            j = i + width
            u = left[i, j - 1]
            v = right[i + 1, j]
            cop.fit(u, v)
            left[i, j], right[i, j] = cop.h_functions(u, v)
    return right[0, len(variables) - 1]


@pytest.mark.parametrize("n_cond", [0, 1, 2, 3, 4])
def test_vine_conditioning_cache_matches_sequential_dvine(n_cond):
    """Compare cached conditioning to a full, independently fitted D-vine."""
    rng = np.random.default_rng(7)
    u1 = to_pseudo_observations(rng.standard_normal(300))
    u2 = to_pseudo_observations(0.6 * u1 + 0.4 * rng.standard_normal(300))
    u3 = to_pseudo_observations(0.5 * u2 + 0.5 * rng.standard_normal(300))
    u4 = to_pseudo_observations(u1**2 + 0.2 * rng.standard_normal(300))
    ut = to_pseudo_observations(0.7 * u3 + 0.3 * u1 + 0.2 * rng.standard_normal(300))
    conditioning = [u1, u2, u3, u4][:n_cond]

    direct = _uncached_dvine_reference(ut, conditioning, BivariateBSplineCopula())
    cache = VineConditioningCache(conditioning, BivariateBSplineCopula())
    np.testing.assert_allclose(cache.condition(ut), direct, atol=1e-6, rtol=0)
    # A second candidate uses the same cache, but independently refits the
    # complete reference vine (including its conditioning substructure).
    other = to_pseudo_observations(rng.standard_normal(300))
    direct = _uncached_dvine_reference(other, conditioning, BivariateBSplineCopula())
    np.testing.assert_allclose(cache.condition(other), direct, atol=1e-6, rtol=0)


@pytest.mark.parametrize("method", ["standard", "alternative"])
@pytest.mark.parametrize("only_significant", [True, False])
def test_vine_edge_reporting_matches_selection(monkeypatch, method, only_significant):
    """Check all reported CMI/shuffle inputs, including unselected self-lags."""
    rng = np.random.default_rng(53)
    data = rng.normal(size=(40, 3))
    max_lag = 2
    params = {
        "vine_n_internal": 3,
        "vine_deg": 2,
        "vine_lam": 0.04,
        "vine_grid_size": 15,
    }
    # Isolate the reporting layer from stochastic parent selection.
    select = Mock(return_value=[0, 1])
    cmi = Mock(return_value=0.42)
    shuffle = Mock(return_value={"P_value": 0.03})
    monkeypatch.setattr(
        "causationentropy.core.discovery.vine_copula_optimal_causation_entropy",
        select,
    )
    monkeypatch.setattr(
        "causationentropy.core.discovery.conditional_mutual_information", cmi
    )
    monkeypatch.setattr("causationentropy.core.discovery.shuffle_test", shuffle)

    graph = discover_network(
        data,
        method=method,
        information="vine_copula",
        max_lag=max_lag,
        only_return_significant=only_significant,
        **params,
    )
    features = [(j, lag) for j in range(3) for lag in (1, 2)]
    lagged = np.column_stack(
        [data[max_lag - lag : len(data) - lag, j] for j, lag in features]
    )
    assert select.call_count == 3
    selected = {}
    for target, call in enumerate(select.call_args_list):
        external = [k for k, (src, _) in enumerate(features) if src != target]
        initial = [k for k, (src, _) in enumerate(features) if src == target]
        if method == "standard":
            selected[target] = external[:2]
            np.testing.assert_array_equal(call.args[0], lagged[:, external])
            np.testing.assert_array_equal(call.args[2], lagged[:, initial])
        else:
            selected[target] = [0, 1]
            np.testing.assert_array_equal(call.args[0], lagged)
            assert call.args[2] is None
        template = call.kwargs["cop_template"]
        for key, value in params.items():
            assert getattr(template, key[len("vine_") :]) == value

    expected_count = 6 if only_significant else 18
    assert graph.number_of_edges() == cmi.call_count == shuffle.call_count
    assert graph.number_of_edges() == expected_count
    for cmi_call, shuffle_call in zip(cmi.call_args_list, shuffle.call_args_list):
        x, y, z = cmi_call.args
        target = next(i for i in range(3) if np.array_equal(y[:, 0], data[2:, i]))
        candidate = next(
            k for k in range(len(features)) if np.array_equal(x[:, 0], lagged[:, k])
        )
        expected = []
        if method == "standard":
            expected = [
                k
                for k, (src, _) in enumerate(features)
                if src == target and k != candidate
            ]
        expected += [
            k for k in selected[target] if k != candidate and k not in expected
        ]
        np.testing.assert_array_equal(z, lagged[:, expected])
        for actual, wanted in zip(shuffle_call.args[:3], (x, y, z)):
            np.testing.assert_array_equal(actual, wanted)
        assert shuffle_call.args[3] == 0.42
        for key, value in params.items():
            assert cmi_call.kwargs[key] == shuffle_call.kwargs[key] == value
        src, lag = features[candidate]
        edge_data = graph.get_edge_data(f"X{src}", f"X{target}")
        edge = next(attrs for attrs in edge_data.values() if attrs["lag"] == lag)
        assert edge["cmi"] == 0.42 and edge["p_value"] == 0.03
        if not only_significant:
            assert edge["significant"] == (candidate in selected[target])


def test_cmi_dispatcher_vine_copula_and_validation():
    """conditional_mutual_information supports method='vine_copula' and validates params."""
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((300, 1))
    X = Z + 0.3 * rng.standard_normal((300, 1))
    Y = Z + 0.3 * rng.standard_normal((300, 1))
    Y_direct = X**2 + 0.2 * rng.standard_normal((300, 1))

    cmi_indep = conditional_mutual_information(X, Y, Z, method="vine_copula")
    cmi_dep = conditional_mutual_information(X, Y_direct, Z, method="vine_copula")
    assert np.isfinite(cmi_indep)
    assert cmi_dep > cmi_indep

    with pytest.raises(ValueError, match="n_internal"):
        BivariateBSplineCopula(n_internal=0)
    with pytest.raises(ValueError, match="deg"):
        BivariateBSplineCopula(deg=0)
    with pytest.raises(ValueError, match="lam"):
        BivariateBSplineCopula(lam=-0.1)
    with pytest.raises(ValueError, match="grid_size"):
        BivariateBSplineCopula(grid_size=3)


def test_vine_copula_shuffle_test_and_early_stop():
    """Circular-shift partial-copula permutation test distinguishes nonlinear dependence."""
    rng = np.random.default_rng(42)
    T = 400
    Z = rng.standard_normal((T, 1))
    X = rng.standard_normal((T, 1))
    Y_dep = X**2 + 0.3 * Z + 0.2 * rng.standard_normal((T, 1))
    Y_ind = 0.5 * Z + 0.5 * rng.standard_normal((T, 1))

    res_dep = shuffle_test(
        X,
        Y_dep,
        Z,
        0.1,
        alpha=0.05,
        n_shuffles=60,
        rng=10,
        information="vine_copula",
        early_stop=True,
    )
    res_ind = shuffle_test(
        X,
        Y_ind,
        Z,
        0.1,
        alpha=0.05,
        n_shuffles=60,
        rng=10,
        information="vine_copula",
        early_stop=True,
    )
    assert res_dep["Pass"] is True
    assert res_ind["Pass"] is False
    assert res_ind["Early_Stopped"] is True


def test_discover_network_vine_copula_coupled_logistic():
    """discover_network(..., information='vine_copula') recovers nonlinear coupled logistic edges."""
    rng = np.random.default_rng(345)
    N, T, burn_in = 4, 500, 300
    A_true = np.zeros((N, N), dtype=int)
    A_true[1, 0] = 1
    A_true[2, 1] = 1
    in_deg = np.maximum(A_true.sum(axis=1, keepdims=True), 1.0)
    W = A_true / in_deg
    has_inputs = (A_true.sum(axis=1) > 0).astype(float)

    X = np.zeros((T + burn_in, N))
    X[0] = rng.uniform(0.1, 0.9, size=N)
    for t in range(T + burn_in - 1):
        fx = 3.9 * X[t] * (1.0 - X[t])
        eff_eps = 0.25 * has_inputs
        X[t + 1] = np.clip(
            (1.0 - eff_eps) * fx + eff_eps * (W @ fx) + rng.normal(0, 0.01, N),
            1e-5,
            1.0 - 1e-5,
        )
    X = X[burn_in:]

    G = discover_network(
        X,
        method="standard",
        information="vine_copula",
        max_lag=1,
        n_shuffles=60,
        random_state=42,
        vine_n_internal=5,
        vine_deg=3,
        vine_lam=1.5e-2,
        vine_grid_size=25,
    )
    edges = {(u, v, d["lag"]) for u, v, d in G.edges(data=True)}
    assert ("X0", "X1", 1) in edges
    assert ("X1", "X2", 1) in edges
