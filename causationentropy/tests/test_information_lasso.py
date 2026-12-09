from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from causationentropy.core.discovery import (
    discover_network,
    information_lasso_optimal_causation_entropy,
)


def test_information_lasso_scales_features_by_information_weights():
    """CMI weights must alter the sparse-selection design matrix."""
    X = np.arange(10, dtype=float).reshape(5, 2) + 1.0
    Y = np.arange(5, dtype=float).reshape(-1, 1)
    rng = np.random.default_rng(0)

    fitted = MagicMock()
    fitted.fit.return_value = fitted
    fitted.coef_ = np.array([1.0, 0.0])

    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        side_effect=[3.0, 1.0],
    ) as cmi, patch(
        "causationentropy.core.discovery.LassoLarsIC",
        return_value=fitted,
    ):
        selected = information_lasso_optimal_causation_entropy(
            X,
            Y,
            rng,
            information="kde",
            metric="cityblock",
            k_means=7,
            bandwidth=0.5,
        )

    assert selected == [0]
    np.testing.assert_allclose(
        fitted.fit.call_args.args[0],
        X * np.array([0.75, 0.25]),
    )
    for j, call in enumerate(cmi.call_args_list):
        np.testing.assert_array_equal(call.args[2], np.delete(X, j, axis=1))
        assert call.kwargs == {
            "method": "kde",
            "metric": "cityblock",
            "k": 7,
            "bandwidth": 0.5,
        }


def test_information_lasso_uses_cross_validation_when_high_dimensional():
    """p >= n uses the existing cross_val parameter instead of fixed-alpha LASSO."""
    X = np.arange(20, dtype=float).reshape(4, 5) + 1.0
    Y = np.arange(4, dtype=float).reshape(-1, 1)
    rng = np.random.default_rng(0)

    fitted = MagicMock()
    fitted.fit.return_value = fitted
    fitted.coef_ = np.array([0.0, 1.0, 0.0, 0.0, -1.0])

    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        side_effect=[5.0, 4.0, 3.0, 2.0, 1.0],
    ), patch(
        "causationentropy.core.discovery.LassoCV",
        return_value=fitted,
    ) as lasso_cv:
        selected = information_lasso_optimal_causation_entropy(
            X,
            Y,
            rng,
            max_lambda=77,
            cross_val=10,
            conditioning="marginal",
        )

    assert selected == [1, 4]
    lasso_cv.assert_called_once_with(cv=4, max_iter=1000)


def test_information_lasso_returns_empty_when_all_information_is_zero():
    """No information signal should not fall back to ordinary LASSO."""
    X = np.random.default_rng(13).normal(size=(6, 3))
    Y = np.arange(6, dtype=float).reshape(-1, 1)

    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ), patch("causationentropy.core.discovery.LassoLarsIC") as lars, patch(
        "causationentropy.core.discovery.LassoCV"
    ) as lasso_cv:
        selected = information_lasso_optimal_causation_entropy(
            X,
            Y,
            np.random.default_rng(0),
        )

    assert selected == []
    lars.assert_not_called()
    lasso_cv.assert_not_called()


def test_information_lasso_rejects_nonfinite_information_weight():
    """Estimator failures should surface rather than silently changing selection."""
    X = np.random.default_rng(14).normal(size=(6, 2))
    Y = np.arange(6, dtype=float).reshape(-1, 1)

    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        side_effect=[1.0, np.nan],
    ):
        with pytest.raises(ValueError, match="non-finite information weight"):
            information_lasso_optimal_causation_entropy(
                X,
                Y,
                np.random.default_rng(0),
            )


def test_discover_network_forwards_information_lasso_estimator_options():
    """The public API estimator settings must reach Information-LASSO."""
    data = np.arange(36, dtype=float).reshape(12, 3)

    with patch(
        "causationentropy.core.discovery.information_lasso_optimal_causation_entropy",
        return_value=[],
    ) as information_lasso:
        graph = discover_network(
            data,
            method="information_lasso",
            information="kde",
            max_lag=1,
            metric="cityblock",
            bandwidth=0.4,
            k_means=9,
            n_shuffles=2,
        )

    assert graph.number_of_nodes() == 3
    assert information_lasso.call_count == 3
    for call in information_lasso.call_args_list:
        assert call.kwargs == {
            "information": "kde",
            "metric": "cityblock",
            "k_means": 9,
            "bandwidth": 0.4,
            "conditioning": "auto",
            "conditioning_size": 25,
            "conditioning_repeats": 3,
        }


@pytest.mark.parametrize("mode", ["auto", "full", "marginal", "sampled"])
def test_conditioning_modes(mode):
    X = np.random.default_rng(11).normal(size=(60, 6))
    Y = np.random.default_rng(12).normal(size=(60, 1))
    fitted = MagicMock()
    fitted.fit.return_value = fitted
    fitted.coef_ = np.ones(6)
    repeats = 3
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=1.0,
    ) as cmi, patch("causationentropy.core.discovery.LassoLarsIC", return_value=fitted):
        information_lasso_optimal_causation_entropy(
            X,
            Y,
            np.random.default_rng(4),
            conditioning=mode,
            conditioning_size=2,
            conditioning_repeats=repeats,
        )
    assert cmi.call_count == (18 if mode in ("auto", "sampled") else 6)
    for call in cmi.call_args_list:
        candidate, target, z = call.args
        j = next(i for i in range(6) if np.array_equal(candidate, X[:, [i]]))
        np.testing.assert_array_equal(target, Y)
        if mode == "marginal":
            assert z is None
        elif mode == "full":
            np.testing.assert_array_equal(z, np.delete(X, j, axis=1))
        else:
            assert z.shape == (60, 2)
            ids = [next(i for i in range(6) if np.array_equal(c, X[:, i])) for c in z.T]
            assert len(set(ids)) == 2 and j not in ids


def test_high_dimensional_auto_uses_seeded_nonempty_sets():
    X = np.random.default_rng(8).normal(size=(12, 20))
    Y = np.random.default_rng(9).normal(size=(12, 1))
    fitted = MagicMock()
    fitted.fit.return_value = fitted
    fitted.coef_ = np.ones(20)

    def record(seed):
        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            return_value=1.0,
        ) as cmi, patch("causationentropy.core.discovery.LassoCV", return_value=fitted):
            information_lasso_optimal_causation_entropy(
                X,
                Y,
                np.random.default_rng(seed),
                conditioning_repeats=2,
            )
        return [call.args[2] for call in cmi.call_args_list]

    a, b = record(42), record(42)
    assert len(a) == len(b) == 40
    for za, zb in zip(a, b):
        assert za.shape == (12, 9)
        np.testing.assert_array_equal(za, zb)
    with pytest.raises(ValueError, match="Full Gaussian CMI"):
        information_lasso_optimal_causation_entropy(
            X, Y, np.random.default_rng(42), conditioning="full"
        )


def test_single_candidate_uses_empty_conditioning():
    X = np.random.default_rng(1).normal(size=(40, 1))
    Y = np.random.default_rng(2).normal(size=(40, 1))
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ) as cmi:
        assert (
            information_lasso_optimal_causation_entropy(X, Y, np.random.default_rng(0))
            == []
        )
    assert cmi.call_args.args[2] is None


def test_ordinary_lasso_dispatch_remains_independent():
    data = np.random.default_rng(5).normal(size=(30, 3))
    with patch(
        "causationentropy.core.discovery.lasso_optimal_causation_entropy",
        return_value=[],
    ) as lasso, patch(
        "causationentropy.core.discovery.information_lasso_optimal_causation_entropy"
    ) as info:
        discover_network(data, method="lasso", max_lag=1)
    assert lasso.call_count == 3
    info.assert_not_called()


@pytest.mark.parametrize(
    "setting",
    [
        {"conditioning": "invalid"},
        {"conditioning_size": 0},
        {"conditioning_repeats": 1.5},
    ],
)
def test_invalid_conditioning_options(setting):
    X = np.ones((10, 2))
    with pytest.raises(ValueError):
        information_lasso_optimal_causation_entropy(
            X, X[:, [0]], np.random.default_rng(0), **setting
        )


def test_full_gaussian_rejects_singular_covariance():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 2))
    X[:, 1] = X[:, 0]
    Y = rng.normal(size=(40, 1))
    with pytest.raises(ValueError, match="singular joint covariance"):
        information_lasso_optimal_causation_entropy(X, Y, rng)


def test_sampled_weights_average_before_normalization():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    Y = rng.normal(size=(60, 1))
    fitted = MagicMock()
    fitted.fit.return_value = fitted
    fitted.coef_ = np.ones(3)
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        side_effect=[1.0, 3.0, 2.0, 4.0, 4.0, 6.0],
    ), patch("causationentropy.core.discovery.LassoLarsIC", return_value=fitted):
        information_lasso_optimal_causation_entropy(
            X,
            Y,
            rng,
            conditioning="sampled",
            conditioning_size=1,
            conditioning_repeats=2,
        )
    np.testing.assert_allclose(fitted.fit.call_args.args[0], X * [0.2, 0.3, 0.5])


@pytest.mark.parametrize("information", ["gaussian", "kde"])
@pytest.mark.parametrize("features", [26, 27])
def test_auto_conditioning_honors_default_budget(information, features):
    rng = np.random.default_rng(21)
    X = rng.normal(size=(200, features))
    Y = rng.normal(size=(200, 1))
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ) as cmi:
        assert (
            information_lasso_optimal_causation_entropy(
                X, Y, rng, information=information
            )
            == []
        )
    expected_calls = features if features == 26 else 3 * features
    assert cmi.call_count == expected_calls
    for call in cmi.call_args_list:
        assert call.args[2].shape == (200, 25)


def test_information_lasso_empty_candidates_skips_estimation():
    rng = np.random.default_rng(1)
    X = np.empty((10, 0))
    Y = rng.normal(size=(10, 1))
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information"
    ) as cmi:
        assert information_lasso_optimal_causation_entropy(X, Y, rng) == []
    cmi.assert_not_called()


def test_information_lasso_too_few_samples_for_conditioning():
    X = np.arange(6, dtype=float).reshape(3, 2)
    Y = X[:, [0]]
    with pytest.raises(ValueError, match="Too few samples"):
        information_lasso_optimal_causation_entropy(
            X, Y, np.random.default_rng(0), conditioning="sampled"
        )


@pytest.mark.parametrize("invalid", [0.0, np.nan, np.inf])
def test_information_lasso_invalid_gaussian_columns(invalid):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 2))
    X[:, 0] = invalid
    Y = rng.normal(size=(40, 1))
    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError, match="singular joint covariance"):
            information_lasso_optimal_causation_entropy(
                X, Y, rng, conditioning="full"
            )


def test_information_lasso_rejects_insufficient_cv_folds():
    rng = np.random.default_rng(5)
    X = np.ones((10, 12))
    Y = rng.normal(size=(10, 1))
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=1.0,
    ), patch("causationentropy.core.discovery.LassoCV") as solver:
        with pytest.raises(ValueError, match="at least two samples"):
            information_lasso_optimal_causation_entropy(
                X, Y, rng, conditioning="marginal", cross_val=1
            )
    solver.assert_not_called()
