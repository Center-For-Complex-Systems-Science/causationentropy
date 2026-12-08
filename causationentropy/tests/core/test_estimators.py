"""Tests for entropic regression equation discovery (issue #8)."""

import warnings

import numpy as np
import pytest

from causationentropy.core.estimators import (
    EntropicRegression,
    central_difference,
    entropic_regression,
    polynomial_library,
)


def _lorenz(T, dt, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    """Lorenz trajectory from fourth-order Runge-Kutta, and its exact vector field."""

    def F(x):
        return np.array(
            [
                sigma * (x[1] - x[0]),
                x[0] * (rho - x[2]) - x[1],
                x[0] * x[1] - beta * x[2],
            ]
        )

    X = np.empty((T, 3))
    x = np.array([-8.0, 7.0, 27.0])
    for t in range(T):
        X[t] = x
        k1 = F(x)
        k2 = F(x + dt / 2 * k1)
        k3 = F(x + dt / 2 * k2)
        k4 = F(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X, np.array([F(x) for x in X])


# Library order for 3 variables, degree 2:
# x, y, z, x^2, x y, x z, y^2, y z, z^2
LORENZ_COEF = np.array(
    [
        [-10.0, 10.0, 0, 0, 0, 0, 0, 0, 0],
        [28.0, -1.0, 0, 0, 0, -1.0, 0, 0, 0],
        [0, 0, -8.0 / 3.0, 0, 1.0, 0, 0, 0, 0],
    ]
)


class TestPolynomialLibrary:
    def test_names_and_values(self):
        Phi, names = polynomial_library(np.array([[2.0, 3.0]]), degree=3)
        assert names == [
            "x0", "x1", "x0^2", "x0 x1", "x1^2",
            "x0^3", "x0^2 x1", "x0 x1^2", "x1^3",
        ]  # fmt: skip
        assert Phi.tolist() == [[2, 3, 4, 6, 9, 8, 12, 18, 27]]

    def test_bias_and_feature_names(self):
        Phi, names = polynomial_library(
            np.array([1.0, 2.0]), degree=2, include_bias=True, feature_names=["u"]
        )
        assert names == ["1", "u", "u^2"]
        assert Phi.tolist() == [[1, 1, 1], [1, 2, 4]]

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            polynomial_library(np.ones((3, 2)), degree=0)
        with pytest.raises(ValueError):
            polynomial_library(np.ones((3, 2)), feature_names=["a"])


class TestCentralDifference:
    def test_exact_for_quadratics(self):
        t = np.arange(10) * 0.1
        X = np.column_stack([3 * t**2, 1 - t])
        expected = np.column_stack([6 * t[1:-1], -np.ones(8)])
        assert np.allclose(central_difference(X, dt=0.1), expected)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            central_difference(np.arange(5.0), dt=0.0)
        with pytest.raises(ValueError):
            central_difference(np.arange(2.0), dt=0.1)


class TestEntropicRegressionFunction:
    def test_recovers_sparse_linear_model(self):
        rng = np.random.default_rng(0)
        Phi = rng.normal(size=(400, 6))
        f = 2.0 * Phi[:, 0] - 3.0 * Phi[:, 3] + 0.1 * rng.normal(size=400)
        S, coef, b0 = entropic_regression(f, Phi, n_shuffles=50, rng=1)
        assert S == [0, 3]
        assert coef[[0, 3]] == pytest.approx([2.0, -3.0], abs=0.03)
        assert np.all(coef[[1, 2, 4, 5]] == 0)
        assert b0 == 0.0

    @pytest.mark.parametrize("selection_aware", [True, False])
    @pytest.mark.parametrize("factor", [1.0, 2.0])
    def test_copied_column_gaussian(self, selection_aware, factor):
        # A column that is a multiple of a selected one adds nothing, so its
        # score is 0 (not NaN) and the true second term is still found.
        rng = np.random.default_rng(0)
        x0, x2 = rng.normal(size=100), rng.normal(size=100)
        Phi = np.column_stack([x0, factor * x0, x2])
        f = 2.0 * x0 + 1.5 * x2 + 0.1 * rng.normal(size=100)
        S, _, _ = entropic_regression(
            f,
            Phi,
            information="gaussian",
            n_shuffles=50,
            rng=1,
            selection_aware=selection_aware,
        )
        assert S == [0, 2]

    @pytest.mark.parametrize("selection_aware", [True, False])
    @pytest.mark.parametrize("information", ["gaussian", "knn"])
    def test_large_constant_offset(self, information, selection_aware):
        # The exact-fit checks must not depend on the mean of f. With a mean of
        # 1e6, the exact fit leaves rounding errors far above 1e-10 * std(f);
        # without a rounding allowance, the estimators then test x2 on rounding
        # noise (Gaussian: x2 was wrongly selected for 23 of 30 seeds). Without
        # an offset, f is fitted exactly and the Gaussian estimate can be +inf
        # (seed 9), which must count as the best score, not as undefined.
        seeds = range(10) if information == "gaussian" else range(3)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            Phi = rng.normal(size=(200, 3))
            small = 1e-5 * (Phi[:, 0] + Phi[:, 1])
            for offset in (0.0, 1e6):
                S, _, _ = entropic_regression(
                    offset + small,
                    Phi,
                    fit_intercept=True,
                    information=information,
                    n_shuffles=50,
                    rng=seed,
                    selection_aware=selection_aware,
                )
                assert S == [0, 1], (seed, offset)

    @pytest.mark.parametrize("selection_aware", [True, False])
    def test_large_constant_offset_keeps_resolvable_weak_term(self, selection_aware):
        # The numerical allowance for a large intercept must not become a
        # sparsity threshold.  At 1e6, a 1e-7 coefficient is well above the
        # float64 spacing and should remain detectable in exact data.
        rng = np.random.default_rng(123)
        Phi = rng.normal(size=(400, 3))
        f = 1e6 + 1e-5 * Phi[:, 0] + 1e-5 * Phi[:, 1] + 1e-7 * Phi[:, 2]
        S, _, _ = entropic_regression(
            f,
            Phi,
            fit_intercept=True,
            information="gaussian",
            n_shuffles=50,
            rng=1,
            selection_aware=selection_aware,
        )
        assert S == [0, 1, 2]

    @pytest.mark.parametrize("n_shuffles", [0, -1])
    def test_invalid_n_shuffles(self, n_shuffles):
        rng = np.random.default_rng(1)
        with pytest.raises(ValueError, match="at least 1"):
            entropic_regression(
                rng.normal(size=50), rng.normal(size=(50, 2)), n_shuffles=n_shuffles
            )

    def test_pure_noise_selects_nothing(self):
        rng = np.random.default_rng(2)
        S, coef, _ = entropic_regression(
            rng.normal(size=300), rng.normal(size=(300, 4)), n_shuffles=50, rng=3
        )
        assert S == []
        assert np.all(coef == 0)

    def test_fit_intercept(self):
        rng = np.random.default_rng(4)
        Phi = rng.normal(size=(300, 3))
        f = 5.0 + 2.0 * Phi[:, 1] + 0.1 * rng.normal(size=300)
        S, coef, b0 = entropic_regression(
            f, Phi, n_shuffles=50, fit_intercept=True, rng=5
        )
        assert S == [1]
        assert coef[1] == pytest.approx(2.0, abs=0.03)
        assert b0 == pytest.approx(5.0, abs=0.03)

    def test_exact_fit_stops_forward_stage(self):
        rng = np.random.default_rng(6)
        Phi = rng.normal(size=(200, 5))
        f = Phi[:, 2] - 0.5 * Phi[:, 4]
        S, coef, _ = entropic_regression(f, Phi, n_shuffles=50, rng=7)
        assert S == [2, 4]
        assert coef[[2, 4]] == pytest.approx([1.0, -0.5])

    def test_knn_uses_chebyshev_in_every_step(self, monkeypatch):
        # The first forward step has no conditioning; it must use the same
        # metric as the conditional steps.
        import causationentropy.core.estimators as est

        metrics = []
        original = est.conditional_mutual_information

        def recording(*args, **kwargs):
            metrics.append((args[2] is None, kwargs["metric"]))
            return original(*args, **kwargs)

        monkeypatch.setattr(est, "conditional_mutual_information", recording)
        rng = np.random.default_rng(8)
        Phi = rng.normal(size=(200, 3))
        f = Phi[:, 0] + 0.1 * rng.normal(size=200)
        entropic_regression(f, Phi, n_shuffles=20, rng=9)
        assert (True, "chebyshev") in metrics
        assert (False, "chebyshev") in metrics
        assert {m for _, m in metrics} == {"chebyshev"}

    def test_shape_mismatch(self):
        with pytest.raises(ValueError):
            entropic_regression(np.zeros(10), np.zeros((9, 2)))


class TestSelectionAware:
    def test_default_is_selection_aware(self, monkeypatch):
        # The default forward test refits on permuted targets; the paper's
        # test (selection_aware=False) never refits on a permuted target.
        import causationentropy.core.estimators as est

        rng = np.random.default_rng(10)
        Phi = rng.normal(size=(150, 4))
        f = Phi[:, 1] + rng.normal(size=150)
        a = entropic_regression(f, Phi, n_shuffles=30, rng=11)
        b = entropic_regression(f, Phi, n_shuffles=30, rng=11, selection_aware=True)
        assert a[0] == b[0]
        assert np.array_equal(a[1], b[1])

        targets = []
        original = est._least_squares

        def recording(Phi, f, S, intercept):
            targets.append(f)
            return original(Phi, f, S, intercept)

        monkeypatch.setattr(est, "_least_squares", recording)
        entropic_regression(f, Phi, n_shuffles=30, rng=11, selection_aware=False)
        assert all(np.array_equal(t, f) for t in targets)

    def test_recovers_sparse_linear_model(self):
        rng = np.random.default_rng(0)
        Phi = rng.normal(size=(400, 6))
        f = 2.0 * Phi[:, 0] - 3.0 * Phi[:, 3] + 0.1 * rng.normal(size=400)
        S, coef, _ = entropic_regression(
            f, Phi, n_shuffles=50, rng=1, selection_aware=True
        )
        assert S == [0, 3]
        assert coef[[0, 3]] == pytest.approx([2.0, -3.0], abs=0.03)

    def test_null_refits_on_permuted_target(self, monkeypatch):
        # The selection-aware null refits the least-squares models on each
        # permuted f: one fit per candidate per shuffle in the first step.
        import causationentropy.core.estimators as est

        targets = []
        original = est._least_squares

        def recording(Phi, f, S, intercept):
            targets.append(f)
            return original(Phi, f, S, intercept)

        monkeypatch.setattr(est, "_least_squares", recording)
        rng = np.random.default_rng(12)
        Phi = rng.normal(size=(100, 3))
        f = 0.5 * Phi[:, 0] + rng.normal(size=100)  # first score > 0, so shuffles run
        entropic_regression(f, Phi, n_shuffles=20, rng=13, selection_aware=True)
        permuted = [t for t in targets if not np.array_equal(t, f)]
        assert len(permuted) >= 20 * 3
        assert all(np.array_equal(np.sort(t), np.sort(f)) for t in permuted)

    def test_uses_corrected_p_value(self, monkeypatch):
        # A term passes only if (1 + #{null >= observed}) / (n_shuffles + 1)
        # <= alpha (Phipson and Smyth, 2010). With 19 shuffles and alpha 0.05,
        # one null maximum equal to the observed score gives p = 2/20 = 0.1, so
        # the term must fail. The 95th percentile of the 19 null maxima is then
        # at most the observed score, so the percentile rule would accept it.
        import causationentropy.core.estimators as est

        rng = np.random.default_rng(15)
        Phi = rng.normal(size=(120, 3))
        f = 0.6 * Phi[:, 0] + rng.normal(size=120)
        S, _, _ = entropic_regression(
            f, Phi, n_shuffles=19, rng=16, selection_aware=True
        )
        assert S == [0]  # strong term: no null maximum reaches it, p = 0.05

        calls = []
        original = est.conditional_mutual_information

        def one_tied_null(*args, **kwargs):
            # Calls 1-3 are the observed first-step scores of the 3 candidates;
            # call 4 is the first estimate on a permuted f. Return the observed
            # best score there, so one null maximum ties with it.
            value = original(*args, **kwargs)
            calls.append(value)
            return max(calls[:3]) if len(calls) == 4 else value

        monkeypatch.setattr(est, "conditional_mutual_information", one_tied_null)
        S, _, _ = entropic_regression(
            f, Phi, n_shuffles=19, rng=16, selection_aware=True
        )
        assert S == []

    @pytest.mark.parametrize("nan_call", [4, 5])
    def test_undefined_null_value_does_not_pass(self, monkeypatch, nan_call):
        # A NaN among the shuffled scores makes the test undecided, so the
        # term is not accepted (as in shuffle_test). Calls 4 and 5 are the
        # first and second candidate on the first permuted f.
        import causationentropy.core.estimators as est

        rng = np.random.default_rng(15)
        Phi = rng.normal(size=(120, 3))
        f = 0.6 * Phi[:, 0] + rng.normal(size=120)
        calls = []
        original = est.conditional_mutual_information

        def one_nan_null(*args, **kwargs):
            calls.append(1)
            value = original(*args, **kwargs)
            return np.nan if len(calls) == nan_call else value

        monkeypatch.setattr(est, "conditional_mutual_information", one_nan_null)
        S, _, _ = entropic_regression(
            f, Phi, n_shuffles=19, rng=16, selection_aware=True
        )
        assert S == []

    def test_warns_when_alpha_unreachable(self):
        rng = np.random.default_rng(17)
        Phi = rng.normal(size=(60, 2))
        f = Phi[:, 0] + rng.normal(size=60)
        with pytest.warns(UserWarning, match="too small"):
            S, _, _ = entropic_regression(
                f, Phi, n_shuffles=10, rng=18, selection_aware=True
            )
        assert S == []

    def test_undefined_observed_score_is_not_chosen(self, monkeypatch):
        # Call 2 is the observed first-step score of the noise column 1. A NaN
        # there must not be chosen as the best candidate.
        import causationentropy.core.estimators as est

        rng = np.random.default_rng(15)
        Phi = rng.normal(size=(120, 3))
        f = 0.6 * Phi[:, 0] + rng.normal(size=120)
        calls = []
        original = est.conditional_mutual_information

        def one_nan_score(*args, **kwargs):
            calls.append(1)
            value = original(*args, **kwargs)
            return np.nan if len(calls) == 2 else value

        monkeypatch.setattr(est, "conditional_mutual_information", one_nan_score)
        S, _, _ = entropic_regression(
            f, Phi, n_shuffles=19, rng=16, selection_aware=True
        )
        assert S == [0]

    def test_warns_once_at_model_caller(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(60, 2))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            EntropicRegression(degree=1, n_shuffles=10, random_state=0).fit(X, X_dot=-X)
        too_small = [w for w in caught if "too small" in str(w.message)]
        assert len(too_small) == 1
        assert too_small[0].filename == __file__

    @pytest.mark.parametrize("selection_aware", [True, False])
    def test_model_passes_option(self, monkeypatch, selection_aware):
        import causationentropy.core.estimators as est

        seen = []
        original = est.entropic_regression

        def recording(*args, **kwargs):
            seen.append(kwargs["selection_aware"])
            return original(*args, **kwargs)

        monkeypatch.setattr(est, "entropic_regression", recording)
        rng = np.random.default_rng(14)
        X = rng.normal(size=(120, 2))
        X_dot = -X + 0.1 * rng.normal(size=(120, 2))
        EntropicRegression(
            degree=1, n_shuffles=20, random_state=0, selection_aware=selection_aware
        ).fit(X, X_dot=X_dot)
        assert seen == [selection_aware, selection_aware]


class TestEntropicRegressionModel:
    def test_lorenz_exact_derivatives(self):
        X, X_dot = _lorenz(400, 0.01)
        model = EntropicRegression(degree=2, n_shuffles=50, random_state=0)
        model.fit(X, X_dot=X_dot)
        assert model.support_ == [[0, 1], [0, 1, 5], [2, 4]]
        assert np.allclose(model.coef_, LORENZ_COEF, atol=1e-6)

    def test_lorenz_noisy_states(self):
        # Gaussian observation noise, derivatives from central differences
        # (the setting of Fig. 2 in AlMomani, Sun and Bollt, 2020).
        X, _ = _lorenz(500, 0.01)
        X = X + 0.01 * np.random.default_rng(1).normal(size=X.shape)
        model = EntropicRegression(degree=2, n_shuffles=50, random_state=0)
        model.fit(X, dt=0.01, feature_names=["x", "y", "z"])
        assert model.support_ == [[0, 1], [0, 1, 5], [2, 4]]
        nonzero = LORENZ_COEF != 0
        assert np.allclose(model.coef_[nonzero], LORENZ_COEF[nonzero], rtol=0.05)
        assert model.equations(precision=1) == [
            "x' = -10.0 x + 10.0 y",
            "y' = 27.8 x - 1.0 y - 1.0 x z",
            "z' = -2.7 z + 1.0 x y",
        ]

    def test_logistic_map(self):
        # X_dot can be any target, e.g. the next state of a map.
        x = np.empty(301)
        x[0] = 0.3
        for t in range(300):
            x[t + 1] = 3.9 * x[t] * (1 - x[t])
        x_next = x[1:] + 1e-4 * np.random.default_rng(2).normal(size=300)
        model = EntropicRegression(degree=3, n_shuffles=50, random_state=0)
        model.fit(x[:-1], X_dot=x_next)
        assert model.support_ == [[0, 1]]
        assert model.coef_[0, :2] == pytest.approx([3.9, -3.9], abs=1e-2)

    def test_predict(self):
        X, X_dot = _lorenz(300, 0.01)
        model = EntropicRegression(n_shuffles=30, random_state=0).fit(X, X_dot=X_dot)
        assert np.allclose(model.predict(X), X_dot, atol=1e-6)

    def test_reproducible_with_random_state(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 2))
        X_dot = np.column_stack([X[:, 0] * X[:, 1], -X[:, 1]]) + 0.05 * rng.normal(
            size=(200, 2)
        )
        a = EntropicRegression(n_shuffles=30, random_state=9).fit(X, X_dot=X_dot)
        b = EntropicRegression(n_shuffles=30, random_state=9).fit(X, X_dot=X_dot)
        assert a.support_ == b.support_
        assert np.array_equal(a.coef_, b.coef_)

    def test_fit_errors(self):
        X = np.ones((10, 2))
        with pytest.raises(ValueError, match="dt or X_dot"):
            EntropicRegression().fit(X)
        with pytest.raises(ValueError, match="shape"):
            EntropicRegression().fit(X, X_dot=np.ones((9, 2)))
