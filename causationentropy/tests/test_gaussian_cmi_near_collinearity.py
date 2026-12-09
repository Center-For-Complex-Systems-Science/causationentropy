import numpy as np
import pytest

from causationentropy.core.discovery import (
    information_lasso_optimal_causation_entropy,
)
from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
    gaussian_conditional_mutual_information,
)
from causationentropy.core.information.gaussian_shuffle_cache import (
    GaussianShuffleCache,
)


@pytest.mark.parametrize("epsilon", [1e-4, 1e-6, 1e-8, 1e-10])
def test_gaussian_cmi_near_collinear_residual(epsilon):
    rng = np.random.default_rng(42)
    z, u, e = rng.normal(size=(3, 400, 1))
    x, y = z + epsilon * u, 0.8 * u + e
    design = np.column_stack((np.ones(len(z)), z))

    def residual(a):
        return a - design @ np.linalg.lstsq(design, a, rcond=None)[0]

    rho = np.corrcoef(residual(u).ravel(), residual(y).ravel())[0, 1]
    expected = -0.5 * np.log1p(-(rho**2))
    value = conditional_mutual_information(x, y, z)
    assert np.isfinite(value)
    np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-6)


def test_gaussian_cmi_cache_reference_near_collinearity():
    rng = np.random.default_rng(42)
    z, u, e = rng.normal(size=(3, 400, 1))
    x, y = z + 1e-9 * u, 0.8 * u + e
    cache = GaussianShuffleCache.build(x, y, z)
    assert cache is not None
    for indices in (np.arange(len(x)), rng.permutation(len(x))):
        expected = gaussian_conditional_mutual_information(x[indices], y, z)
        np.testing.assert_allclose(cache.evaluate(indices), expected, atol=1e-10)


@pytest.mark.parametrize("epsilon", [1e-8, 1e-10])
def test_information_lasso_warns_about_ill_conditioned_support(epsilon):
    rng = np.random.default_rng(42)
    z, u, e = rng.normal(size=(3, 400, 1))
    X = np.column_stack((z + epsilon * u, z))
    Y = 0.8 * u + e
    with pytest.warns(RuntimeWarning, match="weighted-LASSO support may be unreliable"):
        information_lasso_optimal_causation_entropy(X, Y, rng, conditioning="full")


def test_gaussian_cmi_eigensolver_failure_uses_qr(monkeypatch):
    rng = np.random.default_rng(42)
    z, u, e = rng.normal(size=(3, 400, 1))
    x, y = z + 1e-6 * u, 0.8 * u + e
    design = np.column_stack((np.ones(len(z)), z))

    def residual(a):
        return a - design @ np.linalg.lstsq(design, a, rcond=None)[0]

    rho = np.corrcoef(residual(u).ravel(), residual(y).ravel())[0, 1]
    expected = -0.5 * np.log1p(-(rho**2))
    calls = []

    def fail_eigensolver(matrix):
        calls.append(matrix.shape)
        raise np.linalg.LinAlgError("simulated eigensolver nonconvergence")

    monkeypatch.setattr(np.linalg, "eigvalsh", fail_eigensolver)
    value = gaussian_conditional_mutual_information(x, y, z)
    assert calls == [(3, 3)]
    np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-6)
