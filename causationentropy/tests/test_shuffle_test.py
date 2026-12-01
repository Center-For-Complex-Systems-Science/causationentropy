import warnings
from unittest.mock import patch

import numpy as np
import pytest

from causationentropy.core.discovery import (
    _build_z_neighbors,
    _restricted_permutation,
    shuffle_test,
)
from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
)


def test_build_z_neighbors_stays_local_in_rank_space():
    Z = np.array([[0.0], [0.0], [10.0], [10.0]])
    neighbors = _build_z_neighbors(Z, 2, np.random.default_rng(42))
    assert neighbors.shape == (4, 2)
    assert set(neighbors[0]) == {0, 1}
    assert set(neighbors[1]) == {0, 1}
    assert set(neighbors[2]) == {2, 3}
    assert set(neighbors[3]) == {2, 3}


def test_build_z_neighbors_is_invariant_to_column_rescaling():
    Z = np.random.default_rng(7).normal(size=(40, 2))
    scaled = Z * np.array([1e6, 0.01]) + np.array([10.0, 5.0])
    expected = _build_z_neighbors(Z, 5, np.random.default_rng(42))
    actual = _build_z_neighbors(scaled, 5, np.random.default_rng(42))
    np.testing.assert_array_equal(actual, expected)


def test_build_z_neighbors_breaks_ties_reproducibly():
    Z = np.zeros((16, 2))
    original = Z.copy()
    first = _build_z_neighbors(Z, 4, np.random.default_rng(42))
    repeated = _build_z_neighbors(Z, 4, np.random.default_rng(42))
    other = _build_z_neighbors(Z, 4, np.random.default_rng(43))
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, other)
    np.testing.assert_array_equal(Z, original)
    assert all(i in row for i, row in enumerate(first))


def test_build_z_neighbors_single_neighbor_shape():
    Z = np.arange(6, dtype=float)
    neighbors = _build_z_neighbors(Z, 1, np.random.default_rng(42))
    np.testing.assert_array_equal(neighbors, np.arange(6).reshape(-1, 1))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_build_z_neighbors_rejects_nonfinite_values(invalid):
    Z = np.array([[0.0], [invalid]])
    with pytest.raises(ValueError, match="finite values"):
        _build_z_neighbors(Z, 1, np.random.default_rng(42))


def test_restricted_permutation_uses_only_allowed_donors():
    neighbors = np.array(
        [
            [0, 1],
            [1, 0],
            [2, 3],
            [3, 2],
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(123)
    permutation = _restricted_permutation(neighbors, rng)
    assert permutation.shape == (4,)
    for sample_index, donor_index in enumerate(permutation):
        assert donor_index in neighbors[sample_index]


def test_shuffle_test_uses_local_permutation_when_z_is_present():
    X = np.arange(12, dtype=float).reshape(6, 2)
    Y = np.arange(6, dtype=float).reshape(-1, 1)
    Z = np.arange(6, dtype=float).reshape(-1, 1)
    local_permutation = np.array([1, 0, 3, 2, 5, 4])
    with patch(
        "causationentropy.core.discovery._restricted_permutation",
        return_value=local_permutation,
    ) as mock_restricted, patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ) as mock_cmi:
        shuffle_test(
            X,
            Y,
            Z,
            observed_cmi=1.0,
            n_shuffles=1,
            rng=42,
            shuffle_neighbors=2,
        )
    mock_restricted.assert_called_once()
    np.testing.assert_array_equal(mock_cmi.call_args.args[0], X[local_permutation, :])


def test_shuffle_test_uses_global_fallback_without_z():
    X = np.arange(12, dtype=float).reshape(6, 2)
    Y = np.arange(6, dtype=float).reshape(-1, 1)
    with patch(
        "causationentropy.core.discovery._restricted_permutation"
    ) as mock_restricted, patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ):
        shuffle_test(
            X,
            Y,
            None,
            observed_cmi=1.0,
            n_shuffles=3,
            rng=42,
        )
    mock_restricted.assert_not_called()


def test_shuffle_test_corrected_p_value_never_zero():
    X = np.arange(10, dtype=float).reshape(-1, 1)
    Y = np.arange(10, dtype=float).reshape(-1, 1)
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ):
        result = shuffle_test(
            X,
            Y,
            None,
            observed_cmi=1.0,
            n_shuffles=9,
            rng=42,
        )
    assert result["P_value"] == 0.1
    assert result["P_value"] > 0.0


def test_shuffle_test_local_path_is_reproducible_with_same_seed():
    data_rng = np.random.default_rng(123)
    Z = data_rng.normal(size=(80, 2))
    X = 1.5 * Z[:, [0]] + data_rng.normal(size=(80, 1))
    Y = -0.8 * Z[:, [1]] + data_rng.normal(size=(80, 1))
    observed = conditional_mutual_information(X, Y, Z, method="gaussian")
    result_1 = shuffle_test(
        X,
        Y,
        Z,
        observed_cmi=observed,
        n_shuffles=20,
        rng=999,
        information="gaussian",
        shuffle_neighbors=5,
    )
    result_2 = shuffle_test(
        X,
        Y,
        Z,
        observed_cmi=observed,
        n_shuffles=20,
        rng=999,
        information="gaussian",
        shuffle_neighbors=5,
    )
    assert result_1 == result_2


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_shuffle_test_rejects_nonfinite_observed_cmi(invalid):
    X = np.arange(20, dtype=float).reshape(-1, 1)
    Y = np.arange(20, dtype=float).reshape(-1, 1)
    Z = np.arange(20, dtype=float).reshape(-1, 1)

    result = shuffle_test(X, Y, Z, invalid, n_shuffles=20, rng=0)
    assert not result["Pass"]
    assert np.isnan(result["P_value"])
    assert np.isnan(result["Threshold"])
    assert result["N_Completed"] == 0


def test_shuffle_test_rejects_undefined_gaussian_observation():
    X = np.zeros((30, 1))
    Y = np.zeros((30, 1))
    Z = np.arange(30, dtype=float).reshape(-1, 1)
    observed = conditional_mutual_information(X, Y, Z, method="gaussian")
    assert np.isnan(observed)

    result = shuffle_test(X, Y, Z, observed, n_shuffles=99, rng=0)
    assert not result["Pass"]
    assert np.isnan(result["P_value"])
    assert result["N_Completed"] == 0


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_shuffle_test_rejects_nonfinite_surrogate_cmi(invalid):
    X = np.arange(20, dtype=float).reshape(-1, 1)
    Y = np.arange(20, dtype=float).reshape(-1, 1)

    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=invalid,
    ):
        result = shuffle_test(X, Y, None, observed_cmi=0.1, n_shuffles=20, rng=0)
    assert not result["Pass"]
    assert np.isnan(result["P_value"])
    assert result["N_Completed"] == 1


@pytest.mark.parametrize("alpha, n_shuffles", [(0.05, 18), (0.1, 8)])
@pytest.mark.parametrize("early_stop", [False, True])
def test_shuffle_test_warns_when_significance_is_unattainable(
    alpha, n_shuffles, early_stop
):
    X = np.arange(10, dtype=float).reshape(-1, 1)
    Y = X.copy()
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ), pytest.warns(UserWarning, match="minimum attainable p-value exceeds alpha"):
        result = shuffle_test(
            X,
            Y,
            None,
            1.0,
            alpha=alpha,
            n_shuffles=n_shuffles,
            rng=42,
            early_stop=early_stop,
        )
    assert not result["Pass"]
    if not early_stop:
        assert result["P_value"] == 1 / (n_shuffles + 1)


@pytest.mark.parametrize("alpha, n_shuffles", [(0.05, 19), (0.1, 9), (0.05, 20)])
def test_shuffle_test_does_not_warn_when_significance_is_attainable(alpha, n_shuffles):
    X = np.arange(10, dtype=float).reshape(-1, 1)
    Y = X.copy()
    with patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = shuffle_test(
            X, Y, None, 1.0, alpha=alpha, n_shuffles=n_shuffles, rng=42
        )
    assert result["Pass"]
    assert result["P_value"] == 1 / (n_shuffles + 1)


def test_shuffle_test_uses_seeded_neighbors_with_tied_conditioning_values():
    X = np.arange(16, dtype=float).reshape(-1, 1)
    Z = np.repeat([[0.0, 10.0], [1.0, 1000.0]], 8, axis=0)
    original = Z.copy()
    expected = _build_z_neighbors(Z, 4, np.random.default_rng(42))
    with patch(
        "causationentropy.core.discovery._restricted_permutation",
        wraps=_restricted_permutation,
    ) as mock_restricted, patch(
        "causationentropy.core.discovery.conditional_mutual_information",
        return_value=0.0,
    ) as mock_cmi:
        shuffle_test(X, X, Z, 1.0, n_shuffles=19, rng=42, shuffle_neighbors=4)
    for call in mock_restricted.call_args_list:
        np.testing.assert_array_equal(call.args[0], expected)
    assert mock_restricted.call_count == 19
    assert mock_cmi.call_count == 19
    for call in mock_cmi.call_args_list:
        assert call.args[2] is Z
    np.testing.assert_array_equal(Z, original)
