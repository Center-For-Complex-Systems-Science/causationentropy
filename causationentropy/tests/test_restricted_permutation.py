import pickle

import numpy as np
import pytest

from causationentropy.core import discovery
from causationentropy.core.information.conditional_mutual_information import (
    conditional_mutual_information,
)


def _reference_restricted_permutation(neighbors, rng):
    """Reference implementation before batching."""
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


@pytest.mark.parametrize(
    "bit_generator",
    [
        np.random.PCG64,
        np.random.PCG64DXSM,
        np.random.MT19937,
        np.random.Philox,
        np.random.SFC64,
    ],
)
@pytest.mark.parametrize(
    "shape", [(1, 1), (2, 1), (5, 5), (30, 3), (498, 5), (998, 10)]
)
@pytest.mark.parametrize("layout", ["random", "shared", "repeated"])
def test_restricted_permutation_matches_reference(bit_generator, shape, layout):
    n, k = shape
    if layout == "random":
        neighbors = np.random.default_rng(1).integers(n, size=shape, dtype=np.int64)
    elif layout == "shared":
        neighbors = np.zeros(shape, dtype=np.int64)
    else:
        neighbors = np.tile(np.arange(k, dtype=np.int64) % n, (n, 1))
    original = neighbors.copy()
    reference_rng = np.random.Generator(bit_generator(2))
    actual_rng = np.random.Generator(bit_generator(2))
    for _ in range(5):
        expected = _reference_restricted_permutation(neighbors, reference_rng)
        actual = discovery._restricted_permutation(neighbors, actual_rng)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.int64
        assert pickle.dumps(actual_rng.bit_generator.state) == pickle.dumps(
            reference_rng.bit_generator.state
        )
        np.testing.assert_array_equal(neighbors, original)


@pytest.mark.parametrize("early_stop", [False, True])
@pytest.mark.parametrize("effect", [0.0, 1.0])
def test_shuffle_test_matches_reference(monkeypatch, early_stop, effect):
    rng = np.random.default_rng(123)
    z = rng.normal(size=(80, 2))
    x = z[:, [0]] + rng.normal(size=(80, 1))
    y = z[:, [1]] + effect * x + rng.normal(size=(80, 1))
    observed = conditional_mutual_information(x, y, z, method="gaussian")
    assert np.isfinite(observed)
    reference_rng = np.random.default_rng(42)
    actual_rng = np.random.default_rng(42)
    kwargs = dict(observed_cmi=observed, n_shuffles=39, early_stop=early_stop)
    actual = discovery.shuffle_test(x, y, z, rng=actual_rng, **kwargs)
    monkeypatch.setattr(
        discovery, "_restricted_permutation", _reference_restricted_permutation
    )
    expected = discovery.shuffle_test(x, y, z, rng=reference_rng, **kwargs)
    assert actual == expected
    assert pickle.dumps(actual_rng.bit_generator.state) == pickle.dumps(
        reference_rng.bit_generator.state
    )
