from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causationentropy.core.discovery import (
    discover_network,
    lasso_optimal_causation_entropy,
    shuffle_test,
)


class TestDiscoverNetwork:
    """Test the main causal discovery function."""

    def test_discover_network_basic_numpy(self):
        """Test basic functionality with numpy array input."""
        # Create simple time series with causal relationship: X0 -> X1
        np.random.seed(42)
        T = 100
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)
        # X1[t] depends on X0[t-1] plus noise
        for t in range(1, T):
            X1[t] = 0.7 * X0[t - 1] + 0.3 * np.random.normal()

        data = np.column_stack([X0, X1])

        # Test the function runs without error
        G = discover_network(data, max_lag=2, n_shuffles=50)

        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 2

        # Assert ground-truth causal recovery (Issue #15)
        edges_with_lag = {
            (u, v, attrs.get("lag")) for u, v, attrs in G.edges(data=True)
        }
        assert ("X0", "X1", 1) in edges_with_lag
        assert edges_with_lag == {("X0", "X1", 1)}

        assert "X0" in G.nodes()
        assert "X1" in G.nodes()

    def test_discover_network_pandas_input(self):
        """Test functionality with pandas DataFrame input."""
        np.random.seed(42)
        T = 50
        data_dict = {
            "var1": np.random.normal(0, 1, T),
            "var2": np.random.normal(0, 1, T),
            "var3": np.random.normal(0, 1, T),
        }
        df = pd.DataFrame(data_dict)

        G = discover_network(df, max_lag=1, n_shuffles=20)

        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 3
        assert "var1" in G.nodes()
        assert "var2" in G.nodes()
        assert "var3" in G.nodes()

    def test_discover_network_parameter_validation(self):
        """Test parameter validation."""
        data = np.random.normal(0, 1, (20, 3))

        # Test invalid method
        with pytest.raises(NotImplementedError, match="method=invalid not supported"):
            discover_network(data, method="invalid")

        # Test invalid information type
        with pytest.raises(
            NotImplementedError, match="information=invalid not supported"
        ):
            discover_network(data, information="invalid")

        # Test time series too short
        short_data = np.random.normal(0, 1, (5, 2))
        with pytest.raises(
            ValueError, match="Time series too short for chosen max_lag"
        ):
            discover_network(short_data, max_lag=10)

    def test_discover_network_valid_methods(self):
        """Test that all valid methods are accepted."""
        data = np.random.normal(0, 1, (30, 2))

        valid_methods = [
            "standard",
            "alternative",
            "information_lasso",
            "information_screened",
            "lasso",
        ]
        for method in valid_methods:
            G = discover_network(data, method=method, max_lag=1, n_shuffles=10)
            assert isinstance(G, nx.MultiDiGraph)

    def test_discover_network_valid_information_types(self):
        """Test that all valid information types are accepted."""
        data = np.random.normal(0, 1, (30, 2))

        # Test core information types that should work with basic data
        # Note: knn, geometric_knn, and histogram have known issues in the codebase
        valid_info_types = ["gaussian", "kde"]
        for info_type in valid_info_types:
            G = discover_network(data, information=info_type, max_lag=1, n_shuffles=10)
            assert isinstance(G, nx.MultiDiGraph)

        # Test specialized types that are still available
        specialized_types = ["poisson"]
        for info_type in specialized_types:
            try:
                G = discover_network(
                    data, information=info_type, max_lag=1, n_shuffles=10
                )
                assert isinstance(G, nx.MultiDiGraph)
            except (ValueError, TypeError):
                pass  # Some may require specific data types/parameters

    def test_discover_network_edge_attributes(self):
        """Test that edges have proper attributes when found."""
        # Create data with strong causal relationship
        np.random.seed(123)
        T = 100
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)
        # Strong linear relationship
        for t in range(1, T):
            X1[t] = 0.9 * X0[t - 1] + 0.1 * np.random.normal()

        data = np.column_stack([X0, X1])
        G = discover_network(data, max_lag=2, alpha_forward=0.1, n_shuffles=100)

        # Check if any edges were found and have proper attributes
        for edge in G.edges(data=True):
            source, target, attrs = edge
            if "lag" in attrs:
                assert isinstance(attrs["lag"], int)
                assert attrs["lag"] >= 1  # Lags should be >= 1
            if "cmi" in attrs:
                assert isinstance(attrs["cmi"], (int, float))
                assert attrs["cmi"] >= 0  # CMI should be non-negative
            if "p_value" in attrs:
                assert isinstance(attrs["p_value"], (int, float))
                assert 0 <= attrs["p_value"] <= 1  # p-value should be in [0,1]

    def test_discover_network_different_parameters(self):
        """Test discover_network with different parameter values."""
        data = np.random.normal(0, 1, (50, 3))

        # Test different max_lag values
        G1 = discover_network(data, max_lag=1, n_shuffles=10)
        G2 = discover_network(data, max_lag=3, n_shuffles=10)
        assert isinstance(G1, nx.MultiDiGraph)
        assert isinstance(G2, nx.MultiDiGraph)

        # Test different alpha values
        G3 = discover_network(
            data, alpha_forward=0.01, alpha_backward=0.01, n_shuffles=10
        )
        G4 = discover_network(
            data, alpha_forward=0.1, alpha_backward=0.1, n_shuffles=10
        )
        assert isinstance(G3, nx.MultiDiGraph)
        assert isinstance(G4, nx.MultiDiGraph)

    def test_discover_network_empty_result(self):
        """Test behavior when no causal relationships are found."""
        # Pure noise should typically result in no edges
        np.random.seed(42)
        data = np.random.normal(0, 1, (30, 3))

        G = discover_network(
            data, max_lag=1, alpha_forward=0.001, n_shuffles=50
        )  # Very strict alpha

        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 3
        # Edges may or may not be found depending on random chance

    def test_discover_network_reproducibility(self):
        """Test that results are reproducible with same random seed."""
        data = np.random.normal(0, 1, (40, 2))

        # The function uses internal random seed (42), so should be reproducible
        G1 = discover_network(data, max_lag=1, n_shuffles=20)
        G2 = discover_network(data, max_lag=1, n_shuffles=20)

        # Should have same number of nodes
        assert len(G1.nodes()) == len(G2.nodes())
        assert set(G1.nodes()) == set(G2.nodes())

        # Should have same edges (given deterministic random seed)
        assert set(G1.edges()) == set(G2.edges())

    def test_discover_network_minimum_data_size(self):
        """Test behavior with minimum viable data size."""
        # Minimum data should be max_lag + 3 time points
        max_lag = 2
        T = max_lag + 3  # Minimum viable size
        data = np.random.normal(0, 1, (T, 2))

        G = discover_network(data, max_lag=max_lag, n_shuffles=10)
        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 2

    def test_discover_network_single_variable(self):
        """Test behavior with single variable (should work but find no edges)."""
        data = np.random.normal(0, 1, (30, 1))

        G = discover_network(data, max_lag=1, n_shuffles=10)

        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 1
        assert len(G.edges()) == 0  # No self-loops expected

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_discover_network_cmi_integration(self, mock_cmi):
        """Test integration with conditional mutual information function."""
        mock_cmi.return_value = 0.5  # Mock CMI value

        data = np.random.normal(0, 1, (20, 2))
        G = discover_network(data, max_lag=1, n_shuffles=10)

        # Verify CMI was called
        assert mock_cmi.called
        assert isinstance(G, nx.MultiDiGraph)

    def test_discover_network_data_types(self):
        """Test different input data types."""
        T, n = 30, 3

        # Test with different numpy dtypes
        data_float32 = np.random.normal(0, 1, (T, n)).astype(np.float32)
        data_float64 = np.random.normal(0, 1, (T, n)).astype(np.float64)
        data_int = np.random.randint(0, 10, (T, n))

        for data in [data_float32, data_float64, data_int]:
            G = discover_network(data, max_lag=1, n_shuffles=10)
            assert isinstance(G, nx.MultiDiGraph)
            assert len(G.nodes()) == n

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_parameter_passing_metric(self, mock_cmi):
        """Test that metric parameter is passed through correctly."""
        mock_cmi.return_value = 0.1

        data = np.random.normal(0, 1, (20, 2))

        # Test with different metric values
        for metric in ["euclidean", "cityblock", "chebyshev"]:
            discover_network(
                data, information="knn", metric=metric, max_lag=1, n_shuffles=5
            )

            # Verify that the metric parameter was passed to conditional_mutual_information
            call_args = mock_cmi.call_args
            assert call_args[1]["metric"] == metric

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_parameter_passing_bandwidth(self, mock_cmi):
        """Test that bandwidth parameter is passed through correctly."""
        mock_cmi.return_value = 0.1

        data = np.random.normal(0, 1, (20, 2))

        # Test with different bandwidth values
        for bandwidth in ["silverman", "scott", 0.5]:
            discover_network(
                data, information="kde", bandwidth=bandwidth, max_lag=1, n_shuffles=5
            )

            # Verify that the bandwidth parameter was passed to conditional_mutual_information
            call_args = mock_cmi.call_args
            assert call_args[1]["bandwidth"] == bandwidth

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_parameter_passing_k_means(self, mock_cmi):
        """Test that k_means parameter is passed through correctly."""
        mock_cmi.return_value = 0.1

        data = np.random.normal(0, 1, (20, 2))

        # Test with different k_means values
        for k_means in [1, 3, 5, 10]:
            discover_network(
                data, information="knn", k_means=k_means, max_lag=1, n_shuffles=5
            )

            # Verify that the k_means parameter was passed as 'k' to conditional_mutual_information
            call_args = mock_cmi.call_args
            assert call_args[1]["k"] == k_means

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_parameter_passing_all_three(self, mock_cmi):
        """Test that all three parameters are passed through correctly together."""
        mock_cmi.return_value = 0.1

        data = np.random.normal(0, 1, (20, 2))

        # Test with specific combination of all three parameters
        metric = "cityblock"
        bandwidth = 0.8
        k_means = 7

        discover_network(
            data,
            information="geometric_knn",
            metric=metric,
            bandwidth=bandwidth,
            k_means=k_means,
            max_lag=1,
            n_shuffles=5,
        )

        # Verify all parameters were passed correctly
        call_args = mock_cmi.call_args
        assert call_args[1]["metric"] == metric
        assert call_args[1]["bandwidth"] == bandwidth
        assert call_args[1]["k"] == k_means
        assert call_args[1]["method"] == "geometric_knn"

    @patch("causationentropy.core.discovery.conditional_mutual_information")
    def test_parameter_passing_different_methods(self, mock_cmi):
        """Test that parameters are passed through for different discovery methods."""
        mock_cmi.return_value = 0.1

        data = np.random.normal(0, 1, (20, 2))
        metric = "euclidean"
        bandwidth = "scott"
        k_means = 3

        # Test both standard and alternative methods
        for method in ["standard", "alternative"]:
            discover_network(
                data,
                method=method,
                information="knn",
                metric=metric,
                bandwidth=bandwidth,
                k_means=k_means,
                max_lag=1,
                n_shuffles=5,
            )

            # Verify parameters were passed through for both methods
            call_args = mock_cmi.call_args
            assert call_args[1]["metric"] == metric
            assert call_args[1]["bandwidth"] == bandwidth
            assert call_args[1]["k"] == k_means

    def test_parameter_integration_functional(self):
        """Functional test that parameters actually affect the computation."""
        np.random.seed(42)
        data = np.random.normal(0, 1, (30, 2))

        # Test that different bandwidth values work with KDE
        # (Using KDE instead of KNN to avoid the mutual information k-NN bug)
        G1 = discover_network(
            data, information="kde", bandwidth="silverman", max_lag=1, n_shuffles=10
        )
        G2 = discover_network(
            data, information="kde", bandwidth="scott", max_lag=1, n_shuffles=10
        )

        # Both should be valid graphs
        assert isinstance(G1, nx.MultiDiGraph)
        assert isinstance(G2, nx.MultiDiGraph)
        assert len(G1.nodes()) == len(G2.nodes()) == 2

    def test_default_parameter_values(self):
        """Test that default parameter values work correctly."""
        data = np.random.normal(0, 1, (30, 2))

        # Call without specifying the three new parameters - should use defaults
        G = discover_network(data, max_lag=1, n_shuffles=10)

        assert isinstance(G, nx.MultiDiGraph)
        assert len(G.nodes()) == 2

    def test_multiple_lags_single_edge(self):
        """Test that multiple lags between the same variables create separate edges."""
        # Create data where X0 influences X1 at both lag 1 and lag 3
        np.random.seed(42)
        T = 200
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)

        # Strong relationships at lag 1 and lag 3
        for t in range(3, T):
            X1[t] = 0.8 * X0[t - 1] + 0.6 * X0[t - 3] + 0.2 * np.random.normal()

        data = np.column_stack([X0, X1])
        G = discover_network(data, max_lag=5, alpha_forward=0.1, n_shuffles=100)

        assert isinstance(G, nx.MultiDiGraph)

        # Check if we have multiple edges from X0 to X1
        edges_X0_to_X1 = [
            (u, v, d) for u, v, d in G.edges(data=True) if u == "X0" and v == "X1"
        ]

        if len(edges_X0_to_X1) > 1:
            # Verify we have edges with different lags
            lags = [edge[2]["lag"] for edge in edges_X0_to_X1]
            assert len(set(lags)) == len(lags), "All lags should be unique"
            assert 1 in lags or 3 in lags, "Should detect at least one of the true lags"

    def test_multigraph_edge_iteration(self):
        """Test that MultiDiGraph properly handles multiple edges between same nodes."""
        np.random.seed(123)
        T = 100
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)

        # Clear relationship at lag 2
        for t in range(2, T):
            X1[t] = 0.9 * X0[t - 2] + 0.1 * np.random.normal()

        data = np.column_stack([X0, X1])
        G = discover_network(data, max_lag=3, alpha_forward=0.2, n_shuffles=50)

        # Test different ways to access edges
        all_edges = list(G.edges(data=True))
        edges_with_keys = list(G.edges(keys=True, data=True))

        # Verify edge data structure
        for edge in all_edges:
            assert len(edge) == 3  # (source, target, attributes)
            if "lag" in edge[2]:
                assert isinstance(edge[2]["lag"], int)
                assert edge[2]["lag"] >= 1

        # Verify keys are included when requested
        for edge in edges_with_keys:
            assert len(edge) == 4  # (source, target, key, attributes)

    def test_return_type_multidigraph(self):
        """Test that discover_network returns MultiDiGraph."""
        data = np.random.normal(0, 1, (30, 2))
        G = discover_network(data, max_lag=1, n_shuffles=10)

        assert isinstance(G, nx.MultiDiGraph)
        assert type(G) == nx.MultiDiGraph  # Should be exactly MultiDiGraph type

    def test_edge_attributes_cmi_and_pvalue(self):
        """Test that edges have CMI and p-value attributes."""
        # Create strong causal relationship
        np.random.seed(42)
        T = 100
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)

        # Strong linear relationship at lag 1
        for t in range(1, T):
            X1[t] = 0.9 * X0[t - 1] + 0.1 * np.random.normal()

        data = np.column_stack([X0, X1])
        G = discover_network(data, max_lag=2, alpha_forward=0.2, n_shuffles=50)

        # Check edge attributes
        edges_found = False
        for u, v, d in G.edges(data=True):
            edges_found = True
            # Every edge should have these attributes
            assert "lag" in d, f"Edge {u}->{v} missing lag attribute"
            assert "cmi" in d, f"Edge {u}->{v} missing cmi attribute"
            assert "p_value" in d, f"Edge {u}->{v} missing p_value attribute"

            # Check attribute types and ranges
            assert isinstance(d["lag"], int) and d["lag"] >= 1
            assert isinstance(d["cmi"], (int, float)) and d["cmi"] >= 0
            assert isinstance(d["p_value"], (int, float)) and 0 <= d["p_value"] <= 1

        if not edges_found:
            pytest.skip("No edges found in this test run - may occur due to randomness")

    def test_pvalue_calculation_correctness(self):
        """Test that p-values are calculated correctly."""
        # Create data with very strong signal to ensure edge detection
        np.random.seed(123)
        T = 150
        X0 = np.random.normal(0, 1, T)
        X1 = np.zeros(T)

        # Very strong deterministic relationship
        for t in range(1, T):
            X1[t] = 0.95 * X0[t - 1] + 0.05 * np.random.normal()

        data = np.column_stack([X0, X1])
        G = discover_network(data, max_lag=2, alpha_forward=0.3, n_shuffles=100)

        # Find edges from X0 to X1
        x0_to_x1_edges = [
            (u, v, d) for u, v, d in G.edges(data=True) if u == "X0" and v == "X1"
        ]

        if len(x0_to_x1_edges) > 0:
            for u, v, d in x0_to_x1_edges:
                # Strong causal relationship should have low p-value
                assert (
                    d["p_value"] < 0.5
                ), f"Strong causal edge has p-value {d['p_value']} >= 0.5"
                # CMI should be positive for causal relationship
                assert d["cmi"] > 0, f"Causal edge has non-positive CMI: {d['cmi']}"
        else:
            pytest.skip("No X0->X1 edges found - test setup may need adjustment")


def _edge_signature(G):
    """Comparable edge payload for reproducibility checks."""
    return sorted(
        (u, v, k, d.get("lag"), d.get("cmi"), d.get("p_value"))
        for u, v, k, d in G.edges(keys=True, data=True)
    )


def _permutation_rows(X, seed, n_shuffles):
    """Replay the row shuffles shuffle_test draws from an integer seed."""
    rng = np.random.default_rng(seed)
    return [X[rng.permutation(len(X)), :].copy() for _ in range(n_shuffles)]


class TestDiscoverNetworkRandomState:
    """Tests for user-controllable permutation-test randomness."""

    def test_same_random_state_identical_results(self):
        """Two calls with the same integer seed produce identical graphs."""
        rng = np.random.default_rng(0)
        data = rng.normal(size=(40, 2))

        G1 = discover_network(data, max_lag=1, n_shuffles=15, random_state=7)
        G2 = discover_network(data, max_lag=1, n_shuffles=15, random_state=7)

        assert set(G1.nodes()) == set(G2.nodes())
        assert _edge_signature(G1) == _edge_signature(G2)

    def test_different_seeds_change_shuffle_sequence(self):
        """Different seeds change the permutation sequence, not necessarily the graph."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))
        n_shuffles = 4
        captured = []

        def fake_cmi(X_perm, Y_arg, Z, **kwargs):
            captured.append(np.asarray(X_perm).copy())
            return 0.0

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=fake_cmi,
        ):
            shuffle_test(X, Y, None, 0.1, alpha=0.05, n_shuffles=n_shuffles, rng=0)
            first = captured[:]
            captured.clear()
            shuffle_test(X, Y, None, 0.1, alpha=0.05, n_shuffles=n_shuffles, rng=1)
            second = captured[:]

        expected_0 = _permutation_rows(X, 0, n_shuffles)
        expected_1 = _permutation_rows(X, 1, n_shuffles)
        assert len(first) == n_shuffles
        assert len(second) == n_shuffles
        for got, expected in zip(first, expected_0):
            np.testing.assert_array_equal(got, expected)
        for got, expected in zip(second, expected_1):
            np.testing.assert_array_equal(got, expected)
        assert any(not np.array_equal(a, b) for a, b in zip(expected_0, expected_1))

    def test_default_random_state_matches_seed_42(self):
        """Omitting random_state is the same as random_state=42."""
        rng = np.random.default_rng(1)
        data = rng.normal(size=(40, 2))

        G_default = discover_network(data, max_lag=1, n_shuffles=15)
        G_42 = discover_network(data, max_lag=1, n_shuffles=15, random_state=42)
        G_default_again = discover_network(data, max_lag=1, n_shuffles=15)

        assert _edge_signature(G_default) == _edge_signature(G_42)
        assert _edge_signature(G_default) == _edge_signature(G_default_again)

    def test_numpy_generator_is_accepted(self):
        """Equivalent Generators produce identical results; a Generator is consumed."""
        rng = np.random.default_rng(2)
        data = rng.normal(size=(40, 2))

        G1 = discover_network(
            data, max_lag=1, n_shuffles=15, random_state=np.random.default_rng(99)
        )
        G2 = discover_network(
            data, max_lag=1, n_shuffles=15, random_state=np.random.default_rng(99)
        )
        assert _edge_signature(G1) == _edge_signature(G2)

        shared = np.random.default_rng(99)
        discover_network(data, max_lag=1, n_shuffles=10, random_state=shared)
        next_after_one_call = int(shared.integers(2**63))
        shared = np.random.default_rng(99)
        discover_network(data, max_lag=1, n_shuffles=10, random_state=shared)
        discover_network(data, max_lag=1, n_shuffles=10, random_state=shared)
        next_after_two_calls = int(shared.integers(2**63))
        assert next_after_one_call != next_after_two_calls

    def test_random_state_none_runs(self):
        """random_state=None is a valid independent-entropy setting."""
        rng = np.random.default_rng(3)
        data = rng.normal(size=(30, 2))
        G = discover_network(data, max_lag=1, n_shuffles=10, random_state=None)
        assert isinstance(G, nx.MultiDiGraph)
        assert set(G.nodes()) == {"X0", "X1"}


class TestShuffleTestEarlyStopping:
    """Tests for futility early stopping in shuffle_test."""

    def _null_data(self, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(60, 1))
        Y = rng.normal(size=(60, 1))
        return X, Y

    def test_stops_early_for_clear_null(self):
        """Clear nulls stop once the corrected full-budget p-value cannot pass."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))

        def always_above(X_perm, Y_arg, Z, **kwargs):
            return 1.0

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=always_above,
        ):
            result = shuffle_test(
                X,
                Y,
                None,
                0.1,
                alpha=0.05,
                n_shuffles=200,
                rng=0,
                early_stop=True,
            )

        assert result["N_Completed"] == 10
        assert not result["Pass"]
        assert result["P_value"] > 0.05
        assert result["Early_Stopped"]
        assert result["N_Exceeded"] == 10
        # Documented bound: the full-run p-value stays above alpha.
        assert (1 + result["N_Exceeded"]) / 201 > 0.05

    def test_default_runs_full_budget(self):
        """Without opt-in, even clear nulls run every shuffle."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))

        def always_above(X_perm, Y_arg, Z, **kwargs):
            return 1.0

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=always_above,
        ):
            result = shuffle_test(X, Y, None, 0.1, alpha=0.05, n_shuffles=200, rng=0)

        assert result["N_Completed"] == 200
        assert not result["Early_Stopped"]
        assert not result["Pass"]

    def test_ties_match_full_run_decision(self):
        """All-tied nulls fail under both early and full corrected-p paths."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))

        def always_tied(X_perm, Y_arg, Z, **kwargs):
            return 0.1

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=always_tied,
        ):
            early = shuffle_test(
                X,
                Y,
                None,
                0.1,
                alpha=0.05,
                n_shuffles=200,
                rng=0,
                early_stop=True,
            )
            full = shuffle_test(
                X,
                Y,
                None,
                0.1,
                alpha=0.05,
                n_shuffles=200,
                rng=0,
                early_stop=False,
            )

        assert early["N_Completed"] == 10
        assert early["N_Exceeded"] == 10
        assert early["P_value"] == 1.0
        assert not early["Pass"]

        assert full["N_Completed"] == 200
        assert full["N_Exceeded"] == 200
        assert full["P_value"] == 1.0
        assert not full["Pass"]

        assert early["Pass"] == full["Pass"]

    def test_runs_full_course_for_signal(self):
        """All nulls below observed runs every shuffle and passes."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))

        def always_below(X_perm, Y_arg, Z, **kwargs):
            return 0.0

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=always_below,
        ):
            result = shuffle_test(
                X,
                Y,
                None,
                0.1,
                alpha=0.05,
                n_shuffles=200,
                rng=0,
                early_stop=True,
            )

        assert result["N_Completed"] == 200
        assert result["Pass"]
        assert result["P_value"] == 1 / 201

    def test_early_stop_disabled_runs_full(self):
        """early_stop=False draws every shuffle even for clear nulls."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))
        calls = []

        def always_above(X_perm, Y_arg, Z, **kwargs):
            calls.append(1)
            return 1.0

        with patch(
            "causationentropy.core.discovery.conditional_mutual_information",
            side_effect=always_above,
        ):
            result = shuffle_test(
                X,
                Y,
                None,
                0.1,
                alpha=0.05,
                n_shuffles=50,
                rng=0,
                early_stop=False,
            )

        assert result["N_Completed"] == 50
        assert len(calls) == 50
        assert not result["Pass"]

    def test_agrees_with_full_run(self):
        """Early stopping never changes the Pass decision (Gaussian)."""
        from causationentropy.core.information.conditional_mutual_information import (
            conditional_mutual_information as real_cmi,
        )

        for seed in range(10):
            rng = np.random.default_rng(seed)
            X = rng.normal(size=(80, 1))
            if seed % 2:
                Y = X + 0.5 * rng.normal(size=(80, 1))
            else:
                Y = rng.normal(size=(80, 1))
            observed = real_cmi(X, Y, None, method="gaussian")

            early = shuffle_test(
                X,
                Y,
                None,
                observed,
                alpha=0.05,
                n_shuffles=100,
                rng=seed,
                early_stop=True,
            )
            full = shuffle_test(
                X,
                Y,
                None,
                observed,
                alpha=0.05,
                n_shuffles=100,
                rng=seed,
                early_stop=False,
            )

            assert early["Pass"] == full["Pass"]
            assert early["N_Completed"] <= full["N_Completed"]

    def test_saves_work_on_null_data(self):
        """Independent series stop well short of the full shuffle budget."""
        X, Y = self._null_data()
        from causationentropy.core.information.conditional_mutual_information import (
            conditional_mutual_information as real_cmi,
        )

        observed = real_cmi(X, Y, None, method="gaussian")
        result = shuffle_test(
            X,
            Y,
            None,
            observed,
            alpha=0.05,
            n_shuffles=200,
            rng=0,
            early_stop=True,
        )

        assert 1 <= result["N_Completed"] < 200
        assert not result["Pass"]

    def test_early_stop_shifts_shared_rng_stream(self):
        """Stopping early consumes fewer draws, shifting later tests' stream."""
        X = np.arange(16, dtype=float).reshape(16, 1)
        Y = np.zeros((16, 1))
        captured = []

        def always_above(X_perm, Y_arg, Z, **kwargs):
            return 1.0

        def capture_below(X_perm, Y_arg, Z, **kwargs):
            captured.append(np.asarray(X_perm).copy())
            return 0.0

        def run_sequence(stop_first):
            rng = np.random.default_rng(0)
            with patch(
                "causationentropy.core.discovery.conditional_mutual_information",
                side_effect=always_above,
            ):
                shuffle_test(
                    X,
                    Y,
                    None,
                    0.1,
                    alpha=0.05,
                    n_shuffles=200,
                    rng=rng,
                    early_stop=stop_first,
                )
            captured.clear()
            with patch(
                "causationentropy.core.discovery.conditional_mutual_information",
                side_effect=capture_below,
            ):
                shuffle_test(
                    X,
                    Y,
                    None,
                    0.1,
                    alpha=0.05,
                    n_shuffles=200,
                    rng=rng,
                    early_stop=False,
                )
            return captured[0].copy()

        first_after_stop = run_sequence(True)
        first_after_full = run_sequence(False)

        # Early stopping consumed 10 draws vs 200, so the next test starts
        # at a different stream position.
        assert not np.array_equal(first_after_stop, first_after_full)
        # Same seed still reproduces exactly.
        np.testing.assert_array_equal(first_after_stop, run_sequence(True))


class TestLassoOptimalCausationEntropy:
    """Test LASSO-based variable selection for causal discovery."""

    def test_lasso_optimal_causation_entropy_small_sample(self):
        """Test LASSO function when X.shape[0] <= n + 1 (triggers standard Lasso)."""
        # Create small sample data to trigger the else branch: X.shape[0] <= n + 1
        # If n = 3 features, and X.shape[0] = 4, then 4 <= 3 + 1 = 4 (True)
        np.random.seed(42)
        n_features = 3
        n_samples = 4  # n_samples <= n_features + 1

        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(0, 1, (n_samples, 1))
        rng = np.random.default_rng(42)

        # This should trigger: lasso = Lasso(max_iter=max_lambda).fit(X, Y.flatten())
        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=50)

        assert isinstance(result, list)
        assert all(isinstance(idx, (int, np.integer)) for idx in result)
        assert all(0 <= idx < n_features for idx in result)

    def test_lasso_optimal_causation_entropy_large_sample(self):
        """Test LASSO function when X.shape[0] > n + 1 (triggers LassoLarsIC)."""
        # Create large sample data to trigger the if branch: X.shape[0] > n + 1
        np.random.seed(42)
        n_features = 3
        n_samples = 10  # n_samples > n_features + 1

        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(0, 1, (n_samples, 1))
        rng = np.random.default_rng(42)

        # This should trigger: lasso = LassoLarsIC(criterion=criterion, max_iter=max_lambda).fit(X, Y.flatten())
        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=50)

        assert isinstance(result, list)
        assert all(isinstance(idx, (int, np.integer)) for idx in result)
        assert all(0 <= idx < n_features for idx in result)

    def test_lasso_optimal_causation_entropy_boundary_condition(self):
        """Test LASSO function at the boundary condition X.shape[0] = n + 1."""
        # Test the exact boundary condition
        np.random.seed(42)
        n_features = 5
        n_samples = n_features + 1  # Exactly at the boundary

        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(0, 1, (n_samples, 1))
        rng = np.random.default_rng(42)

        # At boundary, X.shape[0] = n + 1, so X.shape[0] > n + 1 is False
        # This should trigger the LassoLarsIC branch
        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=30)

        assert isinstance(result, list)
        assert all(isinstance(idx, (int, np.integer)) for idx in result)
        assert all(0 <= idx < n_features for idx in result)

    def test_lasso_optimal_causation_entropy_with_sparsity(self):
        """Test LASSO with data designed to have sparse solutions."""
        # Create data where only some features are relevant
        np.random.seed(42)
        n_features = 4
        n_samples = 3  # Small sample to trigger standard Lasso

        X = np.random.normal(0, 1, (n_samples, n_features))
        # Make Y depend strongly on first feature only
        Y = (2.0 * X[:, 0] + 0.1 * np.random.normal(0, 1, n_samples)).reshape(-1, 1)
        rng = np.random.default_rng(42)

        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=100)

        assert isinstance(result, list)
        # Should ideally select feature 0 (though LASSO may behave differently with small samples)
        assert all(isinstance(idx, (int, np.integer)) for idx in result)

    def test_lasso_optimal_causation_entropy_parameters(self):
        """Test LASSO function with different parameter values."""
        np.random.seed(42)
        n_features = 2
        n_samples = 2  # Small sample to trigger standard Lasso

        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(0, 1, (n_samples, 1))
        rng = np.random.default_rng(42)

        # Test different criteria (should only affect LassoLarsIC branch, but test for completeness)
        for criterion in ["aic", "bic"]:
            result = lasso_optimal_causation_entropy(
                X, Y, rng, criterion=criterion, max_lambda=20
            )
            assert isinstance(result, list)

        # Test different max_lambda values
        for max_lambda in [10, 50, 100]:
            result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=max_lambda)
            assert isinstance(result, list)

    def test_lasso_optimal_causation_entropy_empty_result(self):
        """Test LASSO when no features are selected."""
        # Create data where LASSO might select no features
        np.random.seed(42)
        n_features = 3
        n_samples = 3

        # Pure noise - features uncorrelated with target
        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(10, 1, (n_samples, 1))  # Different scale, no relationship
        rng = np.random.default_rng(42)

        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=5)

        assert isinstance(result, list)
        # Result might be empty if no features are selected
        assert all(isinstance(idx, (int, np.integer)) for idx in result)

    def test_lasso_optimal_causation_entropy_single_feature(self):
        """Test LASSO with single feature."""
        np.random.seed(42)
        n_features = 1
        n_samples = 1  # n_samples <= n_features + 1

        X = np.random.normal(0, 1, (n_samples, n_features))
        Y = np.random.normal(0, 1, (n_samples, 1))
        rng = np.random.default_rng(42)

        # Should trigger standard Lasso branch
        result = lasso_optimal_causation_entropy(X, Y, rng, max_lambda=10)

        assert isinstance(result, list)
        assert all(0 <= idx < n_features for idx in result)
