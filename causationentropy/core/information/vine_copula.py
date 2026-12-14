"""Nonparametric penalized B-spline vine copula CMI estimator and permutation test.

Implements a 2D monotone penalized B-spline copula estimator combined with
D-vine Rosenblatt transforms (h-functions) for high-dimensional conditional
mutual information estimation, along with:

- Closed-form Cholesky fast-path for the strictly convex B-spline QP (exact
  global optimum whenever the unconstrained ridge solution is feasible; falls
  back to warm-started SLSQP otherwise).
- Precomputed B-spline derivative operators.
- ``VineConditioningCache`` to fit the conditioning sub-vine once and evaluate
  multiple candidate variables in O(m) instead of O(m^2) bivariate fits.
- Circular-shift partial-copula permutation test (``vine_copula_shuffle_test``)
  with precomputed derivative basis matrices and optional futility early
  stopping.
"""

import warnings

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import kendalltau, rankdata


def to_pseudo_observations(x):
    """Convert a 1D or 2D array to tie-safe uniform pseudo-observations in (0, 1)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        n = arr.shape[0]
        if n == 0:
            return arr.copy()
        return rankdata(arr, method="average") / (n + 1.0)
    if arr.ndim == 2:
        n = arr.shape[0]
        if n == 0:
            return arr.copy()
        return np.column_stack(
            [
                rankdata(arr[:, j], method="average") / (n + 1.0)
                for j in range(arr.shape[1])
            ]
        )
    raise ValueError("Input must be 1D or 2D.")


class BivariateBSplineCopula:
    """Monotone penalized tensor-product B-spline bivariate copula estimator."""

    def __init__(self, n_internal=5, deg=3, lam=1.5e-2, grid_size=25):
        if n_internal < 1:
            raise ValueError("n_internal must be at least 1.")
        if deg < 1:
            raise ValueError("deg must be at least 1.")
        if lam < 0:
            raise ValueError("lam must be non-negative.")
        if grid_size < 5:
            raise ValueError("grid_size must be at least 5.")

        self.n_internal = int(n_internal)
        self.deg = int(deg)
        self.lam = float(lam)
        self.grid_size = int(grid_size)

        internal_knots = np.linspace(0.0, 1.0, self.n_internal + 2)[1:-1]
        self.knots = np.concatenate(
            (np.zeros(self.deg + 1), internal_knots, np.ones(self.deg + 1))
        )
        self.k = len(self.knots) - self.deg - 1
        self.m_in = self.k - 2  # interior control points per axis

        self.grid = np.linspace(0.0, 1.0, self.grid_size)
        self.Bg = BSpline.design_matrix(self.grid, self.knots, self.deg).toarray()
        self.BtB = self.Bg.T @ self.Bg

        D2 = np.diff(np.eye(self.k), n=2, axis=0)
        self.P = self.lam * (D2.T @ D2)

        self.greville = np.array(
            [np.mean(self.knots[i + 1 : i + self.deg + 1]) for i in range(self.k)]
        )
        self.Theta_base = np.zeros((self.k, self.k))
        self.Theta_base[-1, :] = self.greville
        self.Theta_base[:, -1] = self.greville
        self.theta0 = np.outer(self.greville, self.greville)[1:-1, 1:-1].ravel()

        # Precompute derivative B-spline basis functions once
        eye = np.eye(self.k)
        self._deriv_splines = [
            BSpline(self.knots, eye[i], self.deg).derivative(1) for i in range(self.k)
        ]

        # Precompute linear 2-increasing inequality constraints A @ x + b >= 0
        self._build_constraints()

        # Precompute exact interior Hessian H and boundary linear offset L0
        # for the strictly convex quadratic objective.
        G_in = self.BtB[1:-1, 1:-1]
        P_in = self.P[1:-1, 1:-1]
        I_m = np.eye(self.m_in)
        H = 2.0 * (np.kron(G_in, G_in) + np.kron(P_in, I_m) + np.kron(I_m, P_in))
        # Ensure strict symmetry and numerical positive definiteness
        H = 0.5 * (H + H.T)
        try:
            self._H_cho = cho_factor(H)
            self._K = cho_solve(self._H_cho, self._A.T)
            M = self._A @ self._K
            self._M = 0.5 * (M + M.T) + 1e-12 * np.eye(M.shape[0])
        except np.linalg.LinAlgError:
            self._H_cho = None
            self._K = None
            self._M = None

        L0_full = (
            self.BtB @ self.Theta_base @ self.BtB
            + self.P @ self.Theta_base
            + self.Theta_base @ self.P
        )
        self._L0_in = L0_full[1:-1, 1:-1]

        self.Theta_opt = None

    def _build_constraints(self):
        k, m = self.k, self.m_in
        n_con = (k - 1) ** 2
        A = np.zeros((n_con, m * m))
        b = np.zeros(n_con)

        row = 0
        for i in range(k - 1):
            for j in range(k - 1):
                corners = [
                    (i + 1, j + 1, 1.0),
                    (i + 1, j, -1.0),
                    (i, j + 1, -1.0),
                    (i, j, 1.0),
                ]
                const_val = 0.0
                for r_idx, c_idx, sign in corners:
                    if 1 <= r_idx <= m and 1 <= c_idx <= m:
                        col = (r_idx - 1) * m + (c_idx - 1)
                        A[row, col] = sign
                    else:
                        const_val += sign * self.Theta_base[r_idx, c_idx]
                b[row] = const_val - 1e-5
                row += 1

        self._A = A
        self._b = b
        self.slsqp_con = {
            "type": "ineq",
            "fun": lambda x: A @ x + b,
            "jac": lambda x: A,
        }

    def _fast_ecdf_grid(self, u, v):
        """O(T) empirical copula evaluation on self.grid via 2D histogram cumsum."""
        G = self.grid_size
        idx_u = np.clip(np.searchsorted(self.grid, u, side="left"), 0, G - 1)
        idx_v = np.clip(np.searchsorted(self.grid, v, side="left"), 0, G - 1)
        counts = np.zeros((G, G), dtype=np.float64)
        np.add.at(counts, (idx_u, idx_v), 1.0)
        return np.cumsum(np.cumsum(counts, axis=0), axis=1) / len(u)

    def fit(self, u, v):
        """Fit the monotone penalized B-spline copula to pseudo-observations (u, v)."""
        C_emp = self._fast_ecdf_grid(u, v)
        Bt_C_B = self.Bg.T @ C_emp @ self.Bg
        m = self.m_in

        # Fast-path: exact Primal-Dual Active Set (PDAS) QP solver using the
        # pre-factored constant Hessian H and dual Gram matrix M = A H^{-1} A^T.
        # Falls back to warm-started SLSQP if degeneracy occurs.
        x_init = self.theta0
        if self._H_cho is not None:
            rhs = 2.0 * (Bt_C_B[1:-1, 1:-1] - self._L0_in).ravel()
            x_unc = cho_solve(self._H_cho, rhs)
            d = self._A @ x_unc + self._b
            if np.all(d >= 0.0) and np.all((x_unc >= 0.0) & (x_unc <= 1.0)):
                T_opt = self.Theta_base.copy()
                T_opt[1:-1, 1:-1] = x_unc.reshape(m, m)
                self.Theta_opt = T_opt
                return self

            active = d < 0.0
            mu = np.zeros_like(d)
            for _ in range(25):
                idx = np.flatnonzero(active)
                mu.fill(0.0)
                if idx.size > 0:
                    try:
                        mu[idx] = np.linalg.solve(self._M[np.ix_(idx, idx)], -d[idx])
                    except np.linalg.LinAlgError:
                        break
                r = self._M @ mu + d
                new_active = (mu - r) > 0.0
                if np.array_equal(new_active, active):
                    if np.all(mu >= -1e-10) and np.all(r >= -1e-7):
                        x_opt = x_unc + self._K @ np.maximum(mu, 0.0)
                        if np.all((x_opt >= -1e-7) & (x_opt <= 1.0 + 1e-7)):
                            x_opt = np.clip(x_opt, 0.0, 1.0)
                            T_opt = self.Theta_base.copy()
                            T_opt[1:-1, 1:-1] = x_opt.reshape(m, m)
                            self.Theta_opt = T_opt
                            return self
                    break
                active = new_active
            x_init = np.clip(x_unc, 0.0, 1.0)

        BtB, P = self.BtB, self.P
        T_buf = self.Theta_base.copy()

        def loss_and_grad(inner):
            T_buf[1:-1, 1:-1] = inner.reshape(m, m)
            BtB_T = BtB @ T_buf
            M = BtB_T @ BtB - Bt_C_B
            P_T = P @ T_buf
            T_P = T_buf @ P
            val = (
                np.sum(T_buf * (BtB_T @ BtB))
                - 2.0 * np.sum(T_buf * Bt_C_B)
                + np.sum(T_buf * (P_T + T_P))
            )
            grad_full = 2.0 * (M + P_T + T_P)
            return val, grad_full[1:-1, 1:-1].ravel()

        res = minimize(
            loss_and_grad,
            x_init,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * (m * m),
            constraints=self.slsqp_con,
            options={"ftol": 1e-8, "maxiter": 150},
        )
        T_opt = self.Theta_base.copy()
        T_opt[1:-1, 1:-1] = res.x.reshape(m, m)
        self.Theta_opt = T_opt
        return self

    def basis_and_deriv(self, pts):
        """Evaluate B-spline basis B(pts) and first derivative dB(pts)."""
        pts = np.clip(np.asarray(pts, dtype=float), 0.0, 1.0)
        B = BSpline.design_matrix(pts, self.knots, self.deg).toarray()
        dB = np.column_stack([sp(pts) for sp in self._deriv_splines])
        return B, dB

    def mutual_information_from_derivs(self, dBu, dBv):
        """Evaluate mean log copula density from precomputed derivative matrices."""
        c_vals = np.maximum(np.sum((dBu @ self.Theta_opt) * dBv, axis=1), 1e-12)
        return float(np.mean(np.log(c_vals)))

    def mutual_information(self, u, v):
        """Estimate mutual information I(U; V) from the fitted copula density."""
        _, dBu = self.basis_and_deriv(u)
        _, dBv = self.basis_and_deriv(v)
        return self.mutual_information_from_derivs(dBu, dBv)

    def h_functions(self, u, v):
        """Compute conditional CDFs (h-functions) F(u|v) and F(v|u)."""
        Bu, dBu = self.basis_and_deriv(u)
        Bv, dBv = self.basis_and_deriv(v)
        h_u_given_v = np.clip(
            np.sum((Bu @ self.Theta_opt) * dBv, axis=1), 1e-6, 1.0 - 1e-6
        )
        h_v_given_u = np.clip(
            np.sum((dBu @ self.Theta_opt) * Bv, axis=1), 1e-6, 1.0 - 1e-6
        )
        return h_u_given_v, h_v_given_u


class VineConditioningCache:
    """Cache the D-vine sub-structure of conditioning set Z = [Z_1, ..., Z_m].

    Fitting the internal Z sub-vine once reduces conditioning each new candidate
    variable X_c on Z from O(m^2) bivariate copula fits to O(m) fits, while
    producing the exact same conditional pseudo-observations F(X_c | Z_1..Z_m).
    """

    def __init__(self, U_cond_list, cop_template):
        self.m = len(U_cond_list)
        self.cop_template = cop_template
        self._right_boundary = []

        if self.m == 0:
            return

        # Rightmost boundary at level 0 is Z_m
        self._right_boundary.append(np.asarray(U_cond_list[-1], dtype=float))
        if self.m == 1:
            return

        v_left = [np.asarray(u, dtype=float) for u in U_cond_list[:-1]]
        v_right = [np.asarray(u, dtype=float) for u in U_cond_list[1:]]
        for _ in range(self.m - 1):
            n_pairs = len(v_left)
            h_l_r = [None] * n_pairs
            h_r_l = [None] * n_pairs
            for j in range(n_pairs):
                cop_template.fit(v_left[j], v_right[j])
                h_l_r[j], h_r_l[j] = cop_template.h_functions(v_left[j], v_right[j])
            # The next target pair uses the left endpoint of the rightmost
            # conditioning interval, conditional on the variables to its right.
            self._right_boundary.append(h_l_r[-1])
            if n_pairs == 1:
                break
            v_left = h_l_r[:-1]
            v_right = h_r_l[1:]

    def condition(self, u_target):
        """Return F(u_target | Z_1, ..., Z_m) using O(m) bivariate copula fits."""
        cur = np.asarray(u_target, dtype=float)
        for z_edge in self._right_boundary:
            self.cop_template.fit(z_edge, cur)
            _, cur = self.cop_template.h_functions(z_edge, cur)
        return cur


def _order_conditioning_by_tau(U_cond_list, u_ref):
    """Order conditioning variables by ascending |Kendall's tau| with u_ref.

    Placing the strongest conditioning variable rightmost (adjacent to target
    in Tree 1 of the D-vine) minimizes simplifying-assumption approximation
    error in higher trees.
    """
    if len(U_cond_list) <= 1:
        return list(U_cond_list)
    taus = []
    for idx, u_z in enumerate(U_cond_list):
        tau_val = kendalltau(u_z, u_ref).statistic
        score = abs(float(tau_val)) if np.isfinite(tau_val) else 0.0
        taus.append((score, idx))
    taus.sort(key=lambda item: (item[0], item[1]))
    return [U_cond_list[idx] for _, idx in taus]


def condition_on_vine(u_target, U_cond_list, cop_template):
    """Return F(target | Z_1, ..., Z_m) via D-vine Rosenblatt transforms."""
    if not U_cond_list:
        return np.asarray(u_target, dtype=float)
    cache = VineConditioningCache(U_cond_list, cop_template)
    return cache.condition(u_target)


def vine_copula_conditional_mutual_information(
    X,
    Y,
    Z=None,
    n_internal=5,
    deg=3,
    lam=1.5e-2,
    grid_size=25,
    order_by_tau=True,
    cop_template=None,
    z_cache=None,
):
    """Estimate conditional mutual information I(X; Y | Z) via B-spline vine copula.

    Parameters
    ----------
    X : array-like of shape (T, 1) or (T,)
        Predictor variable.
    Y : array-like of shape (T, 1) or (T,)
        Target variable.
    Z : array-like of shape (T, m) or None
        Conditioning variables. If None, estimates marginal MI I(X; Y).
    n_internal : int, default=5
        Number of internal knots per axis for the 2D B-spline copula.
    deg : int, default=3
        B-spline degree.
    lam : float, default=1.5e-2
        Second-order difference smoothness penalty.
    grid_size : int, default=25
        Grid resolution for fast empirical copula evaluation.
    order_by_tau : bool, default=True
        Order conditioning variables by |Kendall's tau| with Y before fitting
        the D-vine (ignored when ``z_cache`` is supplied).
    cop_template : BivariateBSplineCopula or None
        Optional reusable template to avoid rebuilding knots/Hessian.
    z_cache : VineConditioningCache or None
        Optional pre-fitted conditioning cache for Z.

    Returns
    -------
    cmi : float
        Estimated conditional mutual information in nats (clamped to >= 0).

    Notes
    -----
    This estimator relies on the standard D-vine simplifying (partial-copula)
    assumption, modeling the conditional copula of :math:`(U_{X|Z}, U_{Y|Z})`
    as invariant across values of the conditioning variable :math:`Z`. When the
    simplifying assumption holds, it achieves lower variance than local k-NN
    estimators at moderate-to-large sample sizes. However, if the conditional
    dependence structure strongly varies or reverses sign across regimes of
    :math:`Z`, opposite departures from independence can cancel in the pooled
    partial copula and attenuate the estimated CMI; in such non-simplifying
    regimes, local estimators such as ``'knn'`` remain preferable.
    """
    x_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(Y, dtype=float)
    if x_arr.ndim == 2:
        if x_arr.shape[1] != 1:
            raise ValueError(
                "vine_copula estimator currently requires 1D X (shape (T, 1))."
            )
        x_arr = x_arr[:, 0]
    if y_arr.ndim == 2:
        if y_arr.shape[1] != 1:
            raise ValueError(
                "vine_copula estimator currently requires 1D Y (shape (T, 1))."
            )
        y_arr = y_arr[:, 0]

    u_x = to_pseudo_observations(x_arr)
    u_y = to_pseudo_observations(y_arr)

    if cop_template is None:
        cop_template = BivariateBSplineCopula(
            n_internal=n_internal, deg=deg, lam=lam, grid_size=grid_size
        )

    if z_cache is not None:
        u_x_cond = z_cache.condition(u_x)
        u_y_cond = z_cache.condition(u_y)
    elif Z is not None:
        z_arr = np.asarray(Z, dtype=float)
        if z_arr.ndim == 1:
            z_arr = z_arr.reshape(-1, 1)
        if z_arr.shape[1] > 0:
            U_z = [to_pseudo_observations(z_arr[:, j]) for j in range(z_arr.shape[1])]
            if order_by_tau:
                U_z = _order_conditioning_by_tau(U_z, u_y)
            cache = VineConditioningCache(U_z, cop_template)
            u_x_cond = cache.condition(u_x)
            u_y_cond = cache.condition(u_y)
        else:
            u_x_cond, u_y_cond = u_x, u_y
    else:
        u_x_cond, u_y_cond = u_x, u_y

    cop_template.fit(u_x_cond, u_y_cond)
    cmi = cop_template.mutual_information(u_x_cond, u_y_cond)
    return max(0.0, float(cmi)) if np.isfinite(cmi) else float(cmi)


def vine_copula_shuffle_test(
    X,
    Y,
    Z,
    observed_cmi=None,
    alpha=0.05,
    n_shuffles=100,
    rng=None,
    early_stop=False,
    n_internal=5,
    deg=3,
    lam=1.5e-2,
    grid_size=25,
    order_by_tau=True,
    cop_template=None,
    u_x_cond=None,
    u_y_cond=None,
):
    """Circular-shift partial-copula permutation test for vine copula CMI.

    Conditions X and Y on Z once via D-vine Rosenblatt transforms to obtain
    conditional pseudo-observations (u_{X|Z}, u_{Y|Z}), precomputes derivative
    B-spline matrices once, and generates temporal-dependence-preserving
    surrogates by circularly shifting u_{X|Z}.
    """
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1.")
    minimum_p_value = 1.0 / (n_shuffles + 1)
    if minimum_p_value > alpha:
        warnings.warn(
            f"n_shuffles={n_shuffles} is too small for alpha={alpha}: "
            "the minimum attainable p-value exceeds alpha.",
            UserWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(rng)
    if cop_template is None:
        cop_template = BivariateBSplineCopula(
            n_internal=n_internal, deg=deg, lam=lam, grid_size=grid_size
        )

    if u_x_cond is None or u_y_cond is None:
        x_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(Y, dtype=float)
        if x_arr.ndim == 2:
            x_arr = x_arr[:, 0]
        if y_arr.ndim == 2:
            y_arr = y_arr[:, 0]
        u_x = to_pseudo_observations(x_arr)
        u_y = to_pseudo_observations(y_arr)
        if Z is not None:
            z_arr = np.asarray(Z, dtype=float)
            if z_arr.ndim == 1:
                z_arr = z_arr.reshape(-1, 1)
            if z_arr.shape[1] > 0:
                U_z = [
                    to_pseudo_observations(z_arr[:, j]) for j in range(z_arr.shape[1])
                ]
                if order_by_tau:
                    U_z = _order_conditioning_by_tau(U_z, u_y)
                cache = VineConditioningCache(U_z, cop_template)
                u_x_cond = cache.condition(u_x)
                u_y_cond = cache.condition(u_y)
            else:
                u_x_cond, u_y_cond = u_x, u_y
        else:
            u_x_cond, u_y_cond = u_x, u_y

    _, dBu_orig = cop_template.basis_and_deriv(u_x_cond)
    _, dBv_y = cop_template.basis_and_deriv(u_y_cond)

    if observed_cmi is None:
        cop_template.fit(u_x_cond, u_y_cond)
        observed_cmi = cop_template.mutual_information_from_derivs(dBu_orig, dBv_y)

    if not np.isfinite(observed_cmi):
        return {
            "Threshold": float("nan"),
            "Value": observed_cmi,
            "Pass": False,
            "P_value": float("nan"),
            "N_Completed": 0,
            "Early_Stopped": False,
            "N_Exceeded": 0,
        }

    T = len(u_x_cond)
    min_shift = max(1, min(max(10, T // 10), T // 2))
    use_roll = T - min_shift > min_shift
    if use_roll:
        shifts = rng.integers(min_shift, T - min_shift, size=n_shuffles)

    null_cmis = np.empty(n_shuffles, dtype=float)
    exceedances = 0
    n_completed = n_shuffles
    early_stopped = False

    for b in range(n_shuffles):
        if use_roll:
            s = int(shifts[b])
            u_x_surr = np.roll(u_x_cond, s)
            dBu_surr = np.roll(dBu_orig, s, axis=0)
        else:
            perm = rng.permutation(T)
            u_x_surr = u_x_cond[perm]
            dBu_surr = dBu_orig[perm]

        cop_template.fit(u_x_surr, u_y_cond)
        val = cop_template.mutual_information_from_derivs(dBu_surr, dBv_y)
        null_cmis[b] = val
        if val >= observed_cmi:
            exceedances += 1
        if early_stop and (1 + exceedances) / (n_shuffles + 1) > alpha:
            n_completed = b + 1
            early_stopped = True
            break

    completed = null_cmis[:n_completed]
    p_value = (1.0 + exceedances) / (n_completed + 1.0)
    threshold = float(np.quantile(completed, 1.0 - alpha))
    passed = (not early_stopped) and (p_value <= alpha)
    return {
        "Threshold": threshold,
        "Value": float(observed_cmi),
        "Pass": bool(passed),
        "P_value": float(p_value),
        "N_Completed": int(n_completed),
        "Early_Stopped": bool(early_stopped),
        "N_Exceeded": int(exceedances),
    }


def vine_copula_optimal_causation_entropy(
    X,
    Y,
    Z_init,
    rng,
    alpha_forward=0.05,
    alpha_backward=0.05,
    n_shuffles=100,
    early_stop=True,
    n_internal=5,
    deg=3,
    lam=1.5e-2,
    grid_size=25,
    order_by_tau=True,
    cop_template=None,
):
    """Run oCSE forward/backward selection with cached D-vine conditioning.

    Reuses a single ``BivariateBSplineCopula`` template and caches the
    conditioning sub-vine at each iteration via ``VineConditioningCache``,
    using the circular-shift partial-copula permutation test.
    """
    rng = np.random.default_rng(rng)
    if cop_template is None:
        cop_template = BivariateBSplineCopula(
            n_internal=n_internal, deg=deg, lam=lam, grid_size=grid_size
        )

    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float).ravel()
    n_features = X_arr.shape[1]
    if n_features == 0:
        return []

    U_X = to_pseudo_observations(X_arr)
    u_y = to_pseudo_observations(Y_arr)
    if Z_init is not None:
        Z_arr = np.asarray(Z_init, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        U_Z0 = [to_pseudo_observations(Z_arr[:, j]) for j in range(Z_arr.shape[1])]
    else:
        U_Z0 = []

    parents = []
    # Phase 1: Forward discovery
    while True:
        candidates = [j for j in range(n_features) if j not in parents]
        if not candidates:
            break
        U_z = U_Z0 + [U_X[:, p] for p in parents]
        if order_by_tau and len(U_z) > 1:
            U_z = _order_conditioning_by_tau(U_z, u_y)
        z_cache = VineConditioningCache(U_z, cop_template)
        u_y_cond = z_cache.condition(u_y)

        best_cand = None
        best_cmi = -np.inf
        best_ux_cond = None
        for c in candidates:
            u_x_cond = z_cache.condition(U_X[:, c])
            cop_template.fit(u_x_cond, u_y_cond)
            cmi = cop_template.mutual_information(u_x_cond, u_y_cond)
            if cmi > best_cmi:
                best_cmi = cmi
                best_cand = c
                best_ux_cond = u_x_cond

        res = vine_copula_shuffle_test(
            None,
            None,
            None,
            observed_cmi=best_cmi,
            alpha=alpha_forward,
            n_shuffles=n_shuffles,
            rng=rng,
            early_stop=early_stop,
            cop_template=cop_template,
            u_x_cond=best_ux_cond,
            u_y_cond=u_y_cond,
        )
        if res["Pass"]:
            parents.append(int(best_cand))
        else:
            break

    # Phase 2: Backward pruning
    for p in list(parents):
        other = [q for q in parents if q != p]
        U_z = U_Z0 + [U_X[:, q] for q in other]
        if order_by_tau and len(U_z) > 1:
            U_z = _order_conditioning_by_tau(U_z, u_y)
        z_cache = VineConditioningCache(U_z, cop_template)
        u_y_cond = z_cache.condition(u_y)
        u_x_cond = z_cache.condition(U_X[:, p])

        cop_template.fit(u_x_cond, u_y_cond)
        cmi = cop_template.mutual_information(u_x_cond, u_y_cond)
        res = vine_copula_shuffle_test(
            None,
            None,
            None,
            observed_cmi=cmi,
            alpha=alpha_backward,
            n_shuffles=n_shuffles,
            rng=rng,
            early_stop=early_stop,
            cop_template=cop_template,
            u_x_cond=u_x_cond,
            u_y_cond=u_y_cond,
        )
        if not res["Pass"]:
            parents.remove(p)

    return parents
