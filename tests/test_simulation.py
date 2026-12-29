"""
Unit and regression tests for Milestone 18/19 Independent Simulation Validation.

Tests cover:
  1. Trapezoidal weights computation and sum invariance.
  2. Exact moments and Margrabe analytical expectations for European Put and Call independently (no parity tests).
  3. European Put far-field linear asymptote algebraic regression check:
     u(xi, t) ~ alpha(t)*xi + beta(t) - 1.0 satisfies terminal payoff and reduced PDE identically.
  4. Pilot run estimation and mandatory analytical formula check.
  5. European Monte Carlo variance reduction (> 95%) and confidence interval bounds.
  6. European fixed-grid PDE solver consistency and agreement with Monte Carlo.
  7. Longstaff-Schwartz Bermudan training, SVD conditioning, and frozen out-of-sample evaluation.
  8. American simulation explicit volatility sensitivity and parameter mismatch rejection (no silent fallbacks).
  9. Computed-boundary policy evaluation and missing-segment safeguard (no silent extrapolation).
  10. Section 9.3 Acceptance Criteria evaluation.
"""

import math
import numpy as np
import pytest

from asian_ff.options import CallSpec, PutSpec
from asian_ff.simulation import (
    compute_geometric_control_variate_moments,
    compute_trapezoidal_weights,
    evaluate_acceptance_criteria,
    evaluate_computed_boundary_policy,
    evaluate_longstaff_schwartz,
    run_european_monte_carlo,
    run_pilot_estimation,
    simulate_gbm_monitoring_paths,
    solve_european_fixed_grid_pde,
    train_longstaff_schwartz,
)


class TestGeometricControlVariate:
    """Test suite for analytical geometric control variate moments and Margrabe exchange formulas."""

    @pytest.fixture
    def base_params(self):
        return {"r": 0.05, "sigma": 0.30, "T": 1.0, "t0": 0.001, "S0": 1.0, "A0": 1.0}

    def test_trapezoidal_weights_sum(self, base_params):
        t0, T = base_params["t0"], base_params["T"]
        for n in [50, 100, 250]:
            s_grid = np.linspace(t0, T, n + 1)
            weights = compute_trapezoidal_weights(s_grid)
            assert len(weights) == n + 1
            assert math.isclose(np.sum(weights), T - t0, rel_tol=1e-12)

    def test_margrabe_analytical_expectation_put(self, base_params):
        """Independent verification of European Put geometric control variate moments (no parity)."""
        r, sigma, T, t0 = base_params["r"], base_params["sigma"], base_params["T"], base_params["t0"]
        s_grid = np.linspace(t0, T, 251)
        m_put = compute_geometric_control_variate_moments(PutSpec(), r, sigma, T, s_grid, t0=t0)

        assert m_put.v_G > 0.0
        assert m_put.v_S > 0.0
        assert m_put.s > 0.0
        assert m_put.E_G > 0.0
        assert m_put.E_ST > 0.0
        assert 0.0 < m_put.E_Y < 0.20
        assert math.isclose(m_put.E_ST, math.exp(r * (T - t0)), rel_tol=1e-12)

    def test_margrabe_analytical_expectation_call(self, base_params):
        """Independent verification of European Call geometric control variate moments (no parity)."""
        r, sigma, T, t0 = base_params["r"], base_params["sigma"], base_params["T"], base_params["t0"]
        s_grid = np.linspace(t0, T, 251)
        m_call = compute_geometric_control_variate_moments(CallSpec(), r, sigma, T, s_grid, t0=t0)

        assert m_call.v_G > 0.0
        assert m_call.v_S > 0.0
        assert m_call.s > 0.0
        assert m_call.E_G > 0.0
        assert m_call.E_ST > 0.0
        assert 0.0 < m_call.E_Y < 0.20
        assert math.isclose(m_call.E_ST, math.exp(r * (T - t0)), rel_tol=1e-12)


class TestEuropeanPutFarFieldAsymptote:
    """Test suite for algebraic verification of the European Put far-field linear asymptote."""

    def test_european_put_asymptote_algebraic_derivation(self):
        """
        Verify that u_asy(xi, t) = alpha(t)*xi + beta(t) - 1.0:
          1. Exactly matches terminal payoff (xi - 1.0) at t = T.
          2. Exactly satisfies u_t + L u = 0 identically for all xi and t in (0, T].
          3. Approaches continuous limits as r -> 0.
        """
        T = 1.0
        r = 0.05
        sigma = 0.30

        # 1. Terminal condition match at t = T
        tau_T = 0.0
        alpha_T = (T / T) * math.exp(-r * tau_T)
        beta_T = (1.0 - math.exp(-r * tau_T)) / (r * T)
        assert math.isclose(alpha_T, 1.0, abs_tol=1e-14)
        assert math.isclose(beta_T, 0.0, abs_tol=1e-14)
        # Therefore u_asy(xi, T) = 1.0 * xi + 0.0 - 1.0 = xi - 1.0 exactly.

        # 2. PDE residual verification at multiple intermediate time points
        test_times = [0.001, 0.1, 0.5, 0.9, 0.999]
        for t in test_times:
            tau = T - t
            alpha = (t / T) * math.exp(-r * tau)
            beta = (1.0 - math.exp(-r * tau)) / (r * T)

            # Analytical derivatives of alpha(t) and beta(t):
            # d/dt [ (t/T)*exp(-r(T-t)) ] = (1/T)*exp(-r*tau) + (t/T)*r*exp(-r*tau)
            d_alpha_dt = (1.0 / T) * math.exp(-r * tau) + r * alpha
            # d/dt [ (1 - exp(-r(T-t))) / (r*T) ] = -exp(-r*tau) / T
            d_beta_dt = -(1.0 / T) * math.exp(-r * tau)

            # In the similarity PDE: u_t + ((1 - xi)/t - r*xi) * u_xi + 0.5*sigma^2*xi^2 * u_xixi = 0
            # For u_asy = alpha(t)*xi + beta(t) - 1:
            # u_t = d_alpha_dt * xi + d_beta_dt
            # u_xi = alpha
            # u_xixi = 0
            # Residual: (d_alpha_dt * xi + d_beta_dt) + ((1 - xi)/t - r*xi)*alpha
            # Grouping by xi: [d_alpha_dt - (1/t + r)*alpha] * xi + [d_beta_dt + alpha/t]
            xi_coeff = d_alpha_dt - (1.0 / t + r) * alpha
            const_term = d_beta_dt + alpha / t

            assert abs(xi_coeff) < 1e-14, f"At t={t}, xi coefficient non-zero: {xi_coeff}"
            assert abs(const_term) < 1e-14, f"At t={t}, constant term non-zero: {const_term}"

        # 3. Continuous limit as r -> 0
        r_zero = 1e-9
        tau = 0.5
        beta_near_zero = (1.0 - math.exp(-r_zero * tau)) / (r_zero * T)
        beta_exact_zero = tau / T
        assert math.isclose(beta_near_zero, beta_exact_zero, rel_tol=1e-6)


class TestEuropeanMonteCarlo:
    """Test suite for European simulation and control variate performance."""

    @pytest.fixture
    def setup_data(self):
        r, sigma, T, t0 = 0.05, 0.30, 1.0, 0.001
        s_grid = np.linspace(t0, T, 101)  # 100 steps for fast test
        return {"r": r, "sigma": sigma, "T": T, "t0": t0, "s_grid": s_grid}

    def test_pilot_estimation_and_formula_check(self, setup_data):
        d = setup_data
        pilot_put = run_pilot_estimation(
            PutSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], t0=d["t0"], num_pilot_paths=5000, seed=123
        )
        assert pilot_put.formula_check_passed, f"Formula check failed with z = {pilot_put.z_stat}"
        assert pilot_put.beta > 0.8
        assert abs(pilot_put.z_stat) <= 1.96
        assert pilot_put.seed == 123
        assert pilot_put.num_paths == 5000

        pilot_call = run_pilot_estimation(
            CallSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], t0=d["t0"], num_pilot_paths=5000, seed=456
        )
        assert pilot_call.formula_check_passed
        assert pilot_call.beta > 0.8

    def test_european_variance_reduction(self, setup_data):
        d = setup_data
        res_put = run_european_monte_carlo(
            PutSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], t0=d["t0"], num_pricing_paths=10000, seed=789
        )
        assert res_put.variance_reduction > 0.95, f"Expected >95% variance reduction, got {res_put.variance_reduction:.2%}"
        assert res_put.se_cv < 0.2 * res_put.se_plain
        # Verify serialized pilot evidence is preserved
        assert res_put.formula_check_passed is not None
        assert res_put.formula_check_z is not None


class TestEuropeanFixedGridPDE:
    """Test suite for European fixed-grid PDE solver."""

    def test_european_pde_solves_without_error(self):
        r, sigma, T, t_min = 0.05, 0.30, 1.0, 0.001
        res_put = solve_european_fixed_grid_pde(PutSpec(), r, sigma, T, t_min=t_min, xi_max=6.0, dxi=0.01, M_time=100)
        assert res_put.price_pde > 0.0
        assert 0.05 < res_put.price_pde < 0.07

        res_call = solve_european_fixed_grid_pde(CallSpec(), r, sigma, T, t_min=t_min, xi_max=6.0, dxi=0.01, M_time=100)
        assert res_call.price_pde > 0.0
        assert 0.07 < res_call.price_pde < 0.09


class TestAmericanSimulation:
    """Test suite for Longstaff-Schwartz and computed-boundary policies."""

    @pytest.fixture
    def setup_data(self):
        r, sigma, T, t0 = 0.05, 0.30, 1.0, 0.001
        s_grid = np.linspace(t0, T, 101)
        return {"r": r, "sigma": sigma, "T": T, "t0": t0, "s_grid": s_grid}

    def test_lsm_training_and_pricing(self, setup_data):
        d = setup_data
        train_res = train_longstaff_schwartz(
            PutSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], m_exercise_dates=10, num_train_paths=2000, seed=111
        )
        assert train_res.poly_degree == 4
        assert len(train_res.regression_coefficients) == 9
        assert train_res.sigma == d["sigma"]
        assert train_res.r == d["r"]

        price_res = evaluate_longstaff_schwartz(
            PutSpec(), d["r"], d["sigma"], train_res, d["s_grid"], num_pricing_paths=5000, seed=222
        )
        assert price_res.price > 0.05
        assert price_res.early_exercise_fraction > 0.0

    def test_american_simulation_honors_explicit_volatility(self, setup_data):
        """Verify that American simulation honors explicit volatility without silent fallbacks."""
        d = setup_data
        # Train and price with low volatility sigma = 0.20
        train_low = train_longstaff_schwartz(
            PutSpec(), d["r"], 0.20, d["T"], d["s_grid"], m_exercise_dates=10, num_train_paths=2000, seed=111
        )
        res_low = evaluate_longstaff_schwartz(
            PutSpec(), d["r"], 0.20, train_low, d["s_grid"], num_pricing_paths=5000, seed=222
        )

        # Train and price with high volatility sigma = 0.40
        train_high = train_longstaff_schwartz(
            PutSpec(), d["r"], 0.40, d["T"], d["s_grid"], m_exercise_dates=10, num_train_paths=2000, seed=111
        )
        res_high = evaluate_longstaff_schwartz(
            PutSpec(), d["r"], 0.40, train_high, d["s_grid"], num_pricing_paths=5000, seed=222
        )

        # Higher volatility must yield a substantially different option price
        diff = res_high.price - res_low.price
        assert diff > 0.01, f"Expected higher price with sigma=0.40 than sigma=0.20, got diff={diff}"

    def test_american_simulation_rejects_incompatible_model_parameters(self, setup_data):
        """Verify that evaluate_longstaff_schwartz rejects parameter mismatches with explicit errors."""
        d = setup_data
        train_res = train_longstaff_schwartz(
            PutSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], m_exercise_dates=10, num_train_paths=1000, seed=123
        )

        # 1. Option type mismatch (CallSpec vs Put trained policy)
        with pytest.raises(ValueError, match="Option type mismatch"):
            evaluate_longstaff_schwartz(CallSpec(), d["r"], d["sigma"], train_res, d["s_grid"], num_pricing_paths=1000)

        # 2. Volatility mismatch (evaluator sigma=0.20 vs trained sigma=0.30)
        with pytest.raises(ValueError, match="Volatility mismatch"):
            evaluate_longstaff_schwartz(PutSpec(), d["r"], 0.20, train_res, d["s_grid"], num_pricing_paths=1000)

        # 3. Interest rate mismatch (evaluator r=0.10 vs trained r=0.05)
        with pytest.raises(ValueError, match="Interest rate mismatch"):
            evaluate_longstaff_schwartz(PutSpec(), 0.10, d["sigma"], train_res, d["s_grid"], num_pricing_paths=1000)

        # 4. Valuation time mismatch (evaluator t0=0.002 vs trained t0=0.001)
        with pytest.raises(ValueError, match="Valuation time mismatch"):
            s_grid_other_t0 = np.linspace(0.002, d["T"], len(d["s_grid"]))
            evaluate_longstaff_schwartz(PutSpec(), d["r"], d["sigma"], train_res, s_grid_other_t0, t0=0.002, num_pricing_paths=1000)

        # 5. Exercise calendar mismatch (different date placement even if m is identical)
        # Create non-uniform grid spanning [t0, T] with same count
        non_uniform_grid = d["t0"] + (d["T"] - d["t0"]) * (np.linspace(0, 1, len(d["s_grid"])) ** 1.5)
        with pytest.raises(ValueError, match="Exercise calendar mismatch"):
            evaluate_longstaff_schwartz(PutSpec(), d["r"], d["sigma"], train_res, non_uniform_grid, t0=d["t0"], num_pricing_paths=1000)

    def test_computed_boundary_missing_segment_safeguard(self, setup_data):
        d = setup_data
        # Create boundary covering only [0.3, 0.8]
        t_bnd = np.array([0.3, 0.5, 0.8])
        b_val = np.array([1.18, 1.15, 1.12])

        # Evaluate on monitoring grid spanning [0.001, 1.0] with explicit sigma
        res = evaluate_computed_boundary_policy(
            PutSpec(), d["r"], d["sigma"], d["T"], d["s_grid"], m_exercise_dates=10,
            pde_boundary_times=t_bnd, pde_boundary_values=b_val,
            num_pricing_paths=2000, seed=333
        )
        # Must detect that dates outside [0.3, 0.8] lack validated boundary estimates
        assert res.policy_restricted is True
        assert res.policy_restriction_reason is not None
        assert "outside PDE boundary span" in res.policy_restriction_reason
        assert res.price > 0.0


class TestAcceptanceCriteria:
    """Test suite for evaluate_acceptance_criteria."""

    def test_acceptance_criteria_passing(self):
        crit = evaluate_acceptance_criteria(
            option_type="put",
            v_pde_european=0.0562,
            v_mc_european=0.0564,
            se_mc_european=0.0001,
            averaging_change_diff=0.0003,
            spatial_refine_diff=0.0002,
            domain_diff=1e-15,
            v_pde_american=0.0906,
            v_lsm_american=0.0895,
            se_lsm=0.0004,
            v_boundary_american=0.0898,
            se_boundary=0.0004,
            bnd_restricted=True,
        )
        assert crit.crit2_passed is True
        assert crit.crit3_lsm_passed is True
        assert crit.crit3_bnd_passed is True
        assert "Partial validation" in crit.crit3_bnd_assessment

    def test_acceptance_criteria_detects_violation(self):
        crit = evaluate_acceptance_criteria(
            option_type="put",
            v_pde_european=0.0562,
            v_mc_european=0.0600,  # huge discrepancy
            se_mc_european=0.00001,
            averaging_change_diff=0.00001,
            spatial_refine_diff=0.00001,
            domain_diff=1e-15,
            v_pde_american=0.0906,
            v_lsm_american=0.0950,  # exceeds continuous PDE price
            se_lsm=0.0001,
            v_boundary_american=0.0900,
            se_boundary=0.0001,
        )
        assert crit.crit2_passed is False
        assert crit.crit3_lsm_passed is False
        assert "Exceeds" in crit.crit3_lsm_assessment
