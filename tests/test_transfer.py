"""
Tests for penalty-to-front-fixing profile transfer (Milestone 11).

Covers:
  - Put and Call exact endpoint conditions (values and smooth pasting).
  - Division-by-zero avoidance at Call computational endpoint x = 0.
  - Sub-grid boundary handling and exact boundary/node coincidence handling.
  - Call far-field tail truncation handling and query counting.
  - Shape diagnostics: obstacle, non-negativity, slope bounds, and physical convexity.
  - Verification that Call convexity uses secant slopes in xi and permits v_xx < 0.
  - Finite-difference smooth-pasting residual behavior under N = 200 -> 400 refinement.
  - Fallback to PCHIP and clean failure rejection when profile requirements are violated.
  - Full PDE simulation transfer verification for Put and Call.
"""

import math
import numpy as np
import pytest

from asian_ff.boundary_estimation import (
    BoundaryEstimationResult,
    compute_theoretical_curvature,
    estimate_exercise_boundary,
)
from asian_ff.options import CallSpec, PutSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import PenaltyStageResult, run_penalty_startup_stage
from asian_ff.transfer import (
    EndpointResiduals,
    ProfileDiagnostics,
    TransferResult,
    evaluate_call_diagnostics,
    evaluate_put_diagnostics,
    transfer_penalty_to_front_fixing,
)


def make_mock_stage_result(
    option_type: str,
    xi_grid: np.ndarray,
    u_profile: np.ndarray,
    max_violation: float = 1e-8,
    handover_time: float = 0.9,
    rho: float = 1e9,
) -> PenaltyStageResult:
    """Create a minimal valid PenaltyStageResult for unit testing transfer."""
    idx_1 = np.argmin(np.abs(xi_grid - 1.0))
    return PenaltyStageResult(
        option_type=option_type,
        spatial_grid=xi_grid,
        handover_profile=u_profile,
        handover_time=handover_time,
        handover_at_xi_1=float(u_profile[idx_1]),
        accepted_times=np.array([1.0, handover_time], dtype=np.float64),
        step_violations=np.array([0.0, max_violation], dtype=np.float64),
        max_violation=max_violation,
        iterations_per_step=[2, 2],
        raw_residuals_per_step=[1e-12, 1e-12],
        normalized_residuals_per_step=[1e-2, 1e-2],
        active_nodes_per_step=[10, 10],
        upwind_fractions_per_step=[0.0, 0.0],
        num_retries=0,
        num_subdivisions=0,
        upper_boundary_contact=True,
        settings={"rho": rho, "dxi": float(xi_grid[1] - xi_grid[0])},
    )


# ==============================================================================
# 1. Exact Endpoint Conditions & Mappings
# ==============================================================================


def test_put_exact_endpoint_conditions():
    """Verify that Put profile transfer enforces exact endpoint values and smooth pasting."""
    B_0 = 1.15
    xi_grid = np.linspace(0.0, 3.0, 301)  # h = 0.01
    # Realistic shape-preserving option profile: u = (B_0 - 1) * (xi / B_0)^p with p = B_0 / (B_0 - 1)
    p = B_0 / (B_0 - 1.0)
    u_profile = np.where(xi_grid >= B_0, xi_grid - 1.0, (B_0 - 1.0) * (xi_grid / B_0) ** p)

    mock_res = make_mock_stage_result("put", xi_grid, u_profile)
    res = transfer_penalty_to_front_fixing(
        spec=PutSpec(),
        stage_result=mock_res,
        r=0.05,
        sigma=0.30,
        N_front=200,
        B_0=B_0,
        manufactured_mode=True,
    )

    assert res.is_valid
    # Exact endpoint values: w(0) = u(0) and w(1) = B_0 - 1
    assert math.isclose(res.mapped_profile[0], u_profile[0], abs_tol=1e-14)
    assert math.isclose(res.mapped_profile[-1], B_0 - 1.0, abs_tol=1e-14)

    # Analytic smooth-pasting residual: |w_x(1) - B_0| < 1e-12
    assert res.endpoint_residuals.analytic_smooth_pasting_residual < 1e-12
    assert res.endpoint_residuals.exact_endpoint_value_residual < 1e-14


def test_call_exact_endpoint_conditions_and_zero_division():
    """Verify that Call profile transfer sets x=0 to 0 exactly without division by zero."""
    B_0 = 0.85
    xi_grid = np.linspace(0.0, 6.0, 601)  # h = 0.01
    # Realistic shape-preserving call profile: u = (1 - B_0) * (B_0 / xi)^q with q = B_0 / (1 - B_0)
    q = B_0 / (1.0 - B_0)
    safe_xi = np.maximum(xi_grid, 1e-12)
    u_profile = np.where(xi_grid <= B_0, 1.0 - xi_grid, (1.0 - B_0) * (B_0 / safe_xi) ** q)

    mock_res = make_mock_stage_result("call", xi_grid, u_profile)
    res = transfer_penalty_to_front_fixing(
        spec=CallSpec(),
        stage_result=mock_res,
        r=0.05,
        sigma=0.30,
        N_front=200,
        B_0=B_0,
        manufactured_mode=True,
    )

    assert res.is_valid
    # Exact endpoint values: v(0) = 0 and v(1) = 1 - B_0
    assert math.isclose(res.mapped_profile[0], 0.0, abs_tol=1e-14)
    assert math.isclose(res.mapped_profile[-1], 1.0 - B_0, abs_tol=1e-14)

    # Analytic smooth-pasting residual: |v_x(1) - B_0| < 1e-12
    assert res.endpoint_residuals.analytic_smooth_pasting_residual < 1e-12
    assert res.endpoint_residuals.exact_endpoint_value_residual < 1e-14


# ==============================================================================
# 2. Boundary / Node Coincidence & Tail Truncation
# ==============================================================================


def test_subgrid_boundary_and_exact_node_coincidence():
    """Verify that transfer handles both strictly sub-grid boundaries and exact node coincidence."""
    xi_grid = np.linspace(0.0, 2.0, 201)  # h = 0.01 (nodes at 0.0, 0.01, ..., 1.15, ..., 2.0)
    u_profile = np.maximum(xi_grid - 1.0, 0.0) + 0.1
    mock_res = make_mock_stage_result("put", xi_grid, u_profile)

    # Case 1: Subgrid boundary B_0 = 1.155 (strictly between 1.15 and 1.16)
    res_sub = transfer_penalty_to_front_fixing(
        PutSpec(), mock_res, r=0.05, sigma=0.30, N_front=100, B_0=1.155, manufactured_mode=True
    )
    assert res_sub.B_0 == 1.155

    # Case 2: Exact node coincidence B_0 = 1.15 (exactly matches node index 115)
    res_coinc = transfer_penalty_to_front_fixing(
        PutSpec(), mock_res, r=0.05, sigma=0.30, N_front=100, B_0=1.15, manufactured_mode=True
    )
    assert res_coinc.B_0 == 1.15


def test_call_far_field_tail_truncation():
    """Verify that queries beyond finite L are truncated to 0 and their count is recorded."""
    B_0 = 0.80
    L = 4.0
    xi_grid = np.linspace(0.0, L, 401)
    u_profile = np.maximum(1.0 - xi_grid, 0.0)
    mock_res = make_mock_stage_result("call", xi_grid, u_profile)

    # If N = 200, dx = 0.005. For x in (0, 1]:
    # xi_query = B_0 / x. For x <= B_0 / L = 0.80 / 4.0 = 0.20, xi_query >= 4.0.
    res = transfer_penalty_to_front_fixing(
        CallSpec(), mock_res, r=0.05, sigma=0.30, N_front=200, B_0=B_0, manufactured_mode=True
    )
    assert res.num_truncated_tail_queries > 0
    # For small x, profile should be zero
    idx_small = int(0.10 * 200)  # x = 0.10 -> xi = 8.0 > L
    assert res.mapped_profile[idx_small] == 0.0


# ==============================================================================
# 3. Shape Diagnostics & Call Convexity in xi Coordinates
# ==============================================================================


def test_call_convexity_diagnostic_permits_negative_v_xx():
    """Verify that call convexity diagnostic uses secant slopes in xi and permits v_xx < 0.

    Uses a genuinely concave mapped example for x > 0:
      B = 0.25, p = 1/3,
      u(xi) = (1 - B) * (B / xi)^p,
      v(x) = (1 - B) * x^p.
    For this profile:
      u_xixi = (1 - B) * B^p * p * (p + 1) * xi^{-(p+2)} > 0  (strictly convex in xi).
      v_xx = (1 - B) * p * (p - 1) * x^{p-2} < 0              (strictly concave in x).
    """
    B_0 = 0.25
    p = 1.0 / 3.0
    x_sample = np.linspace(0.01, 1.0, 200)

    # Mapped profile: v(x) = (1 - B_0) * x^p
    v_sample = (1.0 - B_0) * (x_sample ** p)
    # Derivative: v_x(x) = (1 - B_0) * p * x^{p - 1}
    v_x_sample = (1.0 - B_0) * p * (x_sample ** (p - 1.0))
    # Second derivative: v_xx(x) = (1 - B_0) * p * (p - 1) * x^{p - 2}
    v_xx_sample = (1.0 - B_0) * p * (p - 1.0) * (x_sample ** (p - 2.0))

    # 1. Verify that v_xx is strictly negative for all x > 0
    assert np.all(v_xx_sample < 0.0)

    # 2. Verify that u(xi) is strictly convex in physical coordinate xi = B_0 / x
    xi_sample = B_0 / x_sample
    u_xixi_sample = (1.0 - B_0) * (B_0 ** p) * p * (p + 1.0) * (xi_sample ** (-(p + 2.0)))
    assert np.all(u_xixi_sample > 0.0)

    # 3. Verify that evaluate_call_diagnostics passes convexity (secant slopes in xi)
    diag = evaluate_call_diagnostics(x_sample, v_sample, v_x_sample, B_0)
    assert diag.passes_convexity
    assert diag.passes_nonnegativity
    assert diag.passes_slope


# ==============================================================================
# 4. Discrete Finite-Difference Derivative Convergence (N = 200 -> 400)
# ==============================================================================


def test_finite_difference_residual_refinement():
    """Verify that 3-point backward difference smooth-pasting error decreases with grid refinement."""
    B_0 = 1.15
    xi_grid = np.linspace(0.0, 3.0, 601)  # h = 0.005
    p = B_0 / (B_0 - 1.0)
    u_profile = np.where(xi_grid >= B_0, xi_grid - 1.0, (B_0 - 1.0) * (xi_grid / B_0) ** p)

    mock_res = make_mock_stage_result("put", xi_grid, u_profile)

    res_200 = transfer_penalty_to_front_fixing(
        PutSpec(), mock_res, r=0.05, sigma=0.30, N_front=200, B_0=B_0, manufactured_mode=True
    )
    res_400 = transfer_penalty_to_front_fixing(
        PutSpec(), mock_res, r=0.05, sigma=0.30, N_front=400, B_0=B_0, manufactured_mode=True
    )

    err_200 = res_200.endpoint_residuals.finite_difference_smooth_pasting_residual
    err_400 = res_400.endpoint_residuals.finite_difference_smooth_pasting_residual

    # For smooth profiles with non-zero higher derivatives, the discrete 3-point
    # backward difference truncation error scales like O(dx^2).
    # Refinement N=200 -> 400 (halving dx) reduces discrete FD error by approximately 4x.
    assert err_400 < err_200
    ratio = err_200 / err_400
    assert 3.5 <= ratio <= 4.5, f"Expected second-order FD reduction ~4, got {ratio:.2f}"


# ==============================================================================
# 5. Fallback & Failure Rejection
# ==============================================================================


def test_fallback_failure_rejection():
    """Verify that transfer explicitly fails when both CubicSpline and PCHIP violate shape checks."""
    B_0 = 1.15
    xi_grid = np.linspace(0.0, 2.0, 201)
    # Severely oscillate u_profile to create huge negative values and non-convexity
    u_profile = (xi_grid - 1.0) + np.sin(50.0 * xi_grid) * 5.0
    mock_res = make_mock_stage_result("put", xi_grid, u_profile)

    res = transfer_penalty_to_front_fixing(
        PutSpec(), mock_res, r=0.05, sigma=0.30, N_front=200, B_0=B_0,
        manufactured_mode=True, tol_nonneg=1e-5, tol_obs=1e-5, tol_conv=1e-5,
    )

    assert not res.is_valid
    assert res.failure_reason is not None
    assert "rejected" in res.failure_reason


def test_actual_pde_profile_transfer_put_and_call():
    """Verify end-to-end profile transfer on actual PDE simulation data."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    grid = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=100)

    # 1. Put Option
    stage_p = run_penalty_startup_stage(PutSpec(), model, grid, rho=1e9)
    res_p = transfer_penalty_to_front_fixing(PutSpec(), stage_p, r=0.05, sigma=0.30, N_front=100)
    assert res_p.is_valid
    assert res_p.B_0 >= 1.0
    assert res_p.endpoint_residuals.exact_endpoint_value_residual < 1e-12
    assert res_p.endpoint_residuals.analytic_smooth_pasting_residual < 1e-10

    # 2. Call Option
    stage_c = run_penalty_startup_stage(CallSpec(), model, grid, rho=1e9)
    res_c = transfer_penalty_to_front_fixing(CallSpec(), stage_c, r=0.05, sigma=0.30, N_front=100)
    assert res_c.is_valid
    assert 0.0 < res_c.B_0 <= 1.0 / (1.0 + 0.05 * 0.9)
    assert res_c.endpoint_residuals.exact_endpoint_value_residual < 1e-12
    assert res_c.endpoint_residuals.analytic_smooth_pasting_residual < 1e-10


# ==============================================================================
# 6. Production Acceptance Bug Regressions
# ==============================================================================


def test_low_resolution_boundary_rejection():
    """Verify that transfer rejects boundaries when estimator screening fails (resolution < 100)."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    # Put, dxi=0.005, Mp=100, rho=1e8 gives resolution_ratio ~ 76.8 < 100
    grid = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=100)
    stage_p = run_penalty_startup_stage(PutSpec(), model, grid, rho=1e8)
    b_p = estimate_exercise_boundary(PutSpec(), stage_p, r=0.05, sigma=0.30)

    # 1. Estimator screen fails
    assert not b_p.is_usable
    assert b_p.resolution_ratio < 100.0

    # 2. Automatic transfer must reject with clear failure reason before interpolation
    with pytest.raises(ValueError, match="boundary estimator failed required screening"):
        transfer_penalty_to_front_fixing(PutSpec(), stage_p, r=0.05, sigma=0.30, boundary_result=b_p)

    # 3. Explicit B_0 in production mode must NOT bypass screening on unusable boundary
    with pytest.raises(ValueError, match="boundary estimator failed required screening"):
        transfer_penalty_to_front_fixing(
            PutSpec(), stage_p, r=0.05, sigma=0.30, B_0=1.135, boundary_result=b_p
        )

    # 4. Explicit B_0 on a usable boundary must match the screened estimator
    grid_fine = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=100)
    stage_fine = run_penalty_startup_stage(PutSpec(), model, grid_fine, rho=1e9)
    b_fine = estimate_exercise_boundary(PutSpec(), stage_fine, r=0.05, sigma=0.30)
    assert b_fine.is_usable
    with pytest.raises(ValueError, match="In production mode, B_0 must match"):
        transfer_penalty_to_front_fixing(
            PutSpec(), stage_fine, r=0.05, sigma=0.30, B_0=1.50, boundary_result=b_fine
        )


def test_pchip_fallback_rejected_on_analytic_smooth_pasting():
    """Verify that PCHIP fallback is rejected when shape checks pass but smooth-pasting fails."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    # Fine put candidate with rho=1e9 (screening passes)
    grid = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=100)
    stage_p = run_penalty_startup_stage(PutSpec(), model, grid, rho=1e9)

    # Force primary failure so PCHIP fallback is evaluated
    res = transfer_penalty_to_front_fixing(
        PutSpec(), stage_p, r=0.05, sigma=0.30, N_front=100,
        _force_primary_failure=True, tol_smooth_pasting=1e-10,
    )

    # PCHIP preserves monotonicity, but its analytic smooth-pasting residual is ~7.8e-5 >> 1e-10
    assert not res.is_valid
    assert res.failure_reason is not None
    assert "PCHIP fallback rejected" in res.failure_reason
    assert "Analytic smooth-pasting residual" in res.failure_reason


