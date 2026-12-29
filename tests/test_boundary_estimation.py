"""
Tests for hand-over exercise-boundary estimators and curvature diagnostics (Milestone 10).

Covers:
  - Exact synthetic recovery of quadratic continuation gaps for Put and Call.
  - Verification that fitted curvature 2*m^2 matches theoretical curvature.
  - Boundary bracketing by E1 and E2.
  - Unclipped linear gap formulation preventing Call far-field false contact.
  - Negative tests: wrong fit-slope sign, insufficient nodes, non-finite inputs,
    missing connected contact region.
  - Resolution ratio screening threshold (>= 100) behavior.
  - Actual PDE simulation boundary estimation and fit-window sensitivity.
  - Scope disclaimer: exact synthetic recovery does not prove an order of accuracy
    on numerical PDE data.
"""

import math
from typing import List, Optional
import numpy as np
import pytest

from asian_ff.boundary_estimation import (
    BoundaryEstimationResult,
    compute_theoretical_curvature,
    compute_unclipped_linear_gap,
    estimate_exercise_boundary,
)
from asian_ff.options import CallSpec, PutSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import PenaltyStageResult, run_penalty_startup_stage


def make_mock_stage_result(
    option_type: str,
    xi_grid: np.ndarray,
    u_profile: np.ndarray,
    max_violation: float = 1e-8,
    handover_time: float = 0.9,
    rho: float = 1e8,
) -> PenaltyStageResult:
    """Create a minimal valid PenaltyStageResult for unit testing estimators."""
    return PenaltyStageResult(
        option_type=option_type,
        spatial_grid=xi_grid,
        handover_profile=u_profile,
        handover_time=handover_time,
        handover_at_xi_1=float(u_profile[np.argmin(np.abs(xi_grid - 1.0))]),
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
# 1. Theoretical Curvature Identity and Unclipped Linear Gap Checks
# ==============================================================================


def test_theoretical_curvature_formula():
    """Verify that theoretical curvature formula matches Milestone 4 identities with B^2."""
    sigma = 0.30
    r = 0.05
    t_h = 0.9

    # Put: kappa = 2 / (sigma^2 * B^2) * [(B - 1) / t_h + r * B]
    B_p = 1.15
    expected_put = (2.0 / ((sigma ** 2) * (B_p ** 2))) * ((B_p - 1.0) / t_h + r * B_p)
    calc_put = compute_theoretical_curvature("put", B_p, t_h, r, sigma)
    assert math.isclose(calc_put, expected_put, rel_tol=1e-14)
    assert calc_put > 0.0

    # Call: kappa = 2 / (sigma^2 * B^2) * [(1 - B) / t_h - r * B]
    B_c = 0.85
    expected_call = (2.0 / ((sigma ** 2) * (B_c ** 2))) * ((1.0 - B_c) / t_h - r * B_c)
    calc_call = compute_theoretical_curvature("call", B_c, t_h, r, sigma)
    assert math.isclose(calc_call, expected_call, rel_tol=1e-14)
    assert calc_call > 0.0

    # Domain error checks
    with pytest.raises(ValueError, match="strictly positive"):
        compute_theoretical_curvature("put", 0.0, t_h, r, sigma)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_theoretical_curvature("call", -1.0, t_h, r, sigma)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_theoretical_curvature("put", B_p, -0.1, r, sigma)


def test_unclipped_linear_gap_prevents_call_far_field_false_contact():
    """Verify that unclipped ell_c(xi) = 1 - xi prevents Call far-field zeros from false contact."""
    xi_grid = np.linspace(0.0, 5.0, 501)
    # Simulate a call profile that is 0 in the far field (e.g. for xi >= 2.0)
    u_profile = np.maximum(1.0 - xi_grid, 0.0)
    u_profile[xi_grid >= 2.0] = 0.0

    # Unclipped gap: u - (1 - xi)
    unclipped_gap = compute_unclipped_linear_gap("call", xi_grid, u_profile)

    # In far field (xi = 5.0), unclipped gap is 0 - (1 - 5) = +4.0 >> epsilon
    far_idx = np.argmin(np.abs(xi_grid - 5.0))
    assert unclipped_gap[far_idx] == pytest.approx(4.0)

    # Clipped gap would be u - max(1 - xi, 0) = 0 - 0 = 0 <= epsilon (FALSE CONTACT!)
    clipped_gap = u_profile - np.maximum(1.0 - xi_grid, 0.0)
    assert clipped_gap[far_idx] == 0.0  # Clipped gap falsely indicates contact!


# ==============================================================================
# 2. Synthetic Exact Quadratic Recovery
# ==============================================================================


def test_synthetic_exact_quadratic_recovery_put():
    """Verify E3 recovers exact boundary B and curvature kappa to machine precision on quadratic Put data."""
    B_exact = 1.15
    kappa_exact = 3.60
    xi_grid = np.linspace(0.0, 3.0, 601)  # h = 0.005

    # Continuation: xi < B, gap = 0.5 * kappa * (B - xi)^2
    # Exercise: xi >= B, gap = 0, u = xi - 1
    u_profile = np.zeros_like(xi_grid)
    for i, xi in enumerate(xi_grid):
        if xi >= B_exact:
            u_profile[i] = xi - 1.0
        else:
            gap_val = 0.5 * kappa_exact * ((B_exact - xi) ** 2)
            u_profile[i] = (xi - 1.0) + gap_val

    # Create mock result with tiny violation so epsilon = 1e-12
    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-13)
    b_res = estimate_exercise_boundary(
        spec=PutSpec(),
        stage_result=mock_res,
        r=0.05,
        sigma=0.30,
        t_h=0.9,
        fit_window_nodes=4,
    )

    # Assert E3 exact recovery to floating-point precision
    assert b_res.e3.is_valid
    assert b_res.e3.estimate is not None
    assert math.isclose(b_res.e3.estimate, B_exact, abs_tol=1e-12)

    # Assert fitted curvature 2 * m^2 matches kappa_exact
    assert b_res.e3_details is not None
    assert math.isclose(b_res.e3_details.fitted_curvature, kappa_exact, rel_tol=1e-12)

    # Assert regression RMSE is near zero
    assert b_res.e3_details.rmse < 1e-12

    # Assert E1 is the adjacent contact node and E2 is within the cell
    assert b_res.e1.is_valid
    assert b_res.e1.estimate is not None
    assert b_res.e1.estimate >= B_exact
    assert b_res.e2.is_valid


def test_synthetic_exact_quadratic_recovery_call():
    """Verify E3 recovers exact boundary B and curvature kappa to machine precision on quadratic Call data."""
    B_exact = 0.85
    kappa_exact = 3.80
    xi_grid = np.linspace(0.0, 3.0, 601)  # h = 0.005

    # Exercise: xi <= B, gap = 0, u = 1 - xi
    # Continuation: xi > B, gap = 0.5 * kappa * (xi - B)^2, u = (1 - xi) + gap
    u_profile = np.zeros_like(xi_grid)
    for i, xi in enumerate(xi_grid):
        if xi <= B_exact:
            u_profile[i] = 1.0 - xi
        else:
            gap_val = 0.5 * kappa_exact * ((xi - B_exact) ** 2)
            u_profile[i] = (1.0 - xi) + gap_val

    mock_res = make_mock_stage_result("call", xi_grid, u_profile, max_violation=1e-13)
    b_res = estimate_exercise_boundary(
        spec=CallSpec(),
        stage_result=mock_res,
        r=0.05,
        sigma=0.30,
        t_h=0.9,
        fit_window_nodes=4,
    )

    # Assert E3 exact recovery to floating-point precision
    assert b_res.e3.is_valid
    assert b_res.e3.estimate is not None
    assert math.isclose(b_res.e3.estimate, B_exact, abs_tol=1e-12)

    # Assert fitted curvature 2 * m^2 matches kappa_exact
    assert b_res.e3_details is not None
    assert math.isclose(b_res.e3_details.fitted_curvature, kappa_exact, rel_tol=1e-12)

    # Assert regression RMSE is near zero
    assert b_res.e3_details.rmse < 1e-12

    # Assert E1 is the adjacent contact node and E2 is within the cell
    assert b_res.e1.is_valid
    assert b_res.e1.estimate is not None
    assert b_res.e1.estimate <= B_exact
    assert b_res.e2.is_valid


# ==============================================================================
# 3. Negative & Robustness Tests
# ==============================================================================


def test_negative_wrong_fit_slope_sign():
    """Verify that E3 rejects regressions with the wrong fit-slope sign."""
    # Put expects m < 0. Provide an inverted gap profile where gap shrinks away from boundary.
    xi_grid = np.linspace(0.0, 2.0, 201)
    u_profile = np.zeros_like(xi_grid)
    # Right contact for Put
    for i, xi in enumerate(xi_grid):
        if xi >= 1.5:
            u_profile[i] = xi - 1.0
        else:
            # Inverted gap: larger gap at 1.4 than at 0.5 (wrong orientation!)
            u_profile[i] = (xi - 1.0) + 0.1 * (xi ** 2)

    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30, t_h=0.9)

    assert not b_res.e3.is_valid
    assert "Invalid fit slope for Put" in (b_res.e3.failure_reason or "")


def test_negative_insufficient_eligible_nodes():
    """Verify that E3 fails gracefully when fewer than min_fit_nodes are eligible."""
    xi_grid = np.linspace(0.0, 2.0, 201)
    # Put contact at xi >= 1.5, but continuation only has 1 node before dropping or flat
    u_profile = xi_grid - 1.0
    # Make node just before contact have gap > 10*epsilon, but all others <= 10*epsilon
    adj_idx = np.argmin(np.abs(xi_grid - 1.5)) - 1
    u_profile[adj_idx] += 1e-4

    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30, min_fit_nodes=3)

    assert not b_res.e3.is_valid
    assert "Insufficient eligible continuation nodes" in (b_res.e3.failure_reason or "")


def test_negative_nonfinite_inputs():
    """Verify that estimate_exercise_boundary rejects NaN or Inf inputs."""
    xi_grid = np.linspace(0.0, 2.0, 201)
    u_profile = xi_grid.copy()
    u_profile[10] = np.nan

    mock_res = make_mock_stage_result("put", xi_grid, u_profile)
    with pytest.raises(ValueError, match="non-finite"):
        estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30)


def test_negative_missing_connected_contact_region():
    """Verify that missing contact at the boundary causes clean rejection."""
    xi_grid = np.linspace(0.0, 2.0, 201)
    # Put: right boundary has large positive gap (no contact at all)
    u_profile = (xi_grid - 1.0) + 0.5  # gap = 0.5 everywhere >> epsilon

    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30)

    assert not b_res.e1.is_valid
    assert not b_res.is_usable
    assert "right boundary node" in (b_res.unusable_reason or "")


def test_resolution_ratio_screening_threshold():
    """Verify that resolution ratio < 100 flags the estimator result as unusable."""
    # Synthetic put with large epsilon so resolution_ratio < 100
    B_exact = 1.15
    kappa_exact = 3.60
    xi_grid = np.linspace(0.0, 3.0, 301)  # h = 0.01

    u_profile = np.zeros_like(xi_grid)
    for i, xi in enumerate(xi_grid):
        if xi >= B_exact:
            u_profile[i] = xi - 1.0
        else:
            u_profile[i] = (xi - 1.0) + 0.5 * kappa_exact * ((B_exact - xi) ** 2)

    # Set max_violation large so epsilon = 1e-4 -> resolution ratio = (0.5 * 3.6 * 0.01^2) / 1e-4 = 1.8 < 100
    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-5)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30, t_h=0.9)

    assert b_res.e3.is_valid  # Fit itself is algebraically valid
    assert not b_res.passes_resolution_threshold  # But fails resolution screening
    assert not b_res.is_usable
    assert "below screening threshold" in (b_res.unusable_reason or "")


def test_negative_out_of_domain_put_root():
    """Verify that a correctly signed fit extrapolating out-of-domain is rejected."""
    # Domain is [0, 2.0], but continuation data slopes toward root B = 3.5 > 2.0
    xi_grid = np.linspace(0.0, 2.0, 201)
    # Right contact at node N-1
    u_profile = xi_grid - 1.0
    # Create very gentle downward slope in sqrt(gap) pointing to B = 3.5
    for i in range(len(xi_grid) - 1):
        xi = xi_grid[i]
        # sqrt(gap) = -0.1 * xi + 0.35 -> root B = 3.5
        u_profile[i] = (xi - 1.0) + (-0.1 * xi + 0.35) ** 2

    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30)

    assert not b_res.e3.is_valid
    assert "outside computational domain" in (b_res.e3.failure_reason or "")


def test_negative_distant_call_root():
    """Verify that a correctly signed fit with a distant root is rejected by locality limit."""
    # Call domain [0, 2.0] with h = 0.01 (201 nodes).
    # Contact is at xi <= 0.20 (nodes 0..20). Adjacent continuation node is index 21 (xi = 0.21).
    xi_grid = np.linspace(0.0, 2.0, 201)
    u_profile = 1.0 - xi_grid
    # On continuation nodes xi >= 0.21:
    # Set sqrt(gap) = 1.0 * xi - 0.01 -> root B = 0.01.
    # 0.01 is globally admissible (0 < B <= 0.95) and on exercise side (0.01 < 0.21),
    # but distant from contact transition at xi = 0.20 (distance 0.19 > locality limit ~0.15).
    for i in range(21, len(xi_grid)):
        xi = xi_grid[i]
        val = 1.0 * xi - 0.01  # > 0 for xi >= 0.21
        u_profile[i] = (1.0 - xi) + (val ** 2)

    mock_res = make_mock_stage_result("call", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(CallSpec(), mock_res, r=0.05, sigma=0.30)

    assert not b_res.e3.is_valid
    assert "too distant from contact transition" in (b_res.e3.failure_reason or "")


def test_negative_mismatched_option_metadata():
    """Verify rejection when option spec does not match stage result metadata."""
    xi_grid = np.linspace(0.0, 2.0, 201)
    u_profile = xi_grid - 1.0
    mock_res = make_mock_stage_result("put", xi_grid, u_profile)
    with pytest.raises(ValueError, match="mismatch"):
        estimate_exercise_boundary(CallSpec(), mock_res, r=0.05, sigma=0.30)


def test_resolution_ratio_reproduces_formula():
    """Verify that resolution_ratio exactly reproduces 0.5 * theoretical_curvature * h^2 / epsilon."""
    B_exact = 1.15
    kappa_exact = 3.60
    xi_grid = np.linspace(0.0, 3.0, 601)  # h = 0.005
    u_profile = np.zeros_like(xi_grid)
    for i, xi in enumerate(xi_grid):
        if xi >= B_exact:
            u_profile[i] = xi - 1.0
        else:
            u_profile[i] = (xi - 1.0) + 0.5 * kappa_exact * ((B_exact - xi) ** 2)

    mock_res = make_mock_stage_result("put", xi_grid, u_profile, max_violation=1e-8)
    b_res = estimate_exercise_boundary(PutSpec(), mock_res, r=0.05, sigma=0.30, t_h=0.9)

    expected_ratio = 0.5 * b_res.theoretical_curvature * (b_res.dxi ** 2) / b_res.epsilon
    assert math.isclose(b_res.resolution_ratio, expected_ratio, rel_tol=1e-12)



# ==============================================================================
# 4. Actual PDE Simulation Boundary Estimation & Sensitivity Tests
# ==============================================================================


def test_actual_pde_boundary_estimation_put_and_call():
    """Run boundary estimation on actual PDE simulation data and verify physical consistency.

    Note: Exact synthetic recovery does not prove an order of accuracy on numerical PDE data.
    """
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    grid = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=400)

    # 1. Put Option
    put_stage = run_penalty_startup_stage(PutSpec(), model, grid, rho=1e9)
    put_res = estimate_exercise_boundary(PutSpec(), put_stage, r=0.05, sigma=0.30)

    assert put_res.e1.is_valid
    assert put_res.e2.is_valid
    assert put_res.e3.is_valid
    assert put_res.e3.estimate is not None
    # Put necessary bound B_p >= 1.0
    assert put_res.e3.estimate >= 1.0
    # Check that fit window sensitivity dictionary contains 3, 4, 5
    assert 3 in put_res.fit_window_sensitivity
    assert 4 in put_res.fit_window_sensitivity
    assert 5 in put_res.fit_window_sensitivity
    assert put_res.fit_window_sensitivity[4] == pytest.approx(put_res.e3.estimate)

    # 2. Call Option
    call_stage = run_penalty_startup_stage(CallSpec(), model, grid, rho=1e9)
    call_res = estimate_exercise_boundary(CallSpec(), call_stage, r=0.05, sigma=0.30)

    assert call_res.e1.is_valid
    assert call_res.e2.is_valid
    assert call_res.e3.is_valid
    assert call_res.e3.estimate is not None
    # Call necessary bound 0 < B_c <= 1 / (1 + r * t_h)
    call_bound = 1.0 / (1.0 + 0.05 * 0.9)
    assert 0.0 < call_res.e3.estimate <= call_bound
    # Check fit window sensitivity
    assert 3 in call_res.fit_window_sensitivity
    assert 4 in call_res.fit_window_sensitivity
    assert 5 in call_res.fit_window_sensitivity
    assert call_res.fit_window_sensitivity[4] == pytest.approx(call_res.e3.estimate)
