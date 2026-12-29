"""
Unit and verification tests for American Call Front-Fixing PDE Solver (Milestone 13).

Covers:
  1. Call coefficient formulas: (sigma^2 + r)*x term and positive boundary-speed sign.
  2. Continuous-stencil positivity, zero row sums, and exact drift preservation.
  3. Exact lower Dirichlet treatment (v(0) = 0) and both upper time-level contributions.
  4. One-step Crank-Nicolson solve comparison against an independent dense reference system.
  5. Bounded Call root searches, including upper bound enforcement B <= 1 / (1 + r * t_new).
  6. Step-by-step physical diagnostic rejection and subdivision recovery.
  7. Retry exhaustion and honest incomplete-result reporting (target_inception_value is None).
  8. Short gate overlap comparison against continued call penalty solution.
"""

import math
import unittest.mock as mock
import pytest
import numpy as np
from scipy.linalg import solve as dense_solve

import asian_ff.call_frontfix as cff
from asian_ff.call_frontfix import (
    CallFrontFixOperator,
    CallStepDiagnostics,
    CallFrontFixResult,
    assemble_call_frontfix_operator,
    solve_call_trial_step,
    CallStepSolver,
    compute_call_discrete_diagnostics,
    march_call_frontfix,
)
from asian_ff.grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from asian_ff.options import CallSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import run_penalty_startup_stage, solve_penalty_step
from asian_ff.boundary_estimation import estimate_exercise_boundary
from asian_ff.transfer import transfer_penalty_to_front_fixing
from asian_ff.rootfind import RootResult, solve_boundary_root


def test_call_coefficient_formulas_and_boundary_speed_sign():
    """Verify Call convection coefficient formulas: (sigma^2 + r)*x and boundary speed sign."""
    N = 10
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N
    t_mid = 0.5
    B_mid = 0.8
    sigma = 0.3
    r = 0.05

    # Case 1: Positive boundary speed Bdot_mid > 0 (B_old > B_trial)
    Bdot_pos = 0.5
    op_pos = assemble_call_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_pos,
        sigma=sigma,
        r=r,
        scheme="centered",
    )

    # Analytic c_c(x)
    x_int = x_grid[1:N]
    expected_c_pos = (
        (sigma**2 + r) * x_int
        + (x_int - (x_int**2) / B_mid) / t_mid
        + x_int * (Bdot_pos / B_mid)
    )
    # Drift from operator
    drift_pos = dx * (op_pos.upper - op_pos.lower)
    assert np.allclose(drift_pos, expected_c_pos, atol=1e-13)

    # Case 2: Negative boundary speed Bdot_mid < 0 (B_old < B_trial)
    Bdot_neg = -0.5
    op_neg = assemble_call_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_neg,
        sigma=sigma,
        r=r,
        scheme="centered",
    )
    expected_c_neg = (
        (sigma**2 + r) * x_int
        + (x_int - (x_int**2) / B_mid) / t_mid
        + x_int * (Bdot_neg / B_mid)
    )
    drift_neg = dx * (op_neg.upper - op_neg.lower)
    assert np.allclose(drift_neg, expected_c_neg, atol=1e-13)

    # Verify that positive Bdot adds positive drift: c_pos > c_neg everywhere on interior
    speed_contribution = drift_pos - drift_neg
    expected_speed_diff = x_int * ((Bdot_pos - Bdot_neg) / B_mid)
    assert np.allclose(speed_contribution, expected_speed_diff, atol=1e-13)
    assert np.all(speed_contribution > 0.0)

    # Case 3: Verify (sigma^2 + r)*x term specifically
    # Comparing sigma1 = 0.3 vs sigma2 = 0.4
    sigma2 = 0.4
    op_sigma2 = assemble_call_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_pos,
        sigma=sigma2,
        r=r,
        scheme="centered",
    )
    drift_sigma2 = dx * (op_sigma2.upper - op_sigma2.lower)
    expected_sigma_diff = (sigma2**2 - sigma**2) * x_int
    assert np.allclose(drift_sigma2 - drift_pos, expected_sigma_diff, atol=1e-13)


def test_call_continuous_stencil_properties():
    """Verify non-negative off-diagonals, zero row sums, exact drift preservation, and continuity."""
    N = 50
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N
    sigma = 0.3
    r = 0.05
    t_mid = 0.05
    B_mid = 0.75

    for Bdot in [-5.0, -1.0, 0.0, 1.0, 5.0, 20.0]:
        op = assemble_call_frontfix_operator(
            x_grid=x_grid,
            t_mid=t_mid,
            B_mid=B_mid,
            Bdot_mid=Bdot,
            sigma=sigma,
            r=r,
            scheme="continuous",
        )

        # 1. Non-negative off-diagonals
        assert np.all(op.lower >= 0.0)
        assert np.all(op.upper >= 0.0)

        # 2. Zero row sums on interior rows
        r_sums = op.row_sums()
        assert np.allclose(r_sums[1:N], 0.0, atol=1e-12)

        # 3. Exact drift preservation
        x_int = x_grid[1:N]
        c_expected = (
            (sigma**2 + r) * x_int
            + (x_int - (x_int**2) / B_mid) / t_mid
            + x_int * (Bdot / B_mid)
        )
        drift_actual = dx * (op.upper - op.lower)
        assert np.allclose(drift_actual, c_expected, atol=1e-13)


def test_call_endpoint_conditions_and_both_time_level_contributions():
    """Compare solve_call_trial_step against an independently constructed dense CN system."""
    N = 10
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N

    t_old = 0.90
    t_new = 0.88
    dt = t_old - t_new
    B_old = 0.85
    B_trial = 0.86

    sigma = 0.3
    r = 0.05

    # Arbitrary initial profile satisfying boundary conditions v(0) = 0 and v(1) = 1 - B_old
    v_old = 0.1 * x_grid + (1.0 - B_old - 0.1) * (x_grid**2)
    v_old[0] = 0.0
    v_old[-1] = 1.0 - B_old

    # 1. Banded call trial solve
    v_trial, res, lin_res, L_op = solve_call_trial_step(
        v_old=v_old,
        t_old=t_old,
        t_new=t_new,
        B_old=B_old,
        B_trial=B_trial,
        x_grid=x_grid,
        sigma=sigma,
        r=r,
        scheme="continuous",
    )

    # 2. Independent dense assembly for interior unknowns i = 0..N-2 (nodes j = 1..N-1)
    M_int = N - 1
    A_dense = np.zeros((M_int, M_int), dtype=np.float64)
    A_main = 1.0 - 0.5 * dt * L_op.main[1:N]
    A_lower = -0.5 * dt * L_op.lower[1:]
    A_upper = -0.5 * dt * L_op.upper[:-1]
    np.fill_diagonal(A_dense, A_main)
    np.fill_diagonal(A_dense[1:, :-1], A_lower)
    np.fill_diagonal(A_dense[:-1, 1:], A_upper)

    rhs_dense = np.zeros(M_int, dtype=np.float64)
    # Row i = 0 (node j = 1): lower neighbor node 0 has v(0) = 0 exactly
    rhs_dense[0] = (1.0 + 0.5 * dt * L_op.main[1]) * v_old[1] + (0.5 * dt * L_op.upper[0]) * v_old[2]
    # Interior rows i = 1..M_int-2 (nodes j = 2..N-2)
    for i in range(1, M_int - 1):
        j = i + 1
        rhs_dense[i] = (
            (0.5 * dt * L_op.lower[i]) * v_old[j - 1]
            + (1.0 + 0.5 * dt * L_op.main[j]) * v_old[j]
            + (0.5 * dt * L_op.upper[i]) * v_old[j + 1]
        )
    # Row i = M_int-1 (node j = N-1): both upper time levels (1 - B_old) and (1 - B_trial)
    g_old = 1.0 - B_old
    g_new = 1.0 - B_trial
    rhs_dense[M_int - 1] = (
        (0.5 * dt * L_op.lower[M_int - 1]) * v_old[M_int - 1]
        + (1.0 + 0.5 * dt * L_op.main[M_int]) * v_old[M_int]
        + 0.5 * dt * L_op.upper[M_int - 1] * (g_old + g_new)
    )

    v_dense_int = dense_solve(A_dense, rhs_dense)
    v_dense = np.zeros(N + 1, dtype=np.float64)
    v_dense[0] = 0.0
    v_dense[1:N] = v_dense_int
    v_dense[N] = g_new

    assert np.allclose(v_trial, v_dense, atol=1e-14)
    assert lin_res < 1e-14
    assert v_trial[0] == 0.0
    assert math.isclose(v_trial[-1], 1.0 - B_trial, abs_tol=1e-14)


def test_call_bounded_root_search_and_upper_bound():
    """Verify that Call boundary search enforces 0 < B_trial <= 1 / (1 + r * t_new)."""
    t_new = 0.5
    r = 0.05
    B_max = 1.0 / (1.0 + r * t_new)
    B_floor = 1e-6

    # Test that solve_boundary_root respects upper bound B_max
    # Function that is negative on [0, B_max] and only has root above B_max
    def func_root_above(b):
        return b - (B_max + 0.05)

    res = solve_boundary_root(
        func=func_root_above,
        B_guess=0.8,
        B_min=B_floor,
        B_max_init=B_max,
        B_max_hard=B_max,
        tol_res=1e-10,
        tol_b=1e-14,
    )
    # Must not find root because true root lies strictly above B_max
    assert not res.converged
    # Search must never have evaluated above B_max
    assert res.bracket[1] <= B_max + 1e-14

    # Function with valid interior root in (B_floor, B_max)
    true_root = 0.85
    assert true_root < B_max
    def func_valid(b):
        return b - true_root

    res_valid = solve_boundary_root(
        func=func_valid,
        B_guess=0.80,
        B_min=B_floor,
        B_max_init=B_max,
        B_max_hard=B_max,
        tol_res=1e-10,
        tol_b=1e-14,
    )
    assert res_valid.converged
    assert math.isclose(res_valid.root, true_root, abs_tol=1e-10)


def test_call_physical_diagnostic_rejection_and_subdivision_recovery():
    """Verify that steps failing physical diagnostics trigger subdivision, recover,
    and never accept the rejected candidate profiles into the returned trajectory.
    """
    N = 20
    x_grid = build_front_fixing_spatial_grid(N)
    B_init = 0.85
    # Profile satisfying v(0) = 0 and v(1) = 1 - B_init
    v_init = (1.0 - B_init) * (x_grid**2)
    v_init[0] = 0.0
    v_init[-1] = 1.0 - B_init
    t_grid = np.array([0.90, 0.88])

    # Intercept solve_call_trial_step: on the coarse step dt = 0.02, introduce
    # a controlled interior perturbation that violates discrete physical convexity (> 1e-8).
    # On the subsequent subdivided steps (dt = 0.01), solve cleanly without perturbation.
    real_solve = cff.solve_call_trial_step
    coarse_rejected_profile = None

    def controlled_solve(v_old, t_old, t_new, *args, **kwargs):
        v_trial, res, lin_res, L_mid = real_solve(v_old, t_old, t_new, *args, **kwargs)
        if math.isclose(t_old - t_new, 0.02, abs_tol=1e-8):
            nonlocal coarse_rejected_profile
            v_bad = v_trial.copy()
            # Perturb interior node 15 to produce a discrete convexity violation (> 1e-8)
            v_bad[15] += 0.01
            coarse_rejected_profile = v_bad.copy()
            return v_bad, res, lin_res, L_mid
        return v_trial, res, lin_res, L_mid

    with mock.patch("asian_ff.call_frontfix.solve_call_trial_step", side_effect=controlled_solve):
        res = march_call_frontfix(
            v_initial=v_init,
            B_initial=B_init,
            t_grid=t_grid,
            x_grid=x_grid,
            sigma=0.3,
            r=0.05,
            tol_res=1e-10,
            tol_b=1e-14,
            tol_conv=1e-8,
            max_subdivision_levels=3,
            scheme="continuous",
        )

    # 1. Successful recovery through recursive subdivision
    assert res.is_complete
    assert math.isclose(res.time_nodes[-1], 0.88, abs_tol=1e-12)
    assert res.num_retries >= 1
    assert res.num_subdivisions >= 1
    assert coarse_rejected_profile is not None

    # 2. Subdivided intermediate time node 0.89 must be present in trajectory
    assert any(math.isclose(t, 0.89, abs_tol=1e-8) for t in res.time_nodes)

    # 3. CRITICAL: The rejected profile must NOT be accepted anywhere in returned profile_history
    for p in res.profile_history:
        assert not np.array_equal(p, coarse_rejected_profile)

    # 4. All accepted profiles in history must satisfy all physical diagnostics within tolerances
    for idx, p in enumerate(res.profile_history):
        diag = compute_call_discrete_diagnostics(
            v=p,
            x_grid=x_grid,
            B=res.boundary_history[idx],
            t=res.time_nodes[idx],
            sigma=0.3,
            r=0.05,
        )
        assert diag.convexity_violation <= 1e-8
        assert diag.obstacle_violation <= 1e-8
        assert diag.nonnegativity_violation <= 1e-8
        assert diag.slope_lower_violation <= 1e-8
        assert diag.slope_upper_violation <= 1e-8


def test_call_retry_exhaustion_and_honest_incomplete_reporting():
    """Verify that an incomplete Call march sets target_inception_value=None and records failure state."""
    N = 20
    x_grid = build_front_fixing_spatial_grid(N)
    B_init = 0.85
    v_init = (1.0 - B_init) * x_grid
    v_init[0] = 0.0
    v_init[-1] = 1.0 - B_init
    t_grid = np.array([0.9, 0.88, 0.86])

    call_count = 0
    real_rootfind = cff.solve_boundary_root

    def failing_on_second(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count > 1:
            return RootResult(
                root=B_init,
                residual=0.5,
                converged=False,
                n_iter=5,
                n_eval=5,
                bracket=(0.1, 0.9),
                message="Simulated root failure for call",
                method="brent",
            )
        return real_rootfind(*args, **kwargs)

    with mock.patch("asian_ff.call_frontfix.solve_boundary_root", side_effect=failing_on_second):
        res = march_call_frontfix(
            v_initial=v_init,
            B_initial=B_init,
            t_grid=t_grid,
            x_grid=x_grid,
            sigma=0.3,
            r=0.05,
            catch_failure=True,
            max_subdivision_levels=1,
            scheme="continuous",
        )

        assert not res.is_complete
        assert res.target_inception_value is None
        assert res.near_inception_value is None
        assert math.isclose(res.target_time, 0.86, abs_tol=1e-12)
        assert math.isclose(res.last_accepted_time, 0.88, abs_tol=1e-12)
        assert res.failed_subinterval == (0.88, 0.86)
        assert res.failure_message is not None
        assert "Simulated root failure" in res.failure_message


def test_call_short_gate_and_overlap_with_continued_penalty():
    """Short gate test for Call from t_h = 0.9 down to 0.88 and overlap with continued penalty."""
    model = ModelParams(T=1.0, sigma=0.3, r=0.05)
    grid = GridParams(
        t_h=0.9,
        M_p=200,
        dxi=0.005,
        xi_max=6.0,
    )
    spec = CallSpec()

    # 1. Run penalty to t_h = 0.9
    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid)
    b_res = estimate_exercise_boundary(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        t_h=grid.t_h,
        resolution_threshold=50.0,
    )
    assert b_res.is_usable

    transfer_res = transfer_penalty_to_front_fixing(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        boundary_result=b_res,
        t_h=grid.t_h,
        N_front=100,
    )
    assert transfer_res.is_valid

    # 2. Front-fixing march: t_h = 0.9 down to 0.88 with 5 CN steps
    t_ff_gate = np.linspace(0.9, 0.88, 6, dtype=np.float64)
    x_grid = build_front_fixing_spatial_grid(100)

    ff_res = march_call_frontfix(
        v_initial=transfer_res.mapped_profile,
        B_initial=transfer_res.B_0,
        t_grid=t_ff_gate,
        x_grid=x_grid,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-14,
        max_subdivision_levels=3,
        scheme="continuous",
    )

    assert len(ff_res.time_nodes) == 6
    assert math.isclose(ff_res.time_nodes[-1], 0.88, abs_tol=1e-12)

    for r_root in ff_res.root_results:
        assert r_root.converged
        assert abs(r_root.residual) <= 1e-10

    # 3. Continued penalty solve: march from t_h = 0.9 to 0.88 with CN (theta = 0.5)
    payoff_pen = spec.payoff(pen_res.spatial_grid)
    u_pen_curr = pen_res.handover_profile.copy()
    t_pen_steps = np.linspace(0.9, 0.88, 21, dtype=np.float64)
    for i in range(len(t_pen_steps) - 1):
        t_s = t_pen_steps[i]
        t_e = t_pen_steps[i + 1]
        u_pen_curr, _, _, _, _, _ = solve_penalty_step(
            u_old=u_pen_curr,
            t_old=t_s,
            t_new=t_e,
            xi_grid=pen_res.spatial_grid,
            payoff_grid=payoff_pen,
            theta=0.5,
            t_eval=0.5 * (t_s + t_e),
            rho=1e8,
            sigma=model.sigma,
            r=model.r,
            upper_dirichlet_new=0.0,
            upper_dirichlet_old=0.0,
        )
    u_pen_088 = u_pen_curr

    # 4. Compare at matching physical coordinates xi in [B_c(0.88), 3.0]
    B_088 = ff_res.boundary_history[-1]
    v_088 = ff_res.profile_history[-1]

    xi_test = np.linspace(B_088 * 1.02, 2.5, 15)
    pen_interp = np.interp(xi_test, pen_res.spatial_grid, u_pen_088)

    # In Call reciprocal coordinate: x = B_088 / xi
    x_test = B_088 / xi_test
    ff_interp = np.interp(x_test, x_grid, v_088)

    diff = np.abs(pen_interp - ff_interp)
    max_diff = float(np.max(diff))
    assert max_diff < 0.005


def test_call_minimum_grid_n2_dense_cn_comparison():
    """Verify minimum grid size N=2 (single interior node) against an independent dense CN solve."""
    N = 2
    x_grid = build_front_fixing_spatial_grid(N)  # [0.0, 0.5, 1.0]
    t_old, t_new = 0.50, 0.45
    dt = t_old - t_new
    B_old, B_trial = 0.85, 0.84
    sigma, r = 0.3, 0.05
    v_old = np.array([0.0, 0.06, 1.0 - B_old], dtype=np.float64)

    # 1. Independent dense CN assembly for single interior node j = 1:
    # v(0) = 0 at both time levels.
    # v(1) = g_old = 1 - B_old at t_old; v(1) = g_new = 1 - B_trial at t_new.
    t_mid = 0.5 * (t_old + t_new)
    B_mid = 0.5 * (B_old + B_trial)
    Bdot_mid = (B_old - B_trial) / dt
    g_old = 1.0 - B_old
    g_new = 1.0 - B_trial

    L_mid = assemble_call_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme="continuous",
    )

    # (I - dt/2 * L_mid) v_new = (I + dt/2 * L_mid) v_old + boundary terms
    # For single node 1:
    # (1 - 0.5*dt*k_main)*v1_new = (1 + 0.5*dt*k_main)*v1_old + 0.5*dt*k_upper*(g_old + g_new)
    lhs_scalar = 1.0 - 0.5 * dt * L_mid.main[1]
    rhs_scalar = (1.0 + 0.5 * dt * L_mid.main[1]) * v_old[1] + 0.5 * dt * L_mid.upper[0] * (g_old + g_new)
    v1_expected = rhs_scalar / lhs_scalar

    # 2. Call solver on N = 2
    v_trial, res, lin_res, _ = solve_call_trial_step(
        v_old=v_old,
        t_old=t_old,
        t_new=t_new,
        B_old=B_old,
        B_trial=B_trial,
        x_grid=x_grid,
        sigma=sigma,
        r=r,
        scheme="continuous",
    )

    assert math.isclose(v_trial[0], 0.0, abs_tol=1e-15)
    assert math.isclose(v_trial[1], v1_expected, abs_tol=1e-14)
    assert math.isclose(v_trial[2], g_new, abs_tol=1e-15)
    assert lin_res < 1e-14

    # 3. Verify discrete diagnostics handle N=2 without error
    diag = compute_call_discrete_diagnostics(
        v=v_trial,
        x_grid=x_grid,
        B=B_trial,
        t=t_new,
        sigma=sigma,
        r=r,
    )
    assert diag.obstacle_violation >= 0.0
    assert diag.nonnegativity_violation >= 0.0
    assert diag.convexity_violation == 0.0  # with only 1 slope interval, no curvature violation exists


def test_call_undersized_grid_rejection():
    """Verify that undersized grids (N < 2, e.g. N = 1) are rejected consistently across call APIs."""
    x_grid_1 = np.array([0.0, 1.0], dtype=np.float64)  # N = 1, no interior nodes
    v_old_1 = np.array([0.0, 0.15], dtype=np.float64)

    # 1. Operator assembly
    with pytest.raises(ValueError, match="at least 3 nodes"):
        assemble_call_frontfix_operator(
            x_grid=x_grid_1,
            t_mid=0.5,
            B_mid=0.85,
            Bdot_mid=0.0,
            sigma=0.3,
            r=0.05,
        )

    # 2. Trial step solve
    with pytest.raises(ValueError, match="at least N >= 2"):
        solve_call_trial_step(
            v_old=v_old_1,
            t_old=0.5,
            t_new=0.4,
            B_old=0.85,
            B_trial=0.84,
            x_grid=x_grid_1,
            sigma=0.3,
            r=0.05,
        )

    # 3. Discrete diagnostics
    with pytest.raises(ValueError, match="at least N >= 2"):
        compute_call_discrete_diagnostics(
            v=v_old_1,
            x_grid=x_grid_1,
            B=0.85,
            t=0.5,
            sigma=0.3,
            r=0.05,
        )

    # 4. Marcher
    with pytest.raises(ValueError, match="at least N >= 2"):
        march_call_frontfix(
            v_initial=v_old_1,
            B_initial=0.85,
            t_grid=np.array([0.5, 0.4]),
            x_grid=x_grid_1,
            sigma=0.3,
            r=0.05,
        )
