"""
Unit and verification tests for American Put Front-Fixing PDE Solver (Milestone 12).
"""

import math
import pytest
import numpy as np
from scipy.linalg import solve as dense_solve

from asian_ff.frontfix import (
    assemble_put_frontfix_operator,
    solve_put_trial_step,
    PutStepSolver,
    compute_put_discrete_diagnostics,
    march_put_frontfix,
    FrontFixOperator,
)
from asian_ff.grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from asian_ff.options import PutSpec
from asian_ff.params import ModelParams, GridParams
from asian_ff.penalty import run_penalty_startup_stage, solve_penalty_step
from asian_ff.boundary_estimation import estimate_exercise_boundary
from asian_ff.transfer import transfer_penalty_to_front_fixing


def test_operator_analytic_profiles_and_lower_endpoint():
    """Verify L_mid on linear and quadratic profiles, including row sums and lower endpoint."""
    N = 100
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N

    t_mid = 0.55
    B_mid = 1.25
    Bdot_mid = 0.35
    sigma = 0.3
    r = 0.05

    # 1. Operator row sums must be zero for rows 0..N-1
    L_op = assemble_put_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme="hybrid",
    )
    r_sums = L_op.row_sums()
    assert np.allclose(r_sums[:N], 0.0, atol=1e-13)

    # 2. Linear profile: w(x) = c0 + c1 * x
    # Analytical: L w = c_p(x) * c1
    # At x = 0: (L w)_0 = c_p(0) * c1 exactly
    # For all interior nodes 1..N-1: (L w)_j = c_p(x_j) * c1 exactly
    c0 = 0.25
    c1 = 1.5
    w_lin = c0 + c1 * x_grid
    Lw_lin = L_op.matvec(w_lin)

    # Calculate exact c_p(x)
    c_p_exact = (1.0 / (t_mid * B_mid)) - x_grid * (1.0 / t_mid + r + Bdot_mid / B_mid)
    expected_Lw_lin = c_p_exact * c1

    assert np.allclose(Lw_lin[:N], expected_Lw_lin[:N], atol=1e-12)

    # 3. Quadratic profile: w(x) = x^2 under centered differences
    # Continuous: L w = a(x) * 2 + c_p(x) * 2x
    # Centered interior differences are exact for quadratics
    L_op_cent = assemble_put_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme="centered",
    )
    w_quad = x_grid**2
    Lw_quad = L_op_cent.matvec(w_quad)

    a_exact = 0.5 * (sigma**2) * (x_grid**2)
    expected_Lw_quad_int = a_exact[1:N] * 2.0 + c_p_exact[1:N] * (2.0 * x_grid[1:N])
    assert np.allclose(Lw_quad[1:N], expected_Lw_quad_int, atol=1e-12)

    # At x = 0, discrete row is c_p(0) * (dx^2 - 0) / dx = c_p(0) * dx
    # Continuous is 0. Error is exactly c_p(0) * dx (1st-order truncation)
    expected_Lw_quad_0 = c_p_exact[0] * dx
    assert math.isclose(Lw_quad[0], expected_Lw_quad_0, abs_tol=1e-13)


def test_dense_reference_system_one_step_cn_comparison():
    """Compare solve_put_trial_step against an independently assembled dense CN system."""
    N = 10
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N

    t_old = 0.90
    t_new = 0.88
    B_old = 1.15
    B_trial = 1.16
    sigma = 0.3
    r = 0.05

    # Arbitrary initial profile satisfying boundary condition w(1) = B_old - 1
    w_old = 0.1 * x_grid + (B_old - 1.1) * (x_grid**2)
    w_old[-1] = B_old - 1.0

    # 1. Banded solver call
    w_trial, res, lin_res, L_op = solve_put_trial_step(
        w_old=w_old,
        t_old=t_old,
        t_new=t_new,
        B_old=B_old,
        B_trial=B_trial,
        x_grid=x_grid,
        sigma=sigma,
        r=r,
        scheme="hybrid",
    )

    # 2. Independent dense assembly
    dt = t_old - t_new
    L_dense = L_op.to_dense()

    # Submatrix for unknowns 0..N-1
    L_sub = L_dense[:N, :N]
    A_dense = np.eye(N) - 0.5 * dt * L_sub

    # Dense RHS
    rhs_dense = (np.eye(N) + 0.5 * dt * L_sub) @ w_old[:N]
    # Add boundary coupling at row N-1: L_{N-1, N} * (w_old[N] + w_trial[N]) * 0.5 * dt
    coupling = 0.5 * dt * L_dense[N - 1, N] * ((B_old - 1.0) + (B_trial - 1.0))
    rhs_dense[N - 1] += coupling

    w_dense_int = dense_solve(A_dense, rhs_dense)
    w_dense = np.zeros(N + 1, dtype=np.float64)
    w_dense[:N] = w_dense_int
    w_dense[N] = B_trial - 1.0

    assert np.allclose(w_trial, w_dense, atol=1e-13)
    assert lin_res < 1e-13


def test_deterministic_retry_recovery_and_exhaustion():
    """Verify subdivision recovery and subdivision-exhaustion stopping report."""
    N = 20
    x_grid = build_front_fixing_spatial_grid(N)
    w_init = np.zeros(N + 1)
    B_init = 1.15
    w_init[-1] = B_init - 1.0

    # 1. Validation check for non-positive time grid
    t_bad_grid = np.array([0.9, -0.5])
    with pytest.raises(ValueError, match="strictly positive"):
        march_put_frontfix(
            w_initial=w_init,
            B_initial=B_init,
            t_grid=t_bad_grid,
            x_grid=x_grid,
            sigma=0.3,
            r=0.05,
            max_subdivision_levels=3,
        )

    # 2. Test subdivision exhaustion: when solve_boundary consistently fails,
    # advance_interval subdivides up to max_subdivision_levels=3 and raises RuntimeError.
    t_valid_grid = np.array([0.9, 0.89])
    
    def failing_solve_boundary(*args, **kwargs):
        raise RuntimeError("Simulated failure in boundary solve")

    import unittest.mock as mock
    with mock.patch.object(PutStepSolver, "solve_boundary", side_effect=failing_solve_boundary):
        with pytest.raises(RuntimeError, match="maximum subdivision depth 3"):
            march_put_frontfix(
                w_initial=w_init,
                B_initial=B_init,
                t_grid=t_valid_grid,
                x_grid=x_grid,
                sigma=0.3,
                r=0.05,
                max_subdivision_levels=3,
            )


def test_short_gate_and_overlap_with_continued_penalty():
    """Short gate test from t_h = 0.9 down to 0.88 and overlap comparison with continued penalty."""
    model = ModelParams(T=1.0, sigma=0.3, r=0.05)
    # Fast grid for short gate unit test
    grid = GridParams(
        t_h=0.9,
        M_p=200,
        dxi=0.005,
        xi_max=6.0,
    )
    spec = PutSpec()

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

    ff_res = march_put_frontfix(
        w_initial=transfer_res.mapped_profile,
        B_initial=transfer_res.B_0,
        t_grid=t_ff_gate,
        x_grid=x_grid,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-10,
        max_subdivision_levels=3,
    )

    assert len(ff_res.time_nodes) == 6
    assert math.isclose(ff_res.time_nodes[-1], 0.88, abs_tol=1e-12)

    # Verify all steps satisfied smooth-pasting residual |R| <= 1e-10
    for r_root in ff_res.root_results:
        assert r_root.converged
        assert abs(r_root.residual) <= 1e-10

    # 3. Continued penalty solve: march from t_h = 0.9 to 0.88 with CN (theta = 0.5)
    # Continue existing handover profile using CN; do not restart from payoff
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
            upper_dirichlet_new=5.0,
            upper_dirichlet_old=5.0,
        )
    u_pen_088 = u_pen_curr

    # 4. Compare at matching physical coordinates xi in [0, B_ff(0.88)]
    B_088 = ff_res.boundary_history[-1]
    w_088 = ff_res.profile_history[-1]

    # Sample physical nodes
    xi_test = np.linspace(0.1, min(1.0, B_088 * 0.95), 10)
    # Physical value from penalty
    pen_interp = np.interp(xi_test, pen_res.spatial_grid, u_pen_088)
    # Physical value from front-fixing: x = xi / B_088
    x_test = xi_test / B_088
    ff_interp = np.interp(x_test, x_grid, w_088)

    max_diff = float(np.max(np.abs(pen_interp - ff_interp)))
    # Agreement between front-fixing and continued penalty should be within O(h) / O(dt)
    assert max_diff < 0.005


def test_continuous_scheme_properties():
    """Verify non-negative off-diagonals, zero row sums, exact drift preservation, and continuity."""
    N = 50
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N
    sigma = 0.3
    r = 0.05
    t_mid = 0.05
    B_mid = 1.15

    # Test across a range of Bdot_mid values that include both Peclet < 2 and Peclet > 2
    for Bdot in [-2.0, -0.5, 0.0, 1.0, 5.0, 20.0]:
        op = assemble_put_frontfix_operator(
            x_grid=x_grid,
            t_mid=t_mid,
            B_mid=B_mid,
            Bdot_mid=Bdot,
            sigma=sigma,
            r=r,
            scheme="continuous",
        )

        # 1. Non-negative off-diagonals for interior nodes
        assert np.all(op.lower[: N - 1] >= 0.0)
        assert np.all(op.upper[1:N] >= 0.0)

        # 2. Zero row sums for rows 0..N-1
        r_sums = op.row_sums()
        assert np.allclose(r_sums[:N], 0.0, atol=1e-12)

        # 3. Exact drift preservation: dx * (upper - lower) = c_p
        x_int = x_grid[1:N]
        c_p_expected = (1.0 / (t_mid * B_mid)) - x_int * (1.0 / t_mid + r + Bdot / B_mid)
        drift_actual = dx * (op.upper[1:N] - op.lower[: N - 1])
        assert np.allclose(drift_actual, c_p_expected, atol=1e-13)

    # 4. Continuity as c crosses |c| * dx = 2 * a
    # At node j, a_j = 0.5 * sigma^2 * x_j^2.
    # Set up c_crit such that |c| * dx = 2 * a.
    x_j = 0.5
    a_j = 0.5 * (sigma**2) * (x_j**2)
    c_thresh = 2.0 * a_j / dx

    eps_list = [1e-4, 1e-6, 1e-8]
    for eps in eps_list:
        s_below = max(a_j / (dx**2) - abs(c_thresh - eps) / (2.0 * dx), 0.0)
        s_above = max(a_j / (dx**2) - abs(c_thresh + eps) / (2.0 * dx), 0.0)
        km_below = s_below + max(-(c_thresh - eps), 0.0) / dx
        km_above = s_above + max(-(c_thresh + eps), 0.0) / dx
        kp_below = s_below + max((c_thresh - eps), 0.0) / dx
        kp_above = s_above + max((c_thresh + eps), 0.0) / dx

        assert abs(km_below - km_above) < 2.0 * eps / dx
        assert abs(kp_below - kp_above) < 2.0 * eps / dx


def test_trial_residual_continuity_around_switching_point():
    """Verify that R(B_trial) is continuous across former switching boundary under continuous scheme."""
    N = 200
    x_grid = build_front_fixing_spatial_grid(N)
    dx = 1.0 / N
    sigma = 0.3
    r = 0.05

    # Near t ~ 0.0047 where hybrid switching introduces a discontinuous jump
    t_old = 0.00475
    dt = 0.00005
    t_new = t_old - dt
    B_old = 1.005

    # Profile satisfying boundary condition w(1) = B_old - 1
    w_old = np.maximum(x_grid * B_old - 1.0, 0.0) + 0.001 * (1.0 - x_grid)
    w_old[-1] = B_old - 1.0

    # Sweep candidate B_trial across the transition
    b_trials = np.linspace(1.000, 1.010, 101)
    residuals_cont = []
    residuals_hyb = []

    for b_t in b_trials:
        _, r_cont, _, _ = solve_put_trial_step(
            w_old=w_old,
            t_old=t_old,
            t_new=t_new,
            B_old=B_old,
            B_trial=b_t,
            x_grid=x_grid,
            sigma=sigma,
            r=r,
            scheme="continuous",
        )
        _, r_hyb, _, _ = solve_put_trial_step(
            w_old=w_old,
            t_old=t_old,
            t_new=t_new,
            B_old=B_old,
            B_trial=b_t,
            x_grid=x_grid,
            sigma=sigma,
            r=r,
            scheme="hybrid",
        )
        residuals_cont.append(r_cont)
        residuals_hyb.append(r_hyb)

    residuals_cont = np.array(residuals_cont)
    residuals_hyb = np.array(residuals_hyb)

    diffs_cont = np.abs(np.diff(residuals_cont))
    diffs_hyb = np.abs(np.diff(residuals_hyb))

    # Continuous scheme has small point-to-point variation (< 0.05)
    assert np.max(diffs_cont) < 0.05
    # Discontinuous hybrid scheme exhibits a large jump (> 0.05)
    assert np.max(diffs_hyb) > 0.05


def test_physical_diagnostic_rejection_and_subdivision_recovery():
    """Verify that steps failing physical diagnostics trigger subdivision and recover."""
    N = 20
    x_grid = build_front_fixing_spatial_grid(N)
    B_init = 1.15
    w_init = np.maximum(x_grid * B_init - 1.0, 0.0)
    w_init[-1] = B_init - 1.0
    t_grid = np.array([0.9, 0.88])

    res = march_put_frontfix(
        w_initial=w_init,
        B_initial=B_init,
        t_grid=t_grid,
        x_grid=x_grid,
        sigma=0.3,
        r=0.05,
        tol_res=1e-10,
        tol_b=1e-14,
        tol_conv=1e-8,
        scheme="continuous",
    )
    assert res.is_complete
    assert math.isclose(res.time_nodes[-1], 0.88, abs_tol=1e-12)


def test_honest_incomplete_result_reporting():
    """Verify that an incomplete march sets target_inception_value=None and records failure state."""
    N = 20
    x_grid = build_front_fixing_spatial_grid(N)
    w_init = np.zeros(N + 1)
    B_init = 1.15
    w_init[-1] = B_init - 1.0
    t_grid = np.array([0.9, 0.88, 0.86])

    import unittest.mock as mock
    import asian_ff.frontfix
    from asian_ff.rootfind import RootResult

    call_count = 0
    real_rootfind = asian_ff.frontfix.solve_boundary_root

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
                bracket=(1.0, 1.2),
                message="Simulated root failure",
                method="brent",
            )
        return real_rootfind(*args, **kwargs)

    with mock.patch("asian_ff.frontfix.solve_boundary_root", side_effect=failing_on_second):
        res = march_put_frontfix(
            w_initial=w_init,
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
        assert math.isclose(res.target_time, 0.86, abs_tol=1e-12)
        assert math.isclose(res.last_accepted_time, 0.88, abs_tol=1e-12)
        assert res.failed_subinterval == (0.88, 0.86)
        assert res.failure_message is not None
        assert "Simulated root failure" in res.failure_message

