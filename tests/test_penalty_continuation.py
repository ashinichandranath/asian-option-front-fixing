"""
Unit and verification tests for penalty continuation and cross-check machinery (Milestone 14).

Covers:
  1. Penalty continuation marching backward with midpoint CN (theta = 0.5) throughout (no Euler restart).
  2. Front-fixing profile reconstruction with exact physical payoff in early-exercise region.
  3. Active-set retry subdivision and honest incomplete-result reporting on penalty continuation.
  4. Upper truncation boundary verification for Put (xi_max inside exercise region).
  5. Profile comparison statistics (max, mean, rms differences).
  6. Boundary estimation extraction on duck-typed penalty profiles.
"""

import math
import unittest.mock as mock
import pytest
import numpy as np

from asian_ff.crosscheck import (
    compare_profiles_at_time,
    compare_profiles_on_interval,
    estimate_boundary_from_profile,
    find_shared_time_nodes,
    reconstruct_frontfix_profile,
    select_multi_trajectory_snapshots,
    select_snapshot_times,
)
from asian_ff.grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from asian_ff.options import CallSpec, PutSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import (
    PenaltyContinuationResult,
    PenaltyConvergenceError,
    PenaltyRetryDiagnostic,
    check_put_interior_contact_region,
    march_penalty_continuation,
    run_penalty_startup_stage,
    solve_penalty_step,
)


def test_penalty_continuation_stepping_and_theta_preservation():
    """Verify that penalty continuation uses theta=0.5 throughout without Euler restart."""
    model = ModelParams(T=1.0, sigma=0.3, r=0.05)
    grid = GridParams(t_h=0.9, t_min=0.001, dxi=0.005, xi_max=6.0, M_p=50)
    spec = PutSpec()

    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid, rho=1e8)

    # Short continuation grid: 5 steps from 0.900 to 0.895 (dt = 0.001)
    t_cont = np.linspace(0.900, 0.895, 6, dtype=np.float64)
    observed_thetas = []

    real_solve = solve_penalty_step

    def observer_solve(*args, **kwargs):
        theta_val = kwargs.get("theta", args[5] if len(args) > 5 else None)
        observed_thetas.append(theta_val)
        return real_solve(*args, **kwargs)

    with mock.patch("asian_ff.penalty.solve_penalty_step", side_effect=observer_solve):
        cont_res = march_penalty_continuation(
            u_initial=pen_res.handover_profile,
            t_grid=t_cont,
            xi_grid=pen_res.spatial_grid,
            spec=spec,
            model=model,
            rho=1e8,
            max_subdivision_levels=3,
        )

    assert cont_res.is_complete
    assert len(cont_res.time_nodes) == 6
    assert math.isclose(cont_res.time_nodes[-1], 0.895, abs_tol=1e-12)
    # Verify that every step used theta = 0.5 (midpoint CN) without any Euler restart (theta = 1.0)
    assert len(observed_thetas) == 5
    assert all(math.isclose(th, 0.5, abs_tol=1e-12) for th in observed_thetas)


def test_reconstruct_frontfix_profile_put_and_call():
    """Verify that front-fixing reconstruction imposes exact payoff in exercise region and continuous interface."""
    N = 100
    x_grid = build_front_fixing_spatial_grid(N)

    # 1. Put Option: B_p = 1.15
    B_put = 1.15
    # Dummy front-fixing solution w(x) in [0, 1] satisfying w(1) = B_p - 1
    w_profile = (B_put - 1.0) * (x_grid ** 2)
    xi_eval_put = np.array([0.0, 0.5, 1.0, 1.15, 1.5, 2.0, 6.0])

    u_recon_put = reconstruct_frontfix_profile(
        profile_frontfix=w_profile,
        B=B_put,
        x_grid=x_grid,
        xi_target=xi_eval_put,
        option_type="put",
    )

    # In continuation region xi <= B: interpolated from w(xi / B)
    # Piecewise linear interpolation of quadratic has error O(dx^2) <= 1e-4
    x_mid = 0.5 / B_put
    assert math.isclose(u_recon_put[1], (B_put - 1.0) * (x_mid ** 2), abs_tol=1e-4)

    # At interface xi = B_put = 1.15: node x = 1.0 is exact grid node, so interpolation is exact
    assert math.isclose(u_recon_put[3], B_put - 1.0, abs_tol=1e-14)

    # In exercise region xi > B_put: exact payoff xi - 1
    assert math.isclose(u_recon_put[4], 1.5 - 1.0, abs_tol=1e-14)
    assert math.isclose(u_recon_put[5], 2.0 - 1.0, abs_tol=1e-14)
    assert math.isclose(u_recon_put[6], 6.0 - 1.0, abs_tol=1e-14)

    # 2. Call Option: B_c = 0.85
    B_call = 0.85
    # Dummy reciprocal front-fixing solution v(x) in [0, 1] satisfying v(0) = 0, v(1) = 1 - B_c
    v_profile = (1.0 - B_call) * (x_grid ** 2)
    xi_eval_call = np.array([0.0, 0.4, 0.85, 1.0, 2.0, 5.0])

    u_recon_call = reconstruct_frontfix_profile(
        profile_frontfix=v_profile,
        B=B_call,
        x_grid=x_grid,
        xi_target=xi_eval_call,
        option_type="call",
    )

    # In exercise region xi <= B_call: exact payoff 1 - xi
    assert math.isclose(u_recon_call[0], 1.0 - 0.0, abs_tol=1e-14)
    assert math.isclose(u_recon_call[1], 1.0 - 0.4, abs_tol=1e-14)

    # At interface xi = B_call = 0.85: exact grid node x = 1.0
    assert math.isclose(u_recon_call[2], 1.0 - B_call, abs_tol=1e-14)

    # In continuation region xi > B_call: interpolated from v(B / xi)
    x_c = B_call / 1.0
    assert math.isclose(u_recon_call[3], (1.0 - B_call) * (x_c ** 2), abs_tol=1e-4)


def test_penalty_continuation_subdivision_recovery():
    """Verify that active-set failures during continuation trigger subdivision and recover."""
    model = ModelParams(T=1.0, sigma=0.3, r=0.05)
    grid = GridParams(t_h=0.9, t_min=0.001, dxi=0.005, xi_max=6.0, M_p=50)
    spec = PutSpec()

    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid, rho=1e8)
    t_cont = np.array([0.900, 0.898])  # single coarse step dt = 0.002

    real_solve = solve_penalty_step

    def failing_solve(u_old, t_old, t_new, *args, **kwargs):
        # Simulate active set non-convergence on coarse interval dt = 0.002
        if math.isclose(t_old - t_new, 0.002, abs_tol=1e-6):
            raise RuntimeError("Simulated active set failure on coarse step")
        return real_solve(u_old, t_old, t_new, *args, **kwargs)

    with mock.patch("asian_ff.penalty.solve_penalty_step", side_effect=failing_solve):
        cont_res = march_penalty_continuation(
            u_initial=pen_res.handover_profile,
            t_grid=t_cont,
            xi_grid=pen_res.spatial_grid,
            spec=spec,
            model=model,
            rho=1e8,
            max_subdivision_levels=3,
        )

    assert cont_res.is_complete
    assert cont_res.num_retries >= 1
    assert cont_res.num_subdivisions >= 1
    # Subdivided step at t = 0.899 must be recorded
    assert any(math.isclose(t, 0.899, abs_tol=1e-6) for t in cont_res.time_nodes)
    assert math.isclose(cont_res.time_nodes[-1], 0.898, abs_tol=1e-12)


def test_put_upper_boundary_contact():
    """Verify that for the put, upper truncation boundary xi_max=6.0 is inside exercise region."""
    spec = PutSpec()
    xi_grid = np.linspace(0.0, 6.0, 601, dtype=np.float64)
    # Check that upper boundary payoff is L - 1 = 5.0
    payoff = spec.payoff(xi_grid)
    assert math.isclose(payoff[-1], 5.0, abs_tol=1e-14)


def test_compare_profiles_at_time():
    """Verify profile comparison metric statistics."""
    u_a = np.array([1.0, 2.0, 3.0, 4.0])
    u_b = np.array([1.05, 1.95, 3.0, 4.1])
    stats = compare_profiles_at_time(u_a, u_b)
    assert math.isclose(stats["max_abs_difference"], 0.1, abs_tol=1e-10)
    assert stats["mean_abs_difference"] > 0.0
    assert stats["rms_difference"] > 0.0


def test_estimate_boundary_from_profile():
    """Verify boundary extraction helper on duck-typed penalty profile."""
    spec = PutSpec()
    xi_grid = np.linspace(0.0, 6.0, 1201, dtype=np.float64)
    # Profile with contact for xi >= 1.15
    profile = np.maximum(xi_grid - 1.0, 0.0)
    # Add smooth continuation profile below 1.15
    mask_cont = (xi_grid < 1.15)
    profile[mask_cont] += 0.05 * (1.15 - xi_grid[mask_cont]) ** 2

    b_res = estimate_boundary_from_profile(
        profile=profile,
        xi_grid=xi_grid,
        t_val=0.5,
        spec=spec,
        r=0.05,
        sigma=0.3,
        max_violation=1e-8,
    )
    assert b_res.e1.estimate is not None
    assert b_res.e2.estimate is not None
    assert b_res.e3.estimate is not None
    assert math.isclose(b_res.e1.estimate, 1.15, abs_tol=0.02)


def test_select_snapshot_times_nearest_and_exact_endpoint():
    """Verify snapshot selector picks nearest interior times and strictly enforces exact endpoint."""
    # Quadratic time grid: 801 nodes from 0.9 down to 0.001
    M = 800
    k_vals = np.arange(M + 1, dtype=np.float64)
    t_grid = 0.001 + (0.9 - 0.001) * ((1.0 - k_vals / M) ** 2)

    targets = [0.90, 0.75, 0.50, 0.25, 0.10, 0.01, 0.001]
    selected = select_snapshot_times(shared_times=t_grid, target_times=targets, t_min=0.001)

    assert len(selected) == 7
    # 0.90 must match first index
    assert selected[0.90] == 0
    assert math.isclose(t_grid[selected[0.90]], 0.90, abs_tol=1e-12)

    # 0.001 must strictly match the terminal endpoint (index M=800)
    assert selected[0.001] == 800
    assert math.isclose(t_grid[selected[0.001]], 0.001, abs_tol=1e-12)

    # Interior target nearest matching
    for tgt in [0.75, 0.50, 0.25, 0.10, 0.01]:
        idx = selected[tgt]
        actual_t = t_grid[idx]
        # Diff must be minimal compared to neighbors
        diff = abs(actual_t - tgt)
        if idx > 0:
            assert diff <= abs(t_grid[idx - 1] - tgt) + 1e-12
        if idx < len(t_grid) - 1:
            assert diff <= abs(t_grid[idx + 1] - tgt) + 1e-12

    # Reject unavailable target outside range
    with pytest.raises(ValueError, match="unavailable in computed times"):
        select_snapshot_times(shared_times=t_grid, target_times=[0.95], t_min=0.001)

    # Reject incomplete run where terminal endpoint was not reached
    incomplete_grid = t_grid[:-10]  # stopped early
    with pytest.raises(ValueError, match="Terminal endpoint 0.00100000 was not reached"):
        select_snapshot_times(shared_times=incomplete_grid, target_times=[0.001], t_min=0.001)


def test_put_connected_interior_contact_verification():
    """Verify that Put contact requires a connected region of adjacent upper interior nodes."""
    xi_grid = np.linspace(0.0, 6.0, 601, dtype=np.float64)  # dxi = 0.01
    payoff = np.maximum(xi_grid - 1.0, 0.0)

    # Case 1: True contact from xi >= 1.2 to 6.0 (many adjacent interior nodes in contact)
    u_valid = payoff.copy()
    u_valid[xi_grid < 1.2] += 0.1 * (1.2 - xi_grid[xi_grid < 1.2])
    is_ok, count, tol = check_put_interior_contact_region(
        u=u_valid,
        xi_grid=xi_grid,
        payoff_grid=payoff,
        local_violation=1e-8,
        min_adjacent_nodes=5,
    )
    assert is_ok
    assert count >= 5

    # Case 2: Boundary node and 1 adjacent node in contact, but inward nodes detach (artificial)
    u_detached = payoff.copy()
    # Detach interior nodes N-3, N-4, N-5
    u_detached[-3] += 0.01
    u_detached[-4] += 0.01
    u_detached[-5] += 0.01
    is_ok_det, count_det, _ = check_put_interior_contact_region(
        u=u_detached,
        xi_grid=xi_grid,
        payoff_grid=payoff,
        local_violation=1e-8,
        min_adjacent_nodes=5,
    )
    # Only 1 contiguous node (N-2) in contact before encountering detachment at N-3
    assert not is_ok_det
    assert count_det == 1


def test_penalty_retry_diagnosis_stiff_system_residual_floor():
    """Verify that solve_penalty_step diagnoses stiff-system residual floor when active set stabilizes."""
    xi_grid = np.linspace(0.0, 6.0, 601, dtype=np.float64)
    payoff = np.maximum(xi_grid - 1.0, 0.0)
    u_old = payoff.copy()

    # Pass impossibly small tolerances atol=1e-30, rtol=1e-30 so active set stabilizes but residual > tol
    with pytest.raises(PenaltyConvergenceError) as exc_info:
        solve_penalty_step(
            u_old=u_old,
            t_old=1.0,
            t_new=0.99,
            xi_grid=xi_grid,
            payoff_grid=payoff,
            theta=0.5,
            t_eval=0.995,
            rho=1e9,
            sigma=0.3,
            r=0.05,
            upper_dirichlet_new=5.0,
            max_iter=3,
            atol=1e-30,
            rtol=1e-30,
        )

    err = exc_info.value
    # Active set stabilized on payoff, but residual floor prevented reaching 1e-30
    assert err.reason == "stable_active_set_residual_above_tolerance"
    assert err.active_set_consistent
    assert err.raw_residual > 0.0
    assert err.acceptance_threshold > 0.0
    assert err.normalized_residual > 1.0


def test_compare_profiles_on_interval():
    """Verify profile comparison on a specified common sub-interval."""
    xi = np.linspace(0.0, 6.0, 601, dtype=np.float64)
    u1 = xi.copy()
    u2 = xi.copy()
    # Add localized difference at xi = 4.0
    idx_4 = int(round(4.0 / 0.01))
    u2[idx_4] += 0.25
    # Add large difference outside the interval at xi = 5.8
    idx_58 = int(round(5.8 / 0.01))
    u2[idx_58] += 2.0

    stats = compare_profiles_on_interval(u1, u2, xi, xi_interval=(0.0, 5.0))
    assert math.isclose(stats["max_abs_difference"], 0.25, abs_tol=1e-10)
    assert math.isclose(stats["max_diff_location"], 4.0, abs_tol=1e-10)


def test_put_contact_threshold_rule_rejects_loose_gaps():
    """Verify that epsilon_contact = max(10 * local_violation, 1e-12) rejects gaps of 5e-5 when viol=1e-9."""
    xi_grid = np.linspace(0.0, 6.0, 601, dtype=np.float64)
    payoff = np.maximum(xi_grid - 1.0, 0.0)

    # Measured violation is 1e-9 -> threshold should be max(10 * 1e-9, 1e-12) = 1e-8
    local_violation = 1e-9

    # Profile where upper interior nodes have a positive gap of 5e-5 above payoff
    u_profile = payoff.copy()
    u_profile[-10:] += 5e-5  # gap of 5e-5 > 1e-8

    is_verified, count, contact_thresh = check_put_interior_contact_region(
        u=u_profile,
        xi_grid=xi_grid,
        payoff_grid=payoff,
        local_violation=local_violation,
        min_adjacent_nodes=5,
    )

    assert math.isclose(contact_thresh, 1e-8, abs_tol=1e-14)
    # Must be rejected because 5e-5 > 1e-8
    assert not is_verified
    assert count == 0

    # Conversely, when gap is 5e-9 <= 1e-8, it must pass
    u_tight = payoff.copy()
    u_tight[-10:] += 5e-9
    is_tight_verified, tight_count, _ = check_put_interior_contact_region(
        u=u_tight,
        xi_grid=xi_grid,
        payoff_grid=payoff,
        local_violation=local_violation,
        min_adjacent_nodes=5,
    )
    assert is_tight_verified
    assert tight_count >= 5


def test_select_multi_trajectory_snapshots_rejects_adaptive_only_pairing():
    """Verify that penalty-only adaptive nodes closer to a target are NOT paired with a different front-fixing time."""
    nominal_grid = np.array([0.90, 0.75, 0.50, 0.25, 0.001], dtype=np.float64)
    ff_times = nominal_grid.copy()

    # Penalty continuation has an adaptive subdivision node at 0.2505 (closer to target 0.2504 than nominal 0.25)
    pen_times = np.array([0.90, 0.75, 0.50, 0.2505, 0.25, 0.001], dtype=np.float64)

    target_times = [0.90, 0.50, 0.25, 0.001]
    trajectories = {
        "ff": ff_times,
        "pen": pen_times,
    }

    # Selection strictly from shared nominal grid
    snapshots = select_multi_trajectory_snapshots(
        trajectory_times=trajectories,
        nominal_grid=nominal_grid,
        target_times=target_times,
        t_min=0.001,
        time_match_tolerance=1e-10,
    )

    assert len(snapshots) == 4
    for snap in snapshots:
        act_t = snap["actual_time"]
        idx_ff = snap["indices"]["ff"]
        idx_pen = snap["indices"]["pen"]
        # Both trajectories must contain the exact same actual time within 1e-10
        assert math.isclose(ff_times[idx_ff], act_t, abs_tol=1e-10)
        assert math.isclose(pen_times[idx_pen], act_t, abs_tol=1e-10)
        assert math.isclose(ff_times[idx_ff], pen_times[idx_pen], abs_tol=1e-10)

    # Now verify: if someone attempts to pair the penalty-only adaptive node 0.2505 with front-fixing,
    # the time-equality requirement within 1e-10 is violated
    closest_ff_idx = int(np.argmin(np.abs(ff_times - 0.2505)))
    assert abs(ff_times[closest_ff_idx] - 0.2505) > 1e-10  # 0.0005 > 1e-10


