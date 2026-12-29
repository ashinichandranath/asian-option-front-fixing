"""
Unit and integration tests for the penalty start-up stage (Milestone 9).
"""

import math
from unittest.mock import patch
import numpy as np
import pytest
from asian_ff.operators import TridiagonalOperator
from asian_ff.options import CallSpec, PutSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import (
    PenaltyStageResult,
    run_penalty_startup_stage,
    solve_penalty_step,
)


def test_integer_array_truncation_fix():
    """Verify that integer array inputs are not truncated and produce exact float64 outputs.

    Reproduction case from review:
      - u_old: integer array [0, 0, 1]
      - xi_grid: floating array [0.0, 1.0, 2.0]
      - payoff_grid: floating array [1.0, 1.0, 1.0]
      - t_old = 1.0, t_new = 0.99, theta = 1.0, t_eval = 0.99
      - rho = 1e6, sigma = 0.3, r = 0.05, upper_dirichlet_new = 1.0
    Integer input must not be truncated to [0, 0, 1], and must match float input.
    Caller inputs must not be mutated.
    """
    u_old_int = np.array([0, 0, 1], dtype=int)
    u_old_int_copy = u_old_int.copy()
    u_old_float = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    xi_grid = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    payoff_grid = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    # 1. Run with integer input
    u_res_int, iters_int, raw_r_int, norm_r_int, act_int, _ = solve_penalty_step(
        u_old=u_old_int,
        t_old=1.0,
        t_new=0.99,
        xi_grid=xi_grid,
        payoff_grid=payoff_grid,
        theta=1.0,
        t_eval=0.99,
        rho=1e6,
        sigma=0.3,
        r=0.05,
        upper_dirichlet_new=1.0,
    )

    # Caller input must not be mutated
    assert np.array_equal(u_old_int, u_old_int_copy)
    assert u_old_int.dtype == int

    # Returned solution must be float64, not truncated integer
    assert u_res_int.dtype == np.float64
    assert not np.array_equal(u_res_int, u_old_int)
    # Interior nodes should be approximately 0.99990001
    assert math.isclose(u_res_int[0], 0.99990001, rel_tol=1e-4)
    assert math.isclose(u_res_int[1], 0.99990001, rel_tol=1e-4)
    assert math.isclose(u_res_int[2], 1.0)

    # 2. Run with float input and assert exact match
    u_res_float, _, _, _, _, _ = solve_penalty_step(
        u_old=u_old_float,
        t_old=1.0,
        t_new=0.99,
        xi_grid=xi_grid,
        payoff_grid=payoff_grid,
        theta=1.0,
        t_eval=0.99,
        rho=1e6,
        sigma=0.3,
        r=0.05,
        upper_dirichlet_new=1.0,
    )

    assert np.allclose(u_res_int, u_res_float, atol=1e-15)


def test_controlled_operator_stub_exact_active_and_inactive_branches():
    """Verify production active-set solver against exact scalar branches using a zero operator stub.

    With L = 0:
        A = I, c = u_old.
        (I + dt * rho * D) u_new = u_old + dt * rho * D * g.
    Branches:
        - Inactive branch (u_old_i >= g_i): D_ii = 0 -> u_new_i = u_old_i.
        - Active branch (u_old_i < g_i):   D_ii = 1 -> u_new_i = (u_old_i + dt*rho*g_i) / (1 + dt*rho).
    """
    xi_grid = np.array([0.0, 1.0, 2.0, 3.0])
    N = len(xi_grid) - 1

    # Zero spatial operator stub
    L_zero = TridiagonalOperator(
        lower=np.zeros(N, dtype=np.float64),
        main=np.zeros(N + 1, dtype=np.float64),
        upper=np.zeros(N, dtype=np.float64),
        h=1.0,
        xi_grid=xi_grid,
        t=1.0,
        sigma=0.3,
        r=0.05,
        upwind_mask=np.zeros(N - 1, dtype=bool),
    )

    payoff = np.array([2.0, 2.0, 2.0, 2.0])
    # Node 0: active (0.5 < 2.0)
    # Node 1: active (1.0 < 2.0)
    # Node 2: inactive (3.0 >= 2.0)
    # Node 3: boundary node
    u_old = np.array([0.5, 1.0, 3.0, 2.0])
    dt = 0.01
    rho = 1e5

    u_res, iters, raw_r, norm_r, n_act, _ = solve_penalty_step(
        u_old=u_old,
        t_old=1.0,
        t_new=1.0 - dt,
        xi_grid=xi_grid,
        payoff_grid=payoff,
        theta=1.0,
        t_eval=0.99,
        rho=rho,
        sigma=0.3,
        r=0.05,
        upper_dirichlet_new=2.0,
        L_op=L_zero,
    )

    # Analytic values:
    expected_0 = (0.5 + dt * rho * 2.0) / (1.0 + dt * rho)
    expected_1 = (1.0 + dt * rho * 2.0) / (1.0 + dt * rho)
    expected_2 = 3.0  # inactive branch
    expected_3 = 2.0  # prescribed boundary

    assert math.isclose(u_res[0], expected_0, abs_tol=1e-12)
    assert math.isclose(u_res[1], expected_1, abs_tol=1e-12)
    assert math.isclose(u_res[2], expected_2, abs_tol=1e-12)
    assert math.isclose(u_res[3], expected_3, abs_tol=1e-12)
    assert n_act == 2  # exactly nodes 0 and 1 active


def test_residual_rejection_on_perturbed_solution():
    """Verify that a perturbed solution is rejected even when its active set is unchanged."""
    xi_grid = np.array([0.0, 1.0, 2.0])
    payoff_grid = np.array([1.0, 1.0, 1.0])
    u_old = np.array([0.5, 0.5, 1.0])
    dt = 0.01
    rho = 1e6

    # Real solve
    u_exact, iters, raw_r, norm_r, _, _ = solve_penalty_step(
        u_old=u_old,
        t_old=1.0,
        t_new=1.0 - dt,
        xi_grid=xi_grid,
        payoff_grid=payoff_grid,
        theta=1.0,
        t_eval=0.99,
        rho=rho,
        sigma=0.3,
        r=0.05,
        upper_dirichlet_new=1.0,
    )
    assert norm_r <= 1.0

    # If we perturb the solution by 1e-4, active set (u < g) does not change because
    # u is ~0.9999 and perturbation is tiny (u stays < 1.0).
    # But F(u) residual will be of order dt * rho * delta = 0.01 * 1e6 * 1e-4 = 1.0 >> tol!
    u_perturbed = u_exact.copy()
    u_perturbed[0] -= 1e-4  # still below 1.0

    active_set = (u_exact[:2] < payoff_grid[:2]).astype(np.float64)
    perturbed_active_set = (u_perturbed[:2] < payoff_grid[:2]).astype(np.float64)
    # Active sets are identical!
    assert np.array_equal(active_set, perturbed_active_set)

    # Compute residual of perturbed solution:
    # Form L_op and A
    from asian_ff.operators import build_similarity_spatial_operator
    L_op = build_similarity_spatial_operator(xi_grid, t=0.99, sigma=0.3, r=0.05)
    A_main = 1.0 - dt * L_op.main[:2]
    A_upper = -dt * L_op.upper[:1]
    c0 = (1.0 + 0.0) * u_old[0]
    b_coup = dt * L_op.upper[1] * 1.0
    Au0 = A_main[0] * u_perturbed[0] + A_upper[0] * u_perturbed[1]
    pen0 = dt * rho * max(payoff_grid[0] - u_perturbed[0], 0.0)
    res0 = abs(Au0 - c0 - pen0)
    # Residual is large (~1.0 >> 1e-10) despite identical active set:
    assert res0 > 0.5, f"Expected large residual from perturbation, got {res0}"
    tol_threshold = 1e-10 + 1e-10 * max(1.0, np.max(np.abs(u_perturbed)), np.max(payoff_grid))
    assert res0 > 1e8 * tol_threshold


def test_time_stepping_schedule_observer():
    """Observe actual calls from the stage runner to assert the exact Euler/CN schedule."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    grid = GridParams(t_h=0.9, dxi=0.02, xi_max=3.0, M_p=10)

    observed_calls = []

    def observer(step_idx, theta, t_eval, t_old, t_new):
        observed_calls.append({
            "step": step_idx,
            "theta": theta,
            "t_eval": t_eval,
            "t_old": t_old,
            "t_new": t_new,
        })

    run_penalty_startup_stage(
        spec=PutSpec(),
        model=model,
        grid=grid,
        rho=1e6,
        step_observer=observer,
    )

    assert len(observed_calls) == 10

    # Step 0: First nominal step immediately after expiry -> theta = 1.0, t_eval = t_new
    call_0 = observed_calls[0]
    assert call_0["theta"] == 1.0
    assert math.isclose(call_0["t_eval"], call_0["t_new"])

    # Step 1: Second nominal step immediately after expiry -> theta = 1.0, t_eval = t_new
    call_1 = observed_calls[1]
    assert call_1["theta"] == 1.0
    assert math.isclose(call_1["t_eval"], call_1["t_new"])

    # Steps 2..9: Midpoint Crank-Nicolson -> theta = 0.5, t_eval = t_mid
    for call_k in observed_calls[2:]:
        assert call_k["theta"] == 0.5
        expected_t_mid = 0.5 * (call_k["t_old"] + call_k["t_new"])
        assert math.isclose(call_k["t_eval"], expected_t_mid)


def test_deterministic_successful_retry_subdivision():
    """Inject one controlled failure on nominal step 0, verify subdivision succeeds and preserves scheme."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    grid = GridParams(t_h=0.9, dxi=0.02, xi_max=3.0, M_p=5)

    real_solve_penalty_step = solve_penalty_step
    call_count = 0

    def mock_solve(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # Fail ONLY on the first attempt of step 0 (subdiv_level 0)
        if call_count == 1:
            raise RuntimeError("Injected controlled active-set failure for retry test")
        return real_solve_penalty_step(*args, **kwargs)

    with patch("asian_ff.penalty.solve_penalty_step", side_effect=mock_solve):
        res = run_penalty_startup_stage(
            spec=PutSpec(),
            model=model,
            grid=grid,
            rho=1e6,
        )

    # Subdivisions should have occurred deterministically
    assert res.num_retries == 1
    assert res.num_subdivisions == 1
    # Nominal grid has 5 intervals (6 time points). With 1 subdivision of 1 interval,
    # accepted_times has 7 points.
    assert len(res.accepted_times) == 7
    # Verify accepted times are strictly decreasing
    assert np.all(np.diff(res.accepted_times) < 0)


def test_subdivision_exhaustion_raises_clear_error():
    """Verify that exhausting subdivision levels raises RuntimeError with clear message."""
    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    grid = GridParams(t_h=0.9, dxi=0.02, xi_max=3.0, M_p=5)

    def always_fail(*args, **kwargs):
        raise RuntimeError("Always failing active-set solve")

    with patch("asian_ff.penalty.solve_penalty_step", side_effect=always_fail):
        with pytest.raises(RuntimeError, match="maximum subdivision depth 2"):
            run_penalty_startup_stage(
                spec=PutSpec(),
                model=model,
                grid=grid,
                rho=1e6,
                max_subdivision_levels=2,
            )


def test_input_validation_checks():
    """Verify validation of parameters, limits, and array shapes."""
    xi = np.array([0.0, 1.0, 2.0])
    payoff = np.array([1.0, 1.0, 1.0])
    u = np.array([0.5, 0.5, 1.0])

    # 1. Invalid theta
    with pytest.raises(ValueError, match="Theta must be a float in"):
        solve_penalty_step(u, 1.0, 0.99, xi, payoff, theta=0.4, t_eval=0.99, rho=1e6, sigma=0.3, r=0.05, upper_dirichlet_new=1.0)
    with pytest.raises(ValueError, match="Theta must be a float in"):
        solve_penalty_step(u, 1.0, 0.99, xi, payoff, theta=1.1, t_eval=0.99, rho=1e6, sigma=0.3, r=0.05, upper_dirichlet_new=1.0)

    # 2. Invalid limits
    with pytest.raises(ValueError, match="max_iter must be a positive integer"):
        solve_penalty_step(u, 1.0, 0.99, xi, payoff, theta=1.0, t_eval=0.99, rho=1e6, sigma=0.3, r=0.05, upper_dirichlet_new=1.0, max_iter=0)

    with pytest.raises(ValueError, match="max_subdivision_levels"):
        run_penalty_startup_stage(PutSpec(), max_subdivision_levels=-1)

    # 3. Shape mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        solve_penalty_step(np.array([1.0, 2.0]), 1.0, 0.99, xi, payoff, theta=1.0, t_eval=0.99, rho=1e6, sigma=0.3, r=0.05, upper_dirichlet_new=1.0)


def test_maturity_scaled_grid_defaults():
    """Verify that passing grid=None with custom model scales t_h and t_min with maturity T."""
    model_2 = ModelParams(T=2.0, r=0.05, sigma=0.30)
    res = run_penalty_startup_stage(
        spec=PutSpec(),
        model=model_2,
        grid=None,  # should default to GridParams.default_for_T(2.0)
        rho=1e6,
        max_iter=20,
    )

    assert math.isclose(res.settings["T"], 2.0)
    assert math.isclose(res.settings["t_h"], 1.8)
    assert math.isclose(res.settings["t_min"], 0.002)
    assert res.settings["max_subdivision_levels"] == 3


def test_baseline_startup_runs_and_rho_comparison():
    """Run baseline start-up stages for both Put and Call, comparing rho = 10^7 and rho = 10^8.

    Baseline settings:
        r = 0.05, sigma = 0.30, T = 1.0, t_h = 0.9
        dxi = 0.005, xi_max = 6.0, M_p = 400.
    """
    model = ModelParams(r=0.05, sigma=0.30, T=1.0)
    grid = GridParams(t_h=0.9, dxi=0.005, xi_max=6.0, M_p=400)

    print("\n" + "=" * 115)
    print("PENALTY START-UP STAGE BASELINE RUNS & RHO COMPARISON (T=1.0 -> t_h=0.9)")
    print("Settings: r=0.05, sigma=0.30, dxi=0.005 (1201 nodes), L=6.0, M_p=400")
    print("=" * 115)
    print(
        f"{'Option':<6} | {'rho':>8} | {'u(1, 0.9T)':>22} | {'Max Obstacle Viol':>18} | "
        f"{'Max Raw Res':>14} | {'Max Norm Res':>14} | {'Max Iter':>8} | {'Retries':>7}"
    )
    print("-" * 115)

    results = {}

    for opt_name, spec in [("Put", PutSpec()), ("Call", CallSpec())]:
        for rho in [1e7, 1e8]:
            res = run_penalty_startup_stage(
                spec=spec,
                model=model,
                grid=grid,
                rho=rho,
                atol=1e-10,
                rtol=1e-10,
                max_iter=20,
            )
            results[(opt_name, rho)] = res
            max_iters = max(res.iterations_per_step)
            max_raw_r = max(res.raw_residuals_per_step)
            max_norm_r = max(res.normalized_residuals_per_step)
            print(
                f"{opt_name:<6} | {rho:8.0e} | {res.handover_at_xi_1:22.14f} | "
                f"{res.max_violation:18.6e} | {max_raw_r:14.4e} | {max_norm_r:14.4e} | "
                f"{max_iters:8d} | {res.num_retries:7d}"
            )

    print("=" * 115)

    # Report difference between rho = 1e7 and rho = 1e8
    put_diff = abs(results[("Put", 1e8)].handover_at_xi_1 - results[("Put", 1e7)].handover_at_xi_1)
    call_diff = abs(results[("Call", 1e8)].handover_at_xi_1 - results[("Call", 1e7)].handover_at_xi_1)
    print(f"Put  |u_{{1e8}}(1, 0.9T) - u_{{1e7}}(1, 0.9T)| = {put_diff:.14e}")
    print(f"Call |u_{{1e8}}(1, 0.9T) - u_{{1e7}}(1, 0.9T)| = {call_diff:.14e}")
    print("=" * 115)

    # 1. The two tested penalty factors show approximately inverse-rho obstacle-violation behavior.
    assert results[("Put", 1e8)].max_violation < results[("Put", 1e7)].max_violation
    assert results[("Call", 1e8)].max_violation < results[("Call", 1e7)].max_violation

    # Approximate inverse-rho ratio check (~10x reduction)
    put_viol_ratio = results[("Put", 1e7)].max_violation / results[("Put", 1e8)].max_violation
    call_viol_ratio = results[("Call", 1e7)].max_violation / results[("Call", 1e8)].max_violation
    assert 9.0 <= put_viol_ratio <= 11.0
    assert 9.0 <= call_viol_ratio <= 11.0

    # 2. Both violations are appropriately small
    assert results[("Put", 1e8)].max_violation < 1e-6
    assert results[("Call", 1e8)].max_violation < 1e-6

    # 3. Handover values are close
    assert put_diff < 1e-4
    assert call_diff < 1e-4

    # 4. Upper boundary contact for put
    assert results[("Put", 1e8)].upper_boundary_contact
