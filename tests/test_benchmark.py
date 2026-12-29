"""
Unit tests and convergence verification for the exact linear PDE benchmark (Milestone 8).
"""

import math
import numpy as np
import pytest
from asian_ff.grids import build_front_fixing_time_grid
from asian_ff.timestep import (
    crank_nicolson_step,
    exact_linear_benchmark_solution,
    run_exact_linear_benchmark,
)


def test_single_crank_nicolson_step_exactness():
    """Verify that a single Crank-Nicolson step accurately preserves the exact linear solution."""
    L = 2.0
    N = 200
    xi_grid = np.linspace(0.0, L, N + 1)
    T = 1.0
    t_old = 1.0
    t_new = 0.9
    sigma = 0.3
    r = 0.05

    # Initial condition at t_old = T: u(xi, T) = xi
    u_old = exact_linear_benchmark_solution(xi_grid, t_old, T, r)
    g_new = exact_linear_benchmark_solution(L, t_new, T, r)
    g_old = exact_linear_benchmark_solution(L, t_old, T, r)

    u_new = crank_nicolson_step(
        u_old=u_old,
        t_old=t_old,
        t_new=t_new,
        xi_grid=xi_grid,
        sigma=sigma,
        r=r,
        upper_dirichlet_new=g_new,
        upper_dirichlet_old=g_old,
        scheme="hybrid",
    )

    u_expected = exact_linear_benchmark_solution(xi_grid, t_new, T, r)
    max_err = np.max(np.abs(u_new - u_expected))
    # Even for a single step with dt = 0.1, error should be tiny
    assert max_err < 1e-4, f"Single step error too large: {max_err}"


def test_exact_linear_benchmark_temporal_refinement_positive_r():
    """Verify temporal second-order Crank-Nicolson convergence on the linear benchmark for r > 0.

    Domain: xi in [0, 2.0], T = 1.0, t_final = 0.5*T = 0.5.
    Fixed spatial grid: N = 400 (h = 0.005).
    Refinement levels: M = 20, 40, 80, 160, 320.
    """
    L = 2.0
    N_xi = 400
    xi_grid = np.linspace(0.0, L, N_xi + 1)
    T = 1.0
    t_final = 0.5
    sigma = 0.30
    r = 0.05

    u_exact_final = exact_linear_benchmark_solution(xi_grid, t_final, T, r)

    M_levels = [20, 40, 80, 160, 320]
    errors = []

    print("\n" + "=" * 70)
    print("EXACT LINEAR BENCHMARK: TEMPORAL REFINEMENT STUDY (r = 0.05)")
    print(f"Domain: [0, {L}], T = {T}, t_final = {t_final}, sigma = {sigma}, N_xi = {N_xi}")
    print("=" * 70)
    print(f"{'M (steps)':>10} | {'dt':>12} | {'Max L_inf Error':>16} | {'Ratio':>10} | {'Order':>8}")
    print("-" * 70)

    for i, M in enumerate(M_levels):
        time_grid = np.linspace(T, t_final, M + 1)
        u_num = run_exact_linear_benchmark(
            xi_grid=xi_grid,
            time_grid=time_grid,
            sigma=sigma,
            r=r,
            T=T,
            scheme="hybrid",
        )
        err = float(np.max(np.abs(u_num - u_exact_final)))
        errors.append(err)
        dt = (T - t_final) / M

        if i == 0:
            print(f"{M:10d} | {dt:12.6f} | {err:16.6e} | {'-':>10} | {'-':>8}")
        else:
            ratio = errors[i - 1] / err
            order = math.log2(ratio)
            print(f"{M:10d} | {dt:12.6f} | {err:16.6e} | {ratio:10.4f} | {order:8.3f}")

    print("=" * 70)

    # Check that error is strictly decreasing
    for i in range(len(errors) - 1):
        assert errors[i + 1] < errors[i], f"Error did not decrease from M={M_levels[i]} to M={M_levels[i+1]}"

    # Check asymptotic second-order rate: order should approach 2.0
    final_ratio = errors[-2] / errors[-1]
    final_order = math.log2(final_ratio)
    assert 1.90 <= final_order <= 2.10, f"Expected Crank-Nicolson order ~ 2.0, got {final_order:.3f}"


def test_exact_linear_benchmark_zero_interest_rate():
    """Verify that for r = 0, the numerical solution matches the exact solution to machine precision.

    For r = 0, u(xi, t) = (t/T)*xi + (T - t)/T is affine in both space and time.
    Therefore, the local temporal truncation error of Crank-Nicolson vanishes identically.
    Errors should be at floating-point roundoff levels (~1e-14 to 1e-13).
    No convergence order is required or expected.
    """
    L = 2.0
    N_xi = 200
    xi_grid = np.linspace(0.0, L, N_xi + 1)
    T = 1.0
    t_final = 0.5
    sigma = 0.30
    r = 0.0  # Zero interest rate

    M = 20
    time_grid = np.linspace(T, t_final, M + 1)

    u_num = run_exact_linear_benchmark(
        xi_grid=xi_grid,
        time_grid=time_grid,
        sigma=sigma,
        r=r,
        T=T,
        scheme="hybrid",
    )

    u_exact_final = exact_linear_benchmark_solution(xi_grid, t_final, T, r)
    max_err = float(np.max(np.abs(u_num - u_exact_final)))

    print(f"\nZero-interest rate (r = 0.0) max error with M={M} steps: {max_err:.3e}")
    # Error should be essentially at floating-point precision
    assert max_err < 1e-12, f"Error for r = 0 should be at roundoff level, got {max_err}"


def test_nonuniform_calendar_time_grid():
    """Verify that Crank-Nicolson correctly supports non-uniform decreasing calendar-time arrays."""
    L = 2.0
    N_xi = 200
    xi_grid = np.linspace(0.0, L, N_xi + 1)
    T = 1.0
    t_final = 0.5
    sigma = 0.30
    r = 0.05

    # Quadratic decreasing time grid from T down to t_final
    M = 40
    k = np.arange(M + 1, dtype=np.float64)
    # Quadratic fraction: (1 - k/M)^2 decreases from 1 to 0
    time_grid = t_final + (T - t_final) * (1.0 - k / M) ** 2

    assert np.all(np.diff(time_grid) < 0), "Non-uniform grid must be strictly decreasing."

    u_num = run_exact_linear_benchmark(
        xi_grid=xi_grid,
        time_grid=time_grid,
        sigma=sigma,
        r=r,
        T=T,
        scheme="hybrid",
    )

    u_exact_final = exact_linear_benchmark_solution(xi_grid, t_final, T, r)
    max_err = float(np.max(np.abs(u_num - u_exact_final)))

    # Error should be small and comparable to uniform grid
    assert max_err < 1e-4, f"Non-uniform time grid error too large: {max_err}"
