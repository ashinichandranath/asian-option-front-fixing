"""
Tests for root-finding and bracket expansion algorithms (Milestone 12).
"""

import math
import pytest
import numpy as np

from asian_ff.rootfind import (
    expand_bracket,
    brent_root,
    bisection_root,
    solve_boundary_root,
    BracketResult,
    RootResult,
)


def test_bracket_expansion_left_and_right():
    """Verify bracket expansion discovers roots located to the left or right of guess."""
    # Root to the right: f(x) = x - 1.35 = 0, guess = 1.1, lower bound = 1.0
    f_right = lambda x: x - 1.35
    b_res = expand_bracket(f_right, x_start=1.1, x_min=1.0, initial_step=0.01)
    assert b_res.bracket_found
    assert b_res.a <= 1.35 <= b_res.b
    assert b_res.fa * b_res.fb <= 0.0

    # Root to the left: f(x) = x - 1.05 = 0, guess = 1.4, lower bound = 1.0
    f_left = lambda x: x - 1.05
    b_res_left = expand_bracket(f_left, x_start=1.4, x_min=1.0, initial_step=0.01)
    assert b_res_left.bracket_found
    assert b_res_left.a <= 1.05 <= b_res_left.b
    assert b_res_left.fa * b_res_left.fb <= 0.0

    # Root exactly at initial guess
    f_exact = lambda x: x - 1.2
    b_res_exact = expand_bracket(f_exact, x_start=1.2, x_min=1.0)
    assert b_res_exact.bracket_found
    assert math.isclose(b_res_exact.a, 1.2, abs_tol=1e-12)


def test_brent_and_bisection_agreement_on_smooth_function():
    """Verify Brent and bisection agree on representative convergent smooth residuals."""
    # Nonlinear smooth test function: f(x) = (x - 1.15)^3 - 0.001 * (x - 1.15)
    target_root = 1.15 + math.sqrt(0.001)
    func = lambda x: (x - 1.15) ** 3 - 0.001 * (x - 1.15)

    a, b = 1.16, 1.25
    tol_res = 1e-10

    res_brent = brent_root(func, a, b, tol_res=tol_res, tol_x=1e-10)
    assert res_brent.converged
    assert abs(res_brent.residual) <= tol_res
    assert math.isclose(res_brent.root, target_root, abs_tol=1e-6)

    res_bis = bisection_root(func, a, b, tol_res=tol_res, tol_x=1e-10)
    assert res_bis.converged
    assert abs(res_bis.residual) <= tol_res
    assert math.isclose(res_bis.root, target_root, abs_tol=1e-6)

    # Agreement between methods
    assert math.isclose(res_brent.root, res_bis.root, abs_tol=1e-6)
    # Brent should take fewer function evaluations than bisection
    assert res_brent.n_eval < res_bis.n_eval


def test_rejection_of_discontinuous_residual_with_narrow_bracket():
    """CRITICAL TEST: Rejection of jump discontinuity that narrows bracket without meeting tol_res.

    Simulates changing hybrid stencil masks or obstacle transitions where a jump
    discontinuity occurs across x = 1.25, with f(x) jumping from -0.05 to +0.05.
    The bracket will narrow to machine precision, but |R| cannot satisfy 1e-10.
    The solver MUST report converged=False and reject the root.
    """
    def discontinuous_func(x: float) -> float:
        if x < 1.25:
            return -0.05 - 0.01 * (1.25 - x)
        else:
            return 0.05 + 0.01 * (x - 1.25)

    a, b = 1.1, 1.4
    tol_res = 1e-10
    tol_x = 1e-11

    res_brent = brent_root(discontinuous_func, a, b, tol_res=tol_res, tol_x=tol_x, max_iter=80)
    assert not res_brent.converged
    assert abs(res_brent.residual) >= 0.05
    assert "rejected" in res_brent.message.lower() or "exceeds tol_res" in res_brent.message.lower()

    res_bis = bisection_root(discontinuous_func, a, b, tol_res=tol_res, tol_x=tol_x, max_iter=80)
    assert not res_bis.converged
    assert abs(res_bis.residual) >= 0.05
    assert "rejected" in res_bis.message.lower()


def test_solve_boundary_root_caching_simulation():
    """Verify solve_boundary_root discovers root and can be coupled with external profile cache."""
    # Test function with profile computation and evaluation caching
    cache = {}
    eval_count = 0

    def trial_solver_with_cache(B: float) -> float:
        nonlocal eval_count
        eval_count += 1
        # Simulate solving PDE profile: w(x) = B * x^2, residual = w'(1) - target
        # Here target B_true = 1.2345
        target = 1.2345
        res = (B - target) * (1.0 + 0.1 * math.sin(B))
        cache[B] = (B, res)
        return res

    root_res = solve_boundary_root(
        func=trial_solver_with_cache,
        B_guess=1.1,
        B_min=1.0,
        tol_res=1e-10,
        tol_b=1e-10,
    )

    assert root_res.converged
    assert abs(root_res.residual) <= 1e-10
    assert math.isclose(root_res.root, 1.2345, abs_tol=1e-9)

    # Verify that the accepted root was evaluated and exists in cache
    assert root_res.root in cache
    cached_B, cached_R = cache[root_res.root]
    assert math.isclose(cached_B, root_res.root, abs_tol=1e-14)
    assert math.isclose(cached_R, root_res.residual, abs_tol=1e-14)


def test_lower_bound_bracket_failure_when_guess_equals_bmin():
    """Verify expand_bracket does not raise UnboundLocalError when x_start == x_min and no root exists."""
    # Strictly positive function for x >= 1.0
    func = lambda x: x + 0.5
    b_res = expand_bracket(func, x_start=1.0, x_min=1.0, initial_step=0.01, max_expansions=5)
    assert not b_res.bracket_found
    assert b_res.a == 1.0
    assert b_res.fa > 0.0
    assert b_res.fb > 0.0
    assert "exhausted" in b_res.message.lower()


def test_exact_evaluation_counts():
    """Verify solve_boundary_root reports exact evaluation count without undercounting."""
    call_count = 0

    def tracked_func(x: float) -> float:
        nonlocal call_count
        call_count += 1
        return (x - 1.25) * (1.0 + 0.05 * x)

    root_res = solve_boundary_root(
        func=tracked_func,
        B_guess=1.15,
        B_min=1.0,
        tol_res=1e-10,
        tol_b=1e-14,
    )
    assert root_res.converged
    # Reported n_eval must exactly equal actual number of function invocations
    assert root_res.n_eval == call_count


def test_input_validation():
    """Verify input validation handles invalid domains, non-finite values, and bad bounds."""
    func = lambda x: x - 1.2

    with pytest.raises(ValueError, match="below physical lower bound"):
        expand_bracket(func, x_start=0.9, x_min=1.0)

    with pytest.raises(ValueError, match="finite number"):
        expand_bracket(func, x_start=float("nan"))

    with pytest.raises(ValueError, match="positive and finite"):
        expand_bracket(func, x_start=1.2, initial_step=-0.1)
