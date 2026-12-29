"""
Root-finding and bracket expansion algorithms for front-fixing boundary solve (Milestone 12).

Provides:
  - Bounded bracket expansion around a preceding accepted boundary.
  - Brent's method root solver with strict residual enforcement.
  - Bisection fallback root solver.
  - High-level coordinator solve_boundary_root.

Convergence and Stability Requirements:
  - An accepted boundary MUST satisfy the actual residual tolerance |R| <= tol_res (default 1e-10).
  - A narrow bracket alone (|b - a| <= tol_b) is INSUFFICIENT to declare convergence.
    Changing hybrid stencil masks can introduce jump discontinuities into the numerical
    residual. If the bracket narrows below tol_b but |R| > tol_res, the solver strictly
    rejects the root and reports failure; it never silently relaxes the residual tolerance.
  - All searches respect the physical lower bound B >= 1 for the put option.
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple, List


@dataclass(frozen=True)
class BracketResult:
    """Result of bracket expansion."""

    a: float
    b: float
    fa: float
    fb: float
    n_eval: int
    bracket_found: bool
    message: str


@dataclass(frozen=True)
class RootResult:
    """Result of 1D nonlinear boundary root search."""

    root: float
    residual: float
    n_eval: int
    n_iter: int
    converged: bool
    method: str
    bracket: Tuple[float, float]
    message: str


def expand_bracket(
    func: Callable[[float], float],
    x_start: float,
    x_min: float = 1.0,
    x_max_init: float = 10.0,
    x_max_hard: float = 50.0,
    initial_step: float = 0.005,
    expansion_factor: float = 1.6,
    max_expansions: int = 50,
    tol_res: float = 1e-10,
) -> BracketResult:
    """Search for a root bracket [a, b] around x_start where func(a) * func(b) <= 0.

    Searches outward on both sides of x_start, respecting the lower bound x >= x_min.
    A finite upper bound x_max may expand up to x_max_hard with explicit iteration safeguards.

    Args:
        func: Scalar residual function R(B).
        x_start: Initial guess (e.g. B_old from previous time step).
        x_min: Physical lower bound (e.g. 1.0 for put).
        x_max_init: Initial upper search boundary.
        x_max_hard: Absolute hard maximum upper boundary.
        initial_step: Initial step size delta.
        expansion_factor: Step growth factor (default 1.6).
        max_expansions: Maximum allowed expansion steps.
        tol_res: Residual tolerance for immediate root acceptance.

    Returns:
        BracketResult with bracket endpoints and evaluation count.
    """
    if isinstance(x_start, bool) or not isinstance(x_start, (int, float)) or not math.isfinite(x_start):
        raise ValueError(f"x_start must be a finite number, got {x_start}")
    if x_min >= x_max_hard:
        raise ValueError(f"x_min={x_min} must be strictly less than x_max_hard={x_max_hard}")
    x_max_init = min(x_max_init, x_max_hard)
    if x_start < x_min:
        raise ValueError(f"x_start={x_start} is below physical lower bound x_min={x_min}")
    if x_start > x_max_hard:
        raise ValueError(f"x_start={x_start} is above upper bound x_max_hard={x_max_hard}")
    if initial_step <= 0.0 or not math.isfinite(initial_step):
        raise ValueError(f"initial_step must be positive and finite, got {initial_step}")

    x0 = float(x_start)
    f0 = float(func(x0))
    n_eval = 1

    if abs(f0) <= tol_res:
        return BracketResult(
            a=x0,
            b=x0,
            fa=f0,
            fb=f0,
            n_eval=n_eval,
            bracket_found=True,
            message="Initial point already satisfies residual tolerance.",
        )

    # Initialize boundary values to center in case one side is pinned at lower bound
    f_left = f0
    f_right = f0

    # Maintain sorted list of evaluated points (x, f(x))
    points: List[Tuple[float, float]] = [(x0, f0)]

    step = float(initial_step)
    x_left = max(x_min, x0 - step)
    x_right = min(x_max_init, x0 + step)

    # Evaluate immediate left and right neighbors
    if x_left < x0:
        f_left = float(func(x_left))
        n_eval += 1
        points.append((x_left, f_left))
        if abs(f_left) <= tol_res:
            return BracketResult(x_left, x_left, f_left, f_left, n_eval, True, "Root found at left neighbor.")
        if f0 * f_left <= 0.0:
            return BracketResult(x_left, x0, f_left, f0, n_eval, True, "Bracket found between left and center.")

    if x_right > x0:
        f_right = float(func(x_right))
        n_eval += 1
        points.append((x_right, f_right))
        if abs(f_right) <= tol_res:
            return BracketResult(x_right, x_right, f_right, f_right, n_eval, True, "Root found at right neighbor.")
        if f0 * f_right <= 0.0:
            return BracketResult(x0, x_right, f0, f_right, n_eval, True, "Bracket found between center and right.")

    # Expansion loop
    current_x_max = x_max_init
    for _ in range(max_expansions):
        step *= expansion_factor

        # Expand left if not pinned at x_min
        if x_left > x_min:
            new_x_left = max(x_min, x_left - step)
            f_new_left = float(func(new_x_left))
            n_eval += 1
            points.append((new_x_left, f_new_left))
            if abs(f_new_left) <= tol_res:
                return BracketResult(new_x_left, new_x_left, f_new_left, f_new_left, n_eval, True, "Root found during left expansion.")

            # Check sign change with closest evaluated right point
            if f_left * f_new_left <= 0.0:
                return BracketResult(new_x_left, x_left, f_new_left, f_left, n_eval, True, "Bracket found on left branch.")
            x_left = new_x_left
            f_left = f_new_left

        # Expand right
        new_x_right = x_right + step
        if new_x_right > current_x_max:
            current_x_max = min(x_max_hard, max(current_x_max * 1.5, new_x_right))
        if new_x_right > x_max_hard:
            new_x_right = x_max_hard

        if new_x_right > x_right:
            f_new_right = float(func(new_x_right))
            n_eval += 1
            points.append((new_x_right, f_new_right))
            if abs(f_new_right) <= tol_res:
                return BracketResult(new_x_right, new_x_right, f_new_right, f_new_right, n_eval, True, "Root found during right expansion.")

            # Check sign change with preceding right point
            if f_right * f_new_right <= 0.0:
                return BracketResult(x_right, new_x_right, f_right, f_new_right, n_eval, True, "Bracket found on right branch.")
            x_right = new_x_right
            f_right = f_new_right

        # Scan all adjacent sorted points for any cross-branch sign change
        points.sort(key=lambda p: p[0])
        for idx in range(len(points) - 1):
            xa, fa_val = points[idx]
            xb, fb_val = points[idx + 1]
            if fa_val * fb_val <= 0.0:
                return BracketResult(xa, xb, fa_val, fb_val, n_eval, True, "Bracket found between adjacent evaluated points.")

        if x_left <= x_min and x_right >= x_max_hard:
            break

    return BracketResult(
        a=x_left,
        b=x_right,
        fa=f_left,
        fb=f_right,
        n_eval=n_eval,
        bracket_found=False,
        message=f"Bracket expansion exhausted {max_expansions} steps on domain [{x_left:.4f}, {x_right:.4f}] without sign change.",
    )


def brent_root(
    func: Callable[[float], float],
    a: float,
    b: float,
    fa: Optional[float] = None,
    fb: Optional[float] = None,
    tol_res: float = 1e-10,
    tol_x: float = 1e-14,
    max_iter: int = 100,
) -> RootResult:
    """Find root of func in [a, b] using Brent's method with strict residual enforcement.

    CRITICAL RULE:
      Even if the bracket width |b - a| falls below tol_x, the result is REJECTED
      (converged = False) unless the actual residual satisfies |f(root)| <= tol_res.
      Silently accepting an unresolved jump across a changing stencil mask is forbidden.

    Args:
        func: Scalar residual function R(B).
        a: Left bracket endpoint.
        b: Right bracket endpoint.
        fa: Value of func(a) if already known.
        fb: Value of func(b) if already known.
        tol_res: Mandatory residual tolerance |R| <= tol_res.
        tol_x: Boundary position tolerance.
        max_iter: Maximum number of Brent iterations.

    Returns:
        RootResult with accepted root, residual, and convergence status.
    """
    n_eval = 0
    if fa is None:
        fa = float(func(a))
        n_eval += 1
    if fb is None:
        fb = float(func(b))
        n_eval += 1

    if abs(fa) <= tol_res:
        return RootResult(a, fa, n_eval, 0, True, "brent", (min(a, b), max(a, b)), "Root at left endpoint.")
    if abs(fb) <= tol_res:
        return RootResult(b, fb, n_eval, 0, True, "brent", (min(a, b), max(a, b)), "Root at right endpoint.")

    if fa * fb > 0.0:
        return RootResult(
            b,
            fb,
            n_eval,
            0,
            False,
            "brent",
            (min(a, b), max(a, b)),
            f"Invalid bracket: f(a)={fa} and f(b)={fb} have the same sign.",
        )

    # Ensure |f(b)| <= |f(a)| (b is best estimate)
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa

    c = a
    fc = fa
    mflag = True
    d = 0.0

    for iteration in range(1, max_iter + 1):
        # 1. Strict residual check on current best point b
        if abs(fb) <= tol_res:
            return RootResult(
                b,
                fb,
                n_eval,
                iteration,
                True,
                "brent",
                (min(a, b), max(a, b)),
                f"Converged: |R| = {abs(fb):.3e} <= {tol_res:.3e}.",
            )

        # 2. Position tolerance check: bracket width small
        if abs(b - a) <= tol_x:
            if abs(fb) <= tol_res:
                return RootResult(
                    b,
                    fb,
                    n_eval,
                    iteration,
                    True,
                    "brent",
                    (min(a, b), max(a, b)),
                    f"Converged at position tolerance with |R| = {abs(fb):.3e} <= {tol_res:.3e}.",
                )
            else:
                return RootResult(
                    b,
                    fb,
                    n_eval,
                    iteration,
                    False,
                    "brent",
                    (min(a, b), max(a, b)),
                    f"Bracket narrowed to {abs(b - a):.3e} <= tol_x={tol_x:.3e}, "
                    f"but residual |R| = {abs(fb):.3e} exceeds tol_res={tol_res:.3e}. "
                    f"Possible numerical discontinuity from stencil switching; rejected.",
                )

        # 3. Brent interpolation step
        if not math.isclose(fa, fc, abs_tol=1e-15) and not math.isclose(fb, fc, abs_tol=1e-15):
            # Inverse quadratic interpolation
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            # Secant method
            s = b - fb * (b - a) / (fb - fa)

        # Conditions to reject interpolation and take bisection
        cond1 = not (((3 * a + b) / 4 < s < b) or (b < s < (3 * a + b) / 4))
        cond2 = mflag and (abs(s - b) >= abs(b - c) / 2)
        cond3 = (not mflag) and (abs(s - b) >= abs(c - d) / 2)
        cond4 = mflag and (abs(b - c) < tol_x)
        cond5 = (not mflag) and (abs(c - d) < tol_x)

        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False

        fs = float(func(s))
        n_eval += 1

        d = c
        c = b
        fc = fb

        if fa * fs < 0.0:
            b = s
            fb = fs
        else:
            a = s
            fa = fs

        # Maintain |f(b)| <= |f(a)|
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa

    # Max iterations reached
    converged = abs(fb) <= tol_res
    return RootResult(
        b,
        fb,
        n_eval,
        max_iter,
        converged,
        "brent",
        (min(a, b), max(a, b)),
        f"Brent reached maximum iterations ({max_iter}). Final |R| = {abs(fb):.3e}.",
    )


def bisection_root(
    func: Callable[[float], float],
    a: float,
    b: float,
    fa: Optional[float] = None,
    fb: Optional[float] = None,
    tol_res: float = 1e-10,
    tol_x: float = 1e-14,
    max_iter: int = 100,
) -> RootResult:
    """Find root of func in [a, b] using bisection with strict residual enforcement.

    Args:
        func: Scalar residual function R(B).
        a: Left bracket endpoint.
        b: Right bracket endpoint.
        fa: Value of func(a) if already known.
        fb: Value of func(b) if already known.
        tol_res: Mandatory residual tolerance |R| <= tol_res.
        tol_x: Boundary position tolerance.
        max_iter: Maximum number of bisection iterations.

    Returns:
        RootResult with root, residual, and convergence status.
    """
    n_eval = 0
    if fa is None:
        fa = float(func(a))
        n_eval += 1
    if fb is None:
        fb = float(func(b))
        n_eval += 1

    if abs(fa) <= tol_res:
        return RootResult(a, fa, n_eval, 0, True, "bisection", (min(a, b), max(a, b)), "Root at left endpoint.")
    if abs(fb) <= tol_res:
        return RootResult(b, fb, n_eval, 0, True, "bisection", (min(a, b), max(a, b)), "Root at right endpoint.")

    if fa * fb > 0.0:
        return RootResult(
            b,
            fb,
            n_eval,
            0,
            False,
            "bisection",
            (min(a, b), max(a, b)),
            f"Invalid bracket: f(a)={fa} and f(b)={fb} have the same sign.",
        )

    left, right = (a, b) if a < b else (b, a)
    f_left, f_right = (fa, fb) if a < b else (fb, fa)

    best_x = left if abs(f_left) < abs(f_right) else right
    best_f = f_left if abs(f_left) < abs(f_right) else f_right

    for iteration in range(1, max_iter + 1):
        mid = 0.5 * (left + right)
        f_mid = float(func(mid))
        n_eval += 1

        if abs(f_mid) < abs(best_f):
            best_x = mid
            best_f = f_mid

        if abs(f_mid) <= tol_res:
            return RootResult(
                mid,
                f_mid,
                n_eval,
                iteration,
                True,
                "bisection",
                (left, right),
                f"Converged: |R| = {abs(f_mid):.3e} <= {tol_res:.3e}.",
            )

        if abs(right - left) <= tol_x:
            if abs(best_f) <= tol_res:
                return RootResult(
                    best_x,
                    best_f,
                    n_eval,
                    iteration,
                    True,
                    "bisection",
                    (left, right),
                    f"Converged at position tolerance with |R| = {abs(best_f):.3e} <= {tol_res:.3e}.",
                )
            else:
                return RootResult(
                    best_x,
                    best_f,
                    n_eval,
                    iteration,
                    False,
                    "bisection",
                    (left, right),
                    f"Bracket narrowed to {abs(right - left):.3e} <= tol_x={tol_x:.3e}, "
                    f"but residual |R| = {abs(best_f):.3e} exceeds tol_res={tol_res:.3e}. Rejected.",
                )

        if f_left * f_mid <= 0.0:
            right = mid
            f_right = f_mid
        else:
            left = mid
            f_left = f_mid

    converged = abs(best_f) <= tol_res
    return RootResult(
        best_x,
        best_f,
        n_eval,
        max_iter,
        converged,
        "bisection",
        (left, right),
        f"Bisection reached maximum iterations ({max_iter}). Final |R| = {abs(best_f):.3e}.",
    )


def solve_boundary_root(
    func: Callable[[float], float],
    B_guess: float,
    B_min: float = 1.0,
    B_max_init: float = 10.0,
    B_max_hard: float = 50.0,
    initial_step: float = 0.005,
    expansion_factor: float = 1.6,
    max_expansions: int = 50,
    tol_res: float = 1e-10,
    tol_b: float = 1e-14,
    method: str = "brent",
    max_iter: int = 100,
) -> RootResult:
    """Find the free boundary root B satisfying |R(B)| <= tol_res.

    Performs bounded bracket expansion around B_guess, followed by Brent's method
    (with automatic fallback to bisection if requested or if Brent fails).

    Args:
        func: Scalar residual function R(B).
        B_guess: Initial guess (preceding accepted boundary).
        B_min: Physical lower bound (1.0 for put).
        B_max_init: Initial upper search bound.
        B_max_hard: Maximum upper search bound limit.
        initial_step: Initial bracket step size.
        expansion_factor: Expansion factor for bracket search.
        max_expansions: Max bracket expansions allowed.
        tol_res: Residual tolerance (mandatory <= 1e-10).
        tol_b: Boundary position tolerance (default 1e-14).
        method: 'brent' (default) or 'bisection'.
        max_iter: Max iterations in root solver.

    Returns:
        RootResult with accepted root and diagnostics.
    """
    # 1. Expand bracket
    bracket = expand_bracket(
        func=func,
        x_start=B_guess,
        x_min=B_min,
        x_max_init=B_max_init,
        x_max_hard=B_max_hard,
        initial_step=initial_step,
        expansion_factor=expansion_factor,
        max_expansions=max_expansions,
        tol_res=tol_res,
    )

    if not bracket.bracket_found:
        return RootResult(
            root=B_guess,
            residual=bracket.fa,
            n_eval=bracket.n_eval,
            n_iter=0,
            converged=False,
            method=method,
            bracket=(bracket.a, bracket.b),
            message=f"Bracket search failed: {bracket.message}",
        )

    # If bracket expansion already found an exact root within tolerance
    if abs(bracket.fa) <= tol_res:
        return RootResult(
            root=bracket.a,
            residual=bracket.fa,
            n_eval=bracket.n_eval,
            n_iter=0,
            converged=True,
            method="bracket_expansion",
            bracket=(bracket.a, bracket.b),
            message="Accepted root found during bracket expansion.",
        )
    if abs(bracket.fb) <= tol_res:
        return RootResult(
            root=bracket.b,
            residual=bracket.fb,
            n_eval=bracket.n_eval,
            n_iter=0,
            converged=True,
            method="bracket_expansion",
            bracket=(bracket.a, bracket.b),
            message="Accepted root found during bracket expansion.",
        )

    # 2. Run selected root solver
    if method == "brent":
        res = brent_root(
            func=func,
            a=bracket.a,
            b=bracket.b,
            fa=bracket.fa,
            fb=bracket.fb,
            tol_res=tol_res,
            tol_x=tol_b,
            max_iter=max_iter,
        )
        total_eval = bracket.n_eval + res.n_eval  # Endpoints were supplied without reevaluation
        if res.converged:
            return RootResult(
                root=res.root,
                residual=res.residual,
                n_eval=total_eval,
                n_iter=res.n_iter,
                converged=True,
                method="brent",
                bracket=res.bracket,
                message=res.message,
            )
        # Fallback to bisection if Brent did not converge
        res_bis = bisection_root(
            func=func,
            a=bracket.a,
            b=bracket.b,
            fa=bracket.fa,
            fb=bracket.fb,
            tol_res=tol_res,
            tol_x=tol_b,
            max_iter=max_iter,
        )
        return RootResult(
            root=res_bis.root,
            residual=res_bis.residual,
            n_eval=bracket.n_eval + res.n_eval + res_bis.n_eval,
            n_iter=res.n_iter + res_bis.n_iter,
            converged=res_bis.converged,
            method="bisection_fallback",
            bracket=res_bis.bracket,
            message=f"Brent failed ({res.message}); Bisection: {res_bis.message}",
        )
    elif method == "bisection":
        res = bisection_root(
            func=func,
            a=bracket.a,
            b=bracket.b,
            fa=bracket.fa,
            fb=bracket.fb,
            tol_res=tol_res,
            tol_x=tol_b,
            max_iter=max_iter,
        )
        return RootResult(
            root=res.root,
            residual=res.residual,
            n_eval=bracket.n_eval + res.n_eval,
            n_iter=res.n_iter,
            converged=res.converged,
            method="bisection",
            bracket=res.bracket,
            message=res.message,
        )
    else:
        raise ValueError(f"Unknown root-finding method: {method}")
