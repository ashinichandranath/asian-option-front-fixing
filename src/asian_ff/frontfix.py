"""
American Put Front-Fixing PDE Solver with Midpoint Crank-Nicolson and Free-Boundary Root Solve (Milestone 12).

Solves the front-fixed continuation PDE for the American floating-strike put option:
    w_t + a(x) w_xx + c_p(x) w_x = 0,
on the fixed domain x in [0, 1] marching backward in calendar time from handover time t_h
down to near-inception time t_min.

Coordinate and Coefficient Definitions:
    Physical similarity coordinate: xi = A / S.
    Front-fixing coordinate:        x = xi / B(t) in [0, 1].
    Free boundary:                  B(t) is the early-exercise boundary (xi = B(t) <-> x = 1).
    Calendar-time step:             dt = t_old - t_new > 0 (marching backward).
    Midpoint calendar time:         t_mid = (t_old + t_new) / 2.
    Midpoint boundary:              B_mid = (B_old + B_trial) / 2.
    Midpoint boundary derivative:   Bdot_mid = (B_old - B_trial) / dt.
    Diffusion coefficient:          a(x) = 0.5 * sigma^2 * x^2.
    Convection coefficient:         c_p(x) = 1 / (t_mid * B_mid) - x * (1 / t_mid + r + Bdot_mid / B_mid).

Boundary Conventions:
  - At x = 0: Degenerate PDE row (a(0) = 0, c_p(0) = 1 / (t_mid * B_mid) > 0):
        (L_mid w)_0 = c_p(0) * (w_1 - w_0) / dx.
    No artificial Dirichlet value is imposed.
  - At x = 1: Prescribed Dirichlet value w(1, t) = B(t) - 1:
        w_old(1) = B_old - 1,
        w_new(1) = B_trial - 1.
    Both boundary contributions enter the neighboring CN equation at node N - 1.

Smooth-Pasting Condition and Residual:
    Physical condition:  u_xi(B(t), t) = 1.
    Mapped condition:    w_x(1, t) = B(t).
    Discrete residual:   R(B_trial) = (3 * w_N - 4 * w_{N-1} + w_{N-2}) / (2 * dx) - B_trial.
    Root search accepts B_trial iff |R(B_trial)| <= 1e-10.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from .grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from .linalg import solve_tridiagonal
from .options import PutSpec
from .params import GridParams, ModelParams, validate_params
from .rootfind import RootResult, solve_boundary_root


@dataclass(frozen=True)
class FrontFixOperator:
    """Tridiagonal spatial operator L_mid for front-fixed put continuation PDE."""

    lower: np.ndarray       # shape (N,), entry lower[i-1] is L_{i, i-1} for i = 1..N
    main: np.ndarray        # shape (N+1,), entry main[i] is L_{i, i} for i = 0..N
    upper: np.ndarray       # shape (N,), entry upper[i] is L_{i, i+1} for i = 0..N-1
    dx: float
    x_grid: np.ndarray
    t_mid: float
    B_mid: float
    Bdot_mid: float
    sigma: float
    r: float
    scheme: str = "continuous"
    upwind_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    added_diffusion: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    @property
    def num_nodes(self) -> int:
        return len(self.main)

    @property
    def upwind_fraction(self) -> float:
        """Fraction of interior nodes using generator upwinding or added diffusion."""
        if len(self.upwind_mask) == 0:
            return 0.0
        return float(np.mean(self.upwind_mask))

    @property
    def max_added_diffusion(self) -> float:
        """Maximum added numerical diffusion max(0, |c|*dx/2 - a) across interior nodes."""
        if len(self.added_diffusion) == 0:
            return 0.0
        return float(np.max(self.added_diffusion))

    def row_sums(self) -> np.ndarray:
        """Compute row sums of the tridiagonal matrix."""
        N = len(self.main) - 1
        sums = np.zeros(N + 1, dtype=np.float64)
        sums[0] = self.main[0] + self.upper[0]
        sums[1:N] = self.lower[: N - 1] + self.main[1:N] + self.upper[1:N]
        sums[N] = self.lower[N - 1] + self.main[N]
        return sums

    def matvec(self, w: np.ndarray) -> np.ndarray:
        """Matrix-vector product L_mid * w."""
        w_arr = np.asarray(w, dtype=np.float64)
        if len(w_arr) != self.num_nodes:
            raise ValueError(f"Vector length {len(w_arr)} does not match operator size {self.num_nodes}")
        N = self.num_nodes - 1
        res = np.zeros(self.num_nodes, dtype=np.float64)
        res[0] = self.main[0] * w_arr[0] + self.upper[0] * w_arr[1]
        res[1:N] = (
            self.lower[: N - 1] * w_arr[: N - 1]
            + self.main[1:N] * w_arr[1:N]
            + self.upper[1:N] * w_arr[2 : N + 1]
        )
        res[N] = self.lower[N - 1] * w_arr[N - 1] + self.main[N] * w_arr[N]
        return res

    def to_dense(self) -> np.ndarray:
        """Construct full dense (N+1, N+1) matrix for verification."""
        n = self.num_nodes
        mat = np.zeros((n, n), dtype=np.float64)
        np.fill_diagonal(mat, self.main)
        np.fill_diagonal(mat[1:, :-1], self.lower)
        np.fill_diagonal(mat[:-1, 1:], self.upper)
        return mat


def assemble_put_frontfix_operator(
    x_grid: np.ndarray,
    t_mid: float,
    B_mid: float,
    Bdot_mid: float,
    sigma: float,
    r: float,
    scheme: str = "continuous",
) -> FrontFixOperator:
    """Assemble tridiagonal spatial operator L_mid for front-fixed American put PDE.

    Args:
        x_grid: Uniform spatial grid on [0, 1] of length N + 1.
        t_mid: Midpoint calendar time (t_mid > 0).
        B_mid: Midpoint free boundary position (B_mid >= 1.0).
        Bdot_mid: Midpoint calendar-time derivative dB/dt (sign preserved).
        sigma: Volatility (sigma > 0).
        r: Risk-free rate (r >= 0).
        scheme: Discretization scheme ('continuous', 'continuous_hybrid', 'hybrid', 'centered', 'upwind').

    Returns:
        FrontFixOperator containing lower, main, upper diagonals and diagnostics.
    """
    if isinstance(t_mid, bool) or not isinstance(t_mid, (int, float)) or not math.isfinite(t_mid) or t_mid <= 0.0:
        raise ValueError(f"t_mid must be a finite positive number, got {t_mid}")
    if isinstance(B_mid, bool) or not isinstance(B_mid, (int, float)) or not math.isfinite(B_mid) or B_mid < 1.0:
        raise ValueError(f"B_mid must be a finite number >= 1.0, got {B_mid}")
    if isinstance(Bdot_mid, bool) or not isinstance(Bdot_mid, (int, float)) or not math.isfinite(Bdot_mid):
        raise ValueError(f"Bdot_mid must be a finite real number, got {Bdot_mid}")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be a finite positive number, got {sigma}")
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r < 0.0:
        raise ValueError(f"r must be a finite non-negative number, got {r}")

    if not isinstance(x_grid, np.ndarray) or x_grid.ndim != 1 or len(x_grid) < 3:
        raise ValueError("x_grid must be a 1D NumPy array with at least 3 nodes.")
    if not np.all(np.isfinite(x_grid)):
        raise ValueError("x_grid must contain finite values.")

    diffs = np.diff(x_grid)
    dx = float(diffs[0])
    if dx <= 0.0 or not np.all(diffs > 0.0):
        raise ValueError("x_grid must be strictly increasing with positive spacing dx > 0.")
    if not np.allclose(diffs, dx, rtol=1e-10, atol=1e-12):
        raise ValueError("x_grid must be uniformly spaced.")
    if not math.isclose(x_grid[0], 0.0, abs_tol=1e-12) or not math.isclose(x_grid[-1], 1.0, abs_tol=1e-12):
        raise ValueError(f"x_grid must span exactly [0.0, 1.0], got [{x_grid[0]}, {x_grid[-1]}]")

    num_nodes = len(x_grid)
    N = num_nodes - 1
    dx2 = dx * dx

    lower = np.zeros(N, dtype=np.float64)
    main = np.zeros(num_nodes, dtype=np.float64)
    upper = np.zeros(N, dtype=np.float64)
    upwind_mask = np.zeros(N - 1, dtype=bool)
    added_diff = np.zeros(N - 1, dtype=np.float64)

    # 1. Row 0: Degenerate PDE row at x = 0
    # a(0) = 0, c_p(0) = 1.0 / (t_mid * B_mid) > 0.
    # Discretization: (L_mid w)_0 = c_p(0) * (w_1 - w_0) / dx.
    c_p_0 = 1.0 / (t_mid * B_mid)
    main[0] = -c_p_0 / dx
    upper[0] = c_p_0 / dx

    # 2. Interior rows 1 <= j <= N - 1
    x_int = x_grid[1:N]
    a_int = 0.5 * (sigma**2) * (x_int**2)
    c_p_int = (1.0 / (t_mid * B_mid)) - x_int * (1.0 / t_mid + r + Bdot_mid / B_mid)

    for idx, (x_j, a_j, c_j) in enumerate(zip(x_int, a_int, c_p_int)):
        row = idx + 1
        if scheme in ("continuous", "continuous_hybrid"):
            # Continuous spatial scheme (NIST FiPy positive-coefficient formulation):
            # s = max(a / dx^2 - |c| / (2 * dx), 0)
            # k_minus = s + max(-c, 0) / dx
            # k_plus  = s + max(c, 0) / dx
            # k_zero  = -(k_minus + k_plus)
            # Guaranteeing k_minus, k_plus >= 0 without subtraction roundoff.
            # Equivalently: a_eff = max(a, |c| * dx / 2) with centered convection and effective diffusion.
            a_eff = max(a_j, abs(c_j) * dx / 2.0)
            delta_a = a_eff - a_j
            added_diff[idx] = delta_a
            upwind_mask[idx] = (delta_a > 1e-15)

            s_j = max(a_j / dx2 - abs(c_j) / (2.0 * dx), 0.0)
            k_minus = s_j + max(-c_j, 0.0) / dx
            k_plus = s_j + max(c_j, 0.0) / dx
            lower[row - 1] = k_minus
            upper[row] = k_plus
            main[row] = -(k_minus + k_plus)

        elif scheme == "hybrid":
            # Original discontinuous switching scheme (retained for diagnostics/comparison)
            centered_lower_offdiag = a_j / dx2 - abs(c_j) / (2.0 * dx)
            peclet_ok = (centered_lower_offdiag >= 0.0)
            if peclet_ok:
                lower[row - 1] = a_j / dx2 - c_j / (2.0 * dx)
                upper[row] = a_j / dx2 + c_j / (2.0 * dx)
                main[row] = -(lower[row - 1] + upper[row])
                upwind_mask[idx] = False
                added_diff[idx] = 0.0
            else:
                if c_j >= 0.0:
                    lower[row - 1] = a_j / dx2
                    upper[row] = a_j / dx2 + c_j / dx
                else:
                    lower[row - 1] = a_j / dx2 - c_j / dx
                    upper[row] = a_j / dx2
                main[row] = -(lower[row - 1] + upper[row])
                upwind_mask[idx] = True
                added_diff[idx] = max(0.0, abs(c_j) * dx / 2.0 - a_j)

        elif scheme == "centered":
            lower[row - 1] = a_j / dx2 - c_j / (2.0 * dx)
            upper[row] = a_j / dx2 + c_j / (2.0 * dx)
            main[row] = -(lower[row - 1] + upper[row])
            upwind_mask[idx] = False
            added_diff[idx] = 0.0

        elif scheme == "upwind":
            if c_j >= 0.0:
                lower[row - 1] = a_j / dx2
                upper[row] = a_j / dx2 + c_j / dx
            else:
                lower[row - 1] = a_j / dx2 - c_j / dx
                upper[row] = a_j / dx2
            main[row] = -(lower[row - 1] + upper[row])
            upwind_mask[idx] = True
            added_diff[idx] = max(0.0, abs(c_j) * dx / 2.0 - a_j)

        else:
            raise ValueError(f"Unknown scheme: {scheme}")

    # 3. Row N: Upper boundary row at x = 1 (reserved for Dirichlet data w(1) = B - 1)
    # Zero row; Dirichlet conditions are applied in the neighboring CN equation
    lower[N - 1] = 0.0
    main[N] = 0.0

    return FrontFixOperator(
        lower=lower,
        main=main,
        upper=upper,
        dx=dx,
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme=scheme,
        upwind_mask=upwind_mask,
        added_diffusion=added_diff,
    )


def solve_put_trial_step(
    w_old: np.ndarray,
    t_old: float,
    t_new: float,
    B_old: float,
    B_trial: float,
    x_grid: np.ndarray,
    sigma: float,
    r: float,
    scheme: str = "continuous",
) -> Tuple[np.ndarray, float, float, FrontFixOperator]:
    """Solve one Crank-Nicolson trial step for a candidate boundary B_trial.

    Args:
        w_old: Solution profile on x_grid at t_old of length N + 1.
        t_old: Calendar time at start of step (t_old > t_new).
        t_new: Calendar time at end of step (t_new < t_old).
        B_old: Accepted free boundary at t_old.
        B_trial: Candidate free boundary at t_new (B_trial >= 1.0).
        x_grid: Uniform grid on [0, 1] of length N + 1.
        sigma: Volatility.
        r: Risk-free rate.
        scheme: Spatial discretization scheme ('continuous', 'continuous_hybrid', 'hybrid', 'centered', 'upwind').

    Returns:
        w_trial: Computed solution profile of length N + 1 at t_new.
        residual: Discrete smooth-pasting residual R(B_trial).
        lin_residual: L_infinity norm of tridiagonal linear solve residual.
        L_mid: Assembled midpoint spatial operator.
    """
    if t_new >= t_old:
        raise ValueError(f"Backward marching requires t_new < t_old: got t_new={t_new}, t_old={t_old}")
    if B_trial < 1.0:
        raise ValueError(f"Put boundary B_trial must be >= 1.0, got {B_trial}")

    w_old_f64 = np.asarray(w_old, dtype=np.float64).copy()
    num_nodes = len(x_grid)
    N = num_nodes - 1
    if len(w_old_f64) != num_nodes:
        raise ValueError(f"w_old length ({len(w_old_f64)}) does not match x_grid ({num_nodes})")

    dt = float(t_old - t_new)
    t_mid = 0.5 * (t_old + t_new)
    B_mid = 0.5 * (B_old + B_trial)
    Bdot_mid = (B_old - B_trial) / dt  # Calendar-time derivative

    # Boundary values at x = 1
    g_old = B_old - 1.0
    g_new = B_trial - 1.0

    # Build operator at midpoint
    L_mid = assemble_put_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme=scheme,
    )

    # Unknowns are w_trial[0..N-1] (system size N)
    # Left-hand matrix A = I - (dt/2) * L_mid for rows 0..N-1
    A_main = 1.0 - 0.5 * dt * L_mid.main[:N]
    A_lower = -0.5 * dt * L_mid.lower[: N - 1]
    A_upper = -0.5 * dt * L_mid.upper[: N - 1]

    # Right-hand side vector rhs = (I + (dt/2) * L_mid) * w_old for rows 0..N-1
    rhs = np.zeros(N, dtype=np.float64)

    # Row 0: Degenerate PDE row
    rhs[0] = (1.0 + 0.5 * dt * L_mid.main[0]) * w_old_f64[0] + (0.5 * dt * L_mid.upper[0]) * w_old_f64[1]

    # Interior rows 1..N-2
    if N > 2:
        rhs[1 : N - 1] = (
            (0.5 * dt * L_mid.lower[: N - 2]) * w_old_f64[: N - 2]
            + (1.0 + 0.5 * dt * L_mid.main[1 : N - 1]) * w_old_f64[1 : N - 1]
            + (0.5 * dt * L_mid.upper[1 : N - 1]) * w_old_f64[2:N]
        )

    # Row N-1: Neighboring equation to upper boundary at node N
    rhs[N - 1] = (
        (0.5 * dt * L_mid.lower[N - 2]) * w_old_f64[N - 2]
        + (1.0 + 0.5 * dt * L_mid.main[N - 1]) * w_old_f64[N - 1]
        + (0.5 * dt * L_mid.upper[N - 1]) * g_old
    )

    # Add new boundary value contribution from w_trial[N] = g_new:
    # -0.5 * dt * L_mid.upper[N - 1] * g_new moved to RHS adds +0.5 * dt * L_mid.upper[N - 1] * g_new
    rhs[N - 1] += 0.5 * dt * L_mid.upper[N - 1] * g_new

    # Solve N x N tridiagonal system
    w_new_int = solve_tridiagonal(A_lower, A_main, A_upper, rhs)

    # Measure linear solve residual ||A * w_new_int - rhs||_inf
    Ax = np.zeros(N, dtype=np.float64)
    Ax[0] = A_main[0] * w_new_int[0] + A_upper[0] * w_new_int[1]
    if N > 2:
        Ax[1 : N - 1] = (
            A_lower[: N - 2] * w_new_int[: N - 2]
            + A_main[1 : N - 1] * w_new_int[1 : N - 1]
            + A_upper[1 : N - 1] * w_new_int[2:N]
        )
    Ax[N - 1] = A_lower[N - 2] * w_new_int[N - 2] + A_main[N - 1] * w_new_int[N - 1]
    lin_residual = float(np.max(np.abs(Ax - rhs)))

    # Assemble full solution vector of length N + 1
    w_trial = np.zeros(num_nodes, dtype=np.float64)
    w_trial[:N] = w_new_int
    w_trial[N] = g_new

    # Evaluate discrete smooth-pasting residual:
    # R(B_trial) = (3 * w_N - 4 * w_{N-1} + w_{N-2}) / (2 * dx) - B_trial
    dx = L_mid.dx
    d_fd = (3.0 * w_trial[N] - 4.0 * w_trial[N - 1] + w_trial[N - 2]) / (2.0 * dx)
    residual = float(d_fd - B_trial)

    return w_trial, residual, lin_residual, L_mid


class PutStepSolver:
    """Manages trial boundary evaluations and caching for a single time step."""

    def __init__(
        self,
        w_old: np.ndarray,
        t_old: float,
        t_new: float,
        B_old: float,
        x_grid: np.ndarray,
        sigma: float,
        r: float,
        scheme: str = "continuous",
    ):
        self.w_old = w_old
        self.t_old = t_old
        self.t_new = t_new
        self.B_old = B_old
        self.x_grid = x_grid
        self.sigma = sigma
        self.r = r
        self.scheme = scheme

        # Evaluation cache: B_trial -> (w_trial, R, lin_residual, L_mid)
        self.cache: Dict[float, Tuple[np.ndarray, float, float, FrontFixOperator]] = {}

    def residual_func(self, B_trial: float) -> float:
        """Evaluate trial boundary residual, caching solution profile."""
        if B_trial in self.cache:
            return self.cache[B_trial][1]

        w_trial, res, lin_res, L_op = solve_put_trial_step(
            w_old=self.w_old,
            t_old=self.t_old,
            t_new=self.t_new,
            B_old=self.B_old,
            B_trial=B_trial,
            x_grid=self.x_grid,
            sigma=self.sigma,
            r=self.r,
            scheme=self.scheme,
        )
        self.cache[B_trial] = (w_trial, res, lin_res, L_op)
        return res

    def solve_boundary(
        self,
        tol_res: float = 1e-10,
        tol_b: float = 1e-14,
        method: str = "brent",
        max_iter: int = 100,
    ) -> Tuple[float, np.ndarray, RootResult, FrontFixOperator]:
        """Find accepted free boundary root B_new and return cached profile."""
        root_res = solve_boundary_root(
            func=self.residual_func,
            B_guess=self.B_old,
            B_min=1.0,
            tol_res=tol_res,
            tol_b=tol_b,
            method=method,
            max_iter=max_iter,
        )

        if not root_res.converged:
            # Step failed root tolerance
            w_fallback = self.cache[root_res.root][0] if root_res.root in self.cache else self.w_old
            L_fallback = self.cache[root_res.root][3] if root_res.root in self.cache else None
            return root_res.root, w_fallback, root_res, L_fallback

        # Retrieve profile directly from cache (never recomputed)
        if root_res.root not in self.cache:
            # In case the exact root was returned by expansion without caching
            self.residual_func(root_res.root)

        w_acc, _, _, L_acc = self.cache[root_res.root]
        return root_res.root, w_acc, root_res, L_acc


@dataclass(frozen=True)
class PutStepDiagnostics:
    """Discrete diagnostics for an accepted front-fixing time step."""

    t: float
    B: float
    dx: float
    obstacle_violation: float
    nonnegativity_violation: float
    slope_lower_violation: float
    slope_upper_violation: float
    convexity_violation: float
    smooth_pasting_residual: float
    linear_residual: float
    theoretical_curvature: float
    discrete_curvature: float
    curvature_residual: float
    upwind_fraction: float
    max_added_diffusion: float = 0.0


def compute_put_discrete_diagnostics(
    w: np.ndarray,
    x_grid: np.ndarray,
    B: float,
    t: float,
    sigma: float,
    r: float,
    lin_res: float = 0.0,
    upwind_frac: float = 0.0,
    max_added_diff: float = 0.0,
) -> PutStepDiagnostics:
    """Compute discrete diagnostic metrics on the computed front-fixing solution."""
    N = len(x_grid) - 1
    dx = float(x_grid[1] - x_grid[0])

    # 1. Obstacle violation: w(x) >= x * B - 1
    # Physical payoff is xi - 1 = x * B - 1
    payoff_mapped = x_grid * B - 1.0
    obst_viol = float(np.max(np.maximum(payoff_mapped - w, 0.0)))

    # 2. Nonnegativity violation: w(x) >= 0
    nonneg_viol = float(np.max(np.maximum(-w, 0.0)))

    # 3. Slope bounds: 0 <= w_x(x) <= B
    diff_w = np.diff(w) / dx
    slope_lower_viol = float(np.max(np.maximum(-diff_w, 0.0)))
    slope_upper_viol = float(np.max(np.maximum(diff_w - B, 0.0)))

    # 4. Convexity: w_xx(x) >= 0
    # Discrete second differences on interior nodes 1..N-1
    d2_w = (w[2 : N + 1] - 2.0 * w[1:N] + w[: N - 1]) / (dx * dx)
    convex_viol = float(np.max(np.maximum(-d2_w, 0.0)))

    # 5. Smooth-pasting residual
    d_fd = (3.0 * w[N] - 4.0 * w[N - 1] + w[N - 2]) / (2.0 * dx)
    sp_res = float(abs(d_fd - B))

    # 6. Boundary curvature consistency diagnostic
    # Theoretical curvature: kappa = 2 / (sigma^2 * B^2) * [(B - 1) / t + r * B]
    theo_curv = (2.0 / (sigma**2 * B**2)) * ((B - 1.0) / t + r * B)
    # Discrete boundary curvature in physical coordinate xi:
    # u_xixi(B) = (1 / B^2) * w_xx(1)
    # 4-point backward formula for w_xx(1): (2*w_N - 5*w_{N-1} + 4*w_{N-2} - w_{N-3}) / dx^2
    if N >= 3:
        w_xx_1 = (2.0 * w[N] - 5.0 * w[N - 1] + 4.0 * w[N - 2] - w[N - 3]) / (dx * dx)
    else:
        w_xx_1 = (w[N] - 2.0 * w[N - 1] + w[N - 2]) / (dx * dx)
    disc_curv = float(w_xx_1 / (B**2))
    curv_res = float(abs(disc_curv - theo_curv))

    return PutStepDiagnostics(
        t=float(t),
        B=float(B),
        dx=dx,
        obstacle_violation=obst_viol,
        nonnegativity_violation=nonneg_viol,
        slope_lower_violation=slope_lower_viol,
        slope_upper_violation=slope_upper_viol,
        convexity_violation=convex_viol,
        smooth_pasting_residual=sp_res,
        linear_residual=float(lin_res),
        theoretical_curvature=float(theo_curv),
        discrete_curvature=disc_curv,
        curvature_residual=curv_res,
        upwind_fraction=float(upwind_frac),
        max_added_diffusion=float(max_added_diff),
    )


@dataclass(frozen=True)
class PutFrontFixResult:
    """Complete results from the American Put front-fixing stage."""

    time_nodes: np.ndarray
    boundary_history: np.ndarray
    profile_history: List[np.ndarray]
    value_at_xi_1_history: np.ndarray
    target_time: float
    target_inception_value: Optional[float]
    last_accepted_time: float
    last_accepted_value: float
    diagnostics: List[PutStepDiagnostics]
    root_results: List[RootResult]
    num_retries: int
    num_subdivisions: int
    settings: Dict[str, Any]
    is_complete: bool = True
    failed_subinterval: Optional[Tuple[float, float]] = None
    failure_message: Optional[str] = None

    @property
    def near_inception_value(self) -> Optional[float]:
        """Alias for backward compatibility. Returns target_inception_value (None if incomplete)."""
        return self.target_inception_value

    @property
    def failure_time(self) -> Optional[float]:
        """Alias for backward compatibility."""
        if not self.is_complete:
            return self.last_accepted_time
        return None


def march_put_frontfix(
    w_initial: np.ndarray,
    B_initial: float,
    t_grid: np.ndarray,
    x_grid: np.ndarray,
    sigma: float,
    r: float,
    tol_res: float = 1e-10,
    tol_b: float = 1e-14,
    tol_lin: float = 1e-10,
    tol_obs: float = 1e-8,
    tol_nonneg: float = 1e-8,
    tol_slope: float = 1e-8,
    tol_conv: float = 1e-8,
    max_subdivision_levels: int = 3,
    scheme: str = "continuous",
    catch_failure: bool = False,
) -> PutFrontFixResult:
    """March American Put front-fixing solver backward in calendar time.

    Args:
        w_initial: Initial profile at t_grid[0] (e.g. t_h from handover transfer).
        B_initial: Initial free boundary B_0 at t_grid[0].
        t_grid: Array of time nodes in strictly decreasing order [t_h, ..., t_min].
        x_grid: Uniform spatial grid on [0, 1].
        sigma: Volatility.
        r: Risk-free rate.
        tol_res: Mandatory residual tolerance (|R| <= 1e-10).
        tol_b: Boundary position tolerance.
        tol_lin: Value-scaled linear system residual tolerance.
        tol_obs: Maximum allowed obstacle violation.
        tol_nonneg: Maximum allowed non-negativity violation.
        tol_slope: Maximum allowed slope bounds violation.
        tol_conv: Maximum allowed convexity violation.
        max_subdivision_levels: Maximum allowed retry subdivision depth (default 3).
        scheme: Spatial scheme ('continuous', 'continuous_hybrid', 'hybrid', 'centered', 'upwind').
        catch_failure: If True, record incomplete result rather than raising on failure.

    Returns:
        PutFrontFixResult with complete histories, diagnostics, and near-inception value.
    """
    if len(t_grid) < 2:
        raise ValueError("t_grid must contain at least 2 time nodes.")
    if not np.all(np.isfinite(t_grid)):
        raise ValueError("All time nodes in t_grid must be finite numbers.")
    if np.any(t_grid <= 0.0):
        raise ValueError("All time nodes in t_grid must be strictly positive.")
    if not np.all(np.diff(t_grid) < 0.0):
        raise ValueError("t_grid must be strictly decreasing in calendar time.")

    total_retries = 0
    total_subdivisions = 0

    # Initial state
    current_w = np.asarray(w_initial, dtype=np.float64).copy()
    current_B = float(B_initial)
    current_t = float(t_grid[0])

    time_nodes = [current_t]
    boundary_history = [current_B]
    profile_history = [current_w.copy()]

    # Initial diagnostic at handover
    init_diag = compute_put_discrete_diagnostics(
        w=current_w,
        x_grid=x_grid,
        B=current_B,
        t=current_t,
        sigma=sigma,
        r=r,
    )
    diagnostics_list = [init_diag]
    root_results_list: List[RootResult] = []

    # Value at xi = 1: x = 1 / B(t)
    def interpolate_at_xi_1(w_vec: np.ndarray, B_val: float) -> float:
        x_target = 1.0 / B_val
        if x_target >= 1.0:
            return float(B_val - 1.0)
        # Linear interpolation on uniform x_grid
        dx = x_grid[1] - x_grid[0]
        idx = int(math.floor(x_target / dx))
        idx = max(0, min(len(x_grid) - 2, idx))
        x_left = x_grid[idx]
        weight = (x_target - x_left) / dx
        return float((1.0 - weight) * w_vec[idx] + weight * w_vec[idx + 1])

    val_xi_1_history = [interpolate_at_xi_1(current_w, current_B)]

    # Recursive step advancement with retry subdivision
    def advance_interval(
        w_start: np.ndarray,
        B_start: float,
        t_start: float,
        t_end: float,
        subdiv_level: int,
    ) -> Tuple[np.ndarray, float, List[float], List[float], List[np.ndarray], List[PutStepDiagnostics], List[RootResult]]:
        nonlocal total_retries, total_subdivisions

        solver = PutStepSolver(
            w_old=w_start,
            t_old=t_start,
            t_new=t_end,
            B_old=B_start,
            x_grid=x_grid,
            sigma=sigma,
            r=r,
            scheme=scheme,
        )

        try:
            B_new, w_new, r_res, L_op = solver.solve_boundary(
                tol_res=tol_res,
                tol_b=tol_b,
                method="brent",
            )

            # Verification of convergence and solution checks
            if not r_res.converged or abs(r_res.residual) > tol_res:
                raise RuntimeError(
                    f"Boundary root search failed on [{t_end:.6f}, {t_start:.6f}]: {r_res.message} (residual={r_res.residual:.2e})"
                )

            if not math.isfinite(B_new) or B_new < 1.0:
                raise RuntimeError(f"Non-finite or invalid boundary value B_new={B_new} on [{t_end:.6f}, {t_start:.6f}]")

            if not np.all(np.isfinite(w_new)):
                raise RuntimeError(f"Non-finite solution vector on [{t_end:.6f}, {t_start:.6f}]")

            # Check linear solve residual (value-scaled)
            lin_res_abs = solver.cache[B_new][2] if B_new in solver.cache else 0.0
            w_max = float(np.max(np.abs(w_new)))
            lin_res_scaled = lin_res_abs / (1.0 + w_max)
            if lin_res_scaled > tol_lin:
                raise RuntimeError(
                    f"Linear solver residual failed on [{t_end:.6f}, {t_start:.6f}]: scaled residual {lin_res_scaled:.2e} > {tol_lin:.2e}"
                )

            # Compute discrete diagnostics
            upw_frac = L_op.upwind_fraction if L_op is not None else 0.0
            max_diff = L_op.max_added_diffusion if L_op is not None else 0.0
            diag = compute_put_discrete_diagnostics(
                w=w_new,
                x_grid=x_grid,
                B=B_new,
                t=t_end,
                sigma=sigma,
                r=r,
                lin_res=lin_res_scaled,
                upwind_frac=upw_frac,
                max_added_diff=max_diff,
            )

            # Enforce physical and shape constraints
            if diag.obstacle_violation > tol_obs:
                raise RuntimeError(
                    f"Obstacle violation on [{t_end:.6f}, {t_start:.6f}]: {diag.obstacle_violation:.2e} > {tol_obs:.2e}"
                )
            if diag.nonnegativity_violation > tol_nonneg:
                raise RuntimeError(
                    f"Nonnegativity violation on [{t_end:.6f}, {t_start:.6f}]: {diag.nonnegativity_violation:.2e} > {tol_nonneg:.2e}"
                )
            if diag.slope_lower_violation > tol_slope or diag.slope_upper_violation > tol_slope:
                viol = max(diag.slope_lower_violation, diag.slope_upper_violation)
                raise RuntimeError(
                    f"Slope bounds violation on [{t_end:.6f}, {t_start:.6f}]: {viol:.2e} > {tol_slope:.2e}"
                )
            if diag.convexity_violation > tol_conv:
                raise RuntimeError(
                    f"Convexity violation on [{t_end:.6f}, {t_start:.6f}]: {diag.convexity_violation:.2e} > {tol_conv:.2e}"
                )

            return w_new, B_new, [t_end], [B_new], [w_new], [diag], [r_res]

        except RuntimeError as err:
            total_retries += 1
            if subdiv_level >= max_subdivision_levels:
                raise RuntimeError(
                    f"Front-fixing marching failed: root search / solution checks failed on interval "
                    f"[{t_end:.6f}, {t_start:.6f}] after reaching maximum subdivision depth "
                    f"{max_subdivision_levels}. Error: {err}"
                )

            total_subdivisions += 1
            t_half = 0.5 * (t_start + t_end)

            # First half-step: t_start -> t_half
            w_half, B_half, times_1, bounds_1, profs_1, diags_1, roots_1 = advance_interval(
                w_start=w_start,
                B_start=B_start,
                t_start=t_start,
                t_end=t_half,
                subdiv_level=subdiv_level + 1,
            )

            # Second half-step: t_half -> t_end
            w_final, B_final, times_2, bounds_2, profs_2, diags_2, roots_2 = advance_interval(
                w_start=w_half,
                B_start=B_half,
                t_start=t_half,
                t_end=t_end,
                subdiv_level=subdiv_level + 1,
            )

            return (
                w_final,
                B_final,
                times_1 + times_2,
                bounds_1 + bounds_2,
                profs_1 + profs_2,
                diags_1 + diags_2,
                roots_1 + roots_2,
            )

    # March through target nominal time grid
    is_complete = True
    failure_message = None
    failed_subinterval = None

    for k in range(len(t_grid) - 1):
        t_start = t_grid[k]
        t_end = t_grid[k + 1]

        try:
            current_w, current_B, step_times, step_bounds, step_profs, step_diags, step_roots = advance_interval(
                w_start=current_w,
                B_start=current_B,
                t_start=t_start,
                t_end=t_end,
                subdiv_level=0,
            )

            for s_t, s_B, s_w, s_d, s_r in zip(step_times, step_bounds, step_profs, step_diags, step_roots):
                time_nodes.append(s_t)
                boundary_history.append(s_B)
                profile_history.append(s_w.copy())
                diagnostics_list.append(s_d)
                root_results_list.append(s_r)
                val_xi_1_history.append(interpolate_at_xi_1(s_w, s_B))
        except RuntimeError as err:
            if not catch_failure:
                raise
            is_complete = False
            failure_message = str(err)
            failed_subinterval = (float(t_start), float(t_end))
            break

    target_time = float(t_grid[-1])
    last_acc_time = float(time_nodes[-1])
    last_acc_val = float(val_xi_1_history[-1])
    target_inc_val = last_acc_val if is_complete else None

    return PutFrontFixResult(
        time_nodes=np.array(time_nodes, dtype=np.float64),
        boundary_history=np.array(boundary_history, dtype=np.float64),
        profile_history=profile_history,
        value_at_xi_1_history=np.array(val_xi_1_history, dtype=np.float64),
        target_time=target_time,
        target_inception_value=target_inc_val,
        last_accepted_time=last_acc_time,
        last_accepted_value=last_acc_val,
        diagnostics=diagnostics_list,
        root_results=root_results_list,
        num_retries=total_retries,
        num_subdivisions=total_subdivisions,
        settings={
            "sigma": sigma,
            "r": r,
            "tol_res": tol_res,
            "tol_b": tol_b,
            "tol_lin": tol_lin,
            "tol_obs": tol_obs,
            "tol_nonneg": tol_nonneg,
            "tol_slope": tol_slope,
            "tol_conv": tol_conv,
            "scheme": scheme,
            "max_subdivision_levels": max_subdivision_levels,
        },
        is_complete=is_complete,
        failed_subinterval=failed_subinterval,
        failure_message=failure_message,
    )
