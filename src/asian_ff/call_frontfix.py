"""
American Call Front-Fixing PDE Solver with Reciprocal Transformation and Smooth-Pasting Solve (Milestone 13).

Solves the front-fixed continuation PDE for the American floating-strike call option
under the reciprocal similarity transformation:
    x = B_c(t) / xi,   v(x, t) = u(B_c(t) / x, t),
on the fixed domain x in [0, 1] marching backward in calendar time from handover time t_h
down to near-inception time t_min.

Coordinate and Coefficient Definitions:
    Physical similarity coordinate: xi = A / S in [B_c(t), infinity).
    Reciprocal front-fixing coord:  x = B_c(t) / xi in [0, 1].
    Free boundary:                  B_c(t) is the early-exercise boundary (xi = B_c(t) <-> x = 1).
    Far-field boundary:             xi -> infinity <-> x = 0.
    Calendar-time step:             dt = t_old - t_new > 0 (marching backward).
    Midpoint calendar time:         t_mid = (t_old + t_new) / 2.
    Midpoint boundary:              B_mid = (B_old + B_trial) / 2.
    Midpoint boundary derivative:   Bdot_mid = (B_old - B_trial) / dt.
    Diffusion coefficient:          a(x) = 0.5 * sigma^2 * x^2.
    Convection coefficient:         c_c(x) = (sigma^2 + r) * x + (x - x^2 / B_mid) / t_mid + x * (Bdot_mid / B_mid).

Boundary Conventions:
  - At x = 0: Exact Dirichlet boundary condition v(0, t) = 0 for all t.
    (Do NOT reuse the put's lower outflow or PDE row).
  - At x = 1: Prescribed Dirichlet value from call obstacle ell(xi) = 1 - xi:
        v_old(1) = 1 - B_old,
        v_new(1) = 1 - B_trial.
    Both boundary contributions enter the neighboring CN equation at node N - 1.

Smooth-Pasting Condition and Residual:
    Physical condition:  u_xi(B_c(t), t) = -1.
    Mapped condition:    v_x(1, t) = u_xi(B_c, t) * (-B_c) = B_c(t).
    Discrete residual:   R(B_trial) = (3 * v_N - 4 * v_{N-1} + v_{N-2}) / (2 * dx) - B_trial.
    Root search accepts B_trial iff |R(B_trial)| <= 1e-10.
    Admissible boundary interval: 0 < B_floor <= B_trial <= 1 / (1 + r * t_new).
"""

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from .grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from .linalg import solve_tridiagonal
from .params import GridParams, ModelParams, validate_params
from .rootfind import RootResult, solve_boundary_root


@dataclass(frozen=True)
class CallFrontFixOperator:
    """Tridiagonal spatial operator L_mid for reciprocal call continuation PDE."""

    lower: np.ndarray       # shape (N-1,), entry lower[j-1] is L_{j, j-1} for j = 1..N-1
    main: np.ndarray        # shape (N+1,), entry main[j] is L_{j, j} for j = 0..N
    upper: np.ndarray       # shape (N-1,), entry upper[j-1] is L_{j, j+1} for j = 1..N-1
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
        """Compute row sums of the tridiagonal matrix for interior rows 1..N-1."""
        N = len(self.main) - 1
        sums = np.zeros(N + 1, dtype=np.float64)
        sums[0] = 0.0  # Dirichlet row
        sums[1:N] = self.lower + self.main[1:N] + self.upper
        sums[N] = 0.0  # Dirichlet row
        return sums

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Matrix-vector product L_mid * v for interior rows 1..N-1."""
        v_arr = np.asarray(v, dtype=np.float64)
        if len(v_arr) != self.num_nodes:
            raise ValueError(f"Vector length {len(v_arr)} does not match operator size {self.num_nodes}")
        N = self.num_nodes - 1
        res = np.zeros(self.num_nodes, dtype=np.float64)
        for j in range(1, N):
            res[j] = self.lower[j - 1] * v_arr[j - 1] + self.main[j] * v_arr[j] + self.upper[j - 1] * v_arr[j + 1]
        return res

    def to_dense(self) -> np.ndarray:
        """Construct full dense (N+1, N+1) matrix for verification."""
        N = self.num_nodes - 1
        mat = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float64)
        for j in range(1, N):
            mat[j, j - 1] = self.lower[j - 1]
            mat[j, j] = self.main[j]
            mat[j, j + 1] = self.upper[j - 1]
        return mat


def assemble_call_frontfix_operator(
    x_grid: np.ndarray,
    t_mid: float,
    B_mid: float,
    Bdot_mid: float,
    sigma: float,
    r: float,
    scheme: str = "continuous",
) -> CallFrontFixOperator:
    """Assemble tridiagonal spatial operator L_mid for reciprocal call continuation PDE.

    PDE on x in [0, 1]:
        v_t + a(x) v_xx + c_c(x) v_x = 0,
        a(x) = 0.5 * sigma^2 * x^2,
        c_c(x) = (sigma^2 + r) * x + (x - x^2 / B_mid) / t_mid + x * (Bdot_mid / B_mid).

    Args:
        x_grid: Uniform spatial grid on [0, 1] of length N + 1.
        t_mid: Midpoint calendar time (t_mid > 0).
        B_mid: Midpoint free boundary position (0 < B_mid <= 1).
        Bdot_mid: Midpoint calendar-time derivative dB/dt (sign preserved).
        sigma: Volatility (sigma > 0).
        r: Risk-free rate (r >= 0).
        scheme: Discretization scheme ('continuous', 'continuous_hybrid', 'hybrid', 'centered', 'upwind').

    Returns:
        CallFrontFixOperator containing lower, main, upper diagonals and diagnostics.
    """
    if isinstance(t_mid, bool) or not isinstance(t_mid, (int, float)) or not math.isfinite(t_mid) or t_mid <= 0.0:
        raise ValueError(f"t_mid must be a finite positive number, got {t_mid}")
    if isinstance(B_mid, bool) or not isinstance(B_mid, (int, float)) or not math.isfinite(B_mid) or B_mid <= 0.0:
        raise ValueError(f"B_mid must be a finite positive number, got {B_mid}")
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
    if N < 2:
        raise ValueError(
            f"Call spatial operator requires at least N >= 2 intervals (got N={N})."
        )
    dx2 = dx * dx

    # Interior rows are j = 1..N-1 (length N-1)
    lower = np.zeros(N - 1, dtype=np.float64)  # lower[j-1] is coupling to j-1
    main = np.zeros(num_nodes, dtype=np.float64)
    upper = np.zeros(N - 1, dtype=np.float64)  # upper[j-1] is coupling to j+1
    upwind_mask = np.zeros(N - 1, dtype=bool)
    added_diff = np.zeros(N - 1, dtype=np.float64)

    # 1. Row 0: Dirichlet row at x = 0 (v(0) = 0 exactly)
    main[0] = 0.0

    # 2. Interior rows 1 <= j <= N - 1
    x_int = x_grid[1:N]
    a_int = 0.5 * (sigma**2) * (x_int**2)
    # Call convection: c_c(x) = (sigma^2 + r)*x + (x - x^2/B_mid)/t_mid + x*(Bdot_mid/B_mid)
    c_c_int = (
        (sigma**2 + r) * x_int
        + (x_int - (x_int**2) / B_mid) / t_mid
        + x_int * (Bdot_mid / B_mid)
    )

    for idx, (x_j, a_j, c_j) in enumerate(zip(x_int, a_int, c_c_int)):
        j = idx + 1
        if scheme in ("continuous", "continuous_hybrid"):
            # Continuous spatial scheme (positive-coefficient formulation):
            # s = max(a / dx^2 - |c| / (2 * dx), 0)
            # k_minus = s + max(-c, 0) / dx
            # k_plus  = s + max(c, 0) / dx
            # k_zero  = -(k_minus + k_plus)
            a_eff = max(a_j, abs(c_j) * dx / 2.0)
            delta_a = a_eff - a_j
            added_diff[idx] = delta_a
            upwind_mask[idx] = (delta_a > 1e-15)

            s_j = max(a_j / dx2 - abs(c_j) / (2.0 * dx), 0.0)
            k_minus = s_j + max(-c_j, 0.0) / dx
            k_plus = s_j + max(c_j, 0.0) / dx
            lower[idx] = k_minus
            upper[idx] = k_plus
            main[j] = -(k_minus + k_plus)

        elif scheme == "hybrid":
            centered_lower_offdiag = a_j / dx2 - abs(c_j) / (2.0 * dx)
            peclet_ok = (centered_lower_offdiag >= 0.0)
            if peclet_ok:
                lower[idx] = a_j / dx2 - c_j / (2.0 * dx)
                upper[idx] = a_j / dx2 + c_j / (2.0 * dx)
                main[j] = -(lower[idx] + upper[idx])
                upwind_mask[idx] = False
                added_diff[idx] = 0.0
            else:
                if c_j >= 0.0:
                    lower[idx] = a_j / dx2
                    upper[idx] = a_j / dx2 + c_j / dx
                else:
                    lower[idx] = a_j / dx2 - c_j / dx
                    upper[idx] = a_j / dx2
                main[j] = -(lower[idx] + upper[idx])
                upwind_mask[idx] = True
                added_diff[idx] = max(0.0, abs(c_j) * dx / 2.0 - a_j)

        elif scheme == "centered":
            lower[idx] = a_j / dx2 - c_j / (2.0 * dx)
            upper[idx] = a_j / dx2 + c_j / (2.0 * dx)
            main[j] = -(lower[idx] + upper[idx])
            upwind_mask[idx] = False
            added_diff[idx] = 0.0

        elif scheme == "upwind":
            if c_j >= 0.0:
                lower[idx] = a_j / dx2
                upper[idx] = a_j / dx2 + c_j / dx
            else:
                lower[idx] = a_j / dx2 - c_j / dx
                upper[idx] = a_j / dx2
            main[j] = -(lower[idx] + upper[idx])
            upwind_mask[idx] = True
            added_diff[idx] = max(0.0, abs(c_j) * dx / 2.0 - a_j)

        else:
            raise ValueError(f"Unknown scheme: {scheme}")

    # 3. Row N: Dirichlet row at x = 1 (v(1) = 1 - B)
    main[N] = 0.0

    return CallFrontFixOperator(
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


def solve_call_trial_step(
    v_old: np.ndarray,
    t_old: float,
    t_new: float,
    B_old: float,
    B_trial: float,
    x_grid: np.ndarray,
    sigma: float,
    r: float,
    scheme: str = "continuous",
) -> Tuple[np.ndarray, float, float, CallFrontFixOperator]:
    """Solve one Crank-Nicolson trial step for candidate Call boundary B_trial.

    System for interior nodes 1..N-1 (size N-1):
        (I - (dt/2) L_mid) v_new_int = (I + (dt/2) L_mid) v_old_int + boundary contributions,
    with exact Dirichlet conditions:
        v_new(0) = 0.0,
        v_new(1) = 1.0 - B_trial.

    Args:
        v_old: Solution profile on x_grid at t_old of length N + 1.
        t_old: Calendar time at start of step (t_old > t_new).
        t_new: Calendar time at end of step (t_new < t_old).
        B_old: Accepted free boundary at t_old.
        B_trial: Candidate free boundary at t_new.
        x_grid: Uniform grid on [0, 1] of length N + 1.
        sigma: Volatility.
        r: Risk-free rate.
        scheme: Spatial discretization scheme.

    Returns:
        v_trial: Computed solution profile of length N + 1 at t_new.
        residual: Discrete smooth-pasting residual R(B_trial).
        lin_residual: L_infinity norm of tridiagonal linear solve residual.
        L_mid: Assembled midpoint spatial operator.
    """
    if t_new >= t_old:
        raise ValueError(f"Backward marching requires t_new < t_old: got t_new={t_new}, t_old={t_old}")
    if B_trial <= 0.0:
        raise ValueError(f"Call boundary B_trial must be strictly positive, got {B_trial}")

    v_old_f64 = np.asarray(v_old, dtype=np.float64).copy()
    num_nodes = len(x_grid)
    N = num_nodes - 1
    if N < 2:
        raise ValueError(
            f"solve_call_trial_step requires at least N >= 2 intervals (got N={N})."
        )
    if len(v_old_f64) != num_nodes:
        raise ValueError(f"v_old length ({len(v_old_f64)}) does not match x_grid ({num_nodes})")

    dt = float(t_old - t_new)
    t_mid = 0.5 * (t_old + t_new)
    B_mid = 0.5 * (B_old + B_trial)
    Bdot_mid = (B_old - B_trial) / dt  # Calendar-time derivative

    # Boundary values at x = 1
    g_old = 1.0 - B_old
    g_new = 1.0 - B_trial

    # Assemble operator at midpoint
    L_mid = assemble_call_frontfix_operator(
        x_grid=x_grid,
        t_mid=t_mid,
        B_mid=B_mid,
        Bdot_mid=Bdot_mid,
        sigma=sigma,
        r=r,
        scheme=scheme,
    )

    # Unknowns are v_trial[1..N-1] (system size N - 1)
    # Index i = 0..N-2 corresponds to node j = i + 1
    M_int = N - 1
    A_main = 1.0 - 0.5 * dt * L_mid.main[1:N]           # length N - 1
    A_lower = -0.5 * dt * L_mid.lower[1:]               # length N - 2
    A_upper = -0.5 * dt * L_mid.upper[:-1]              # length N - 2

    # Assemble RHS vector of length N - 1
    rhs = np.zeros(M_int, dtype=np.float64)

    if M_int == 1:
        # Edge case N = 2: single interior unknown at node 1 (j = 1).
        # Lower neighbor node 0 has v(0) = 0 at both time levels.
        # Upper neighbor node 2 is the prescribed Dirichlet boundary v(1) = g at both time levels.
        rhs[0] = (
            (1.0 + 0.5 * dt * L_mid.main[1]) * v_old_f64[1]
            + 0.5 * dt * L_mid.upper[0] * (g_old + g_new)
        )
    else:
        # Row i = 0 (node j = 1): lower neighbor node 0 has v(0) = 0 at both time levels;
        # upper neighbor node 2 is an interior unknown.
        rhs[0] = (
            (1.0 + 0.5 * dt * L_mid.main[1]) * v_old_f64[1]
            + (0.5 * dt * L_mid.upper[0]) * v_old_f64[2]
        )

        # Interior rows i = 1..M_int - 2 (nodes j = 2..N - 2)
        if M_int > 2:
            rhs[1 : M_int - 1] = (
                (0.5 * dt * L_mid.lower[1 : M_int - 1]) * v_old_f64[1 : M_int - 1]
                + (1.0 + 0.5 * dt * L_mid.main[2 : M_int]) * v_old_f64[2 : M_int]
                + (0.5 * dt * L_mid.upper[1 : M_int - 1]) * v_old_f64[3 : M_int + 1]
            )

        # Row i = M_int - 1 (node j = N - 1): neighboring equation to upper boundary at node N
        # On RHS: +0.5 * dt * L_mid.upper[N - 2] * g_old
        # On LHS: -0.5 * dt * L_mid.upper[N - 2] * g_new moved to RHS adds +0.5 * dt * L_mid.upper[N - 2] * g_new
        rhs[M_int - 1] = (
            (0.5 * dt * L_mid.lower[M_int - 1]) * v_old_f64[M_int - 1]
            + (1.0 + 0.5 * dt * L_mid.main[M_int]) * v_old_f64[M_int]
            + 0.5 * dt * L_mid.upper[M_int - 1] * (g_old + g_new)
        )

    # Solve (N - 1) x (N - 1) tridiagonal system
    v_new_int = solve_tridiagonal(A_lower, A_main, A_upper, rhs)

    # Measure linear solve residual ||A * v_new_int - rhs||_inf
    Ax = np.zeros(M_int, dtype=np.float64)
    if M_int == 1:
        Ax[0] = A_main[0] * v_new_int[0]
    else:
        Ax[0] = A_main[0] * v_new_int[0] + A_upper[0] * v_new_int[1]
        if M_int > 2:
            Ax[1 : M_int - 1] = (
                A_lower[: M_int - 2] * v_new_int[: M_int - 2]
                + A_main[1 : M_int - 1] * v_new_int[1 : M_int - 1]
                + A_upper[1 : M_int - 1] * v_new_int[2 : M_int]
            )
        Ax[M_int - 1] = A_lower[M_int - 2] * v_new_int[M_int - 2] + A_main[M_int - 1] * v_new_int[M_int - 1]
    lin_residual = float(np.max(np.abs(Ax - rhs)))

    # Assemble full solution vector of length N + 1
    v_trial = np.zeros(num_nodes, dtype=np.float64)
    v_trial[0] = 0.0          # Exact Dirichlet lower condition
    v_trial[1:N] = v_new_int
    v_trial[N] = g_new        # Exact Dirichlet upper condition 1 - B_trial

    # Evaluate discrete smooth-pasting residual:
    # R(B_trial) = (3 * v_N - 4 * v_{N-1} + v_{N-2}) / (2 * dx) - B_trial
    dx = L_mid.dx
    d_fd = (3.0 * v_trial[N] - 4.0 * v_trial[N - 1] + v_trial[N - 2]) / (2.0 * dx)
    residual = float(d_fd - B_trial)

    return v_trial, residual, lin_residual, L_mid


class CallStepSolver:
    """Manages trial boundary evaluations and caching for a single Call time step."""

    def __init__(
        self,
        v_old: np.ndarray,
        t_old: float,
        t_new: float,
        B_old: float,
        x_grid: np.ndarray,
        sigma: float,
        r: float,
        scheme: str = "continuous",
        B_min_floor: float = 1e-6,
    ):
        self.v_old = v_old
        self.t_old = t_old
        self.t_new = t_new
        self.B_old = B_old
        self.x_grid = x_grid
        self.sigma = sigma
        self.r = r
        self.scheme = scheme
        self.B_min_floor = B_min_floor

        # Admissible theoretical upper bound: B_c(t) <= 1 / (1 + r * t_new)
        self.B_max = 1.0 / (1.0 + r * t_new)

        # Evaluation cache: B_trial -> (v_trial, R, lin_residual, L_mid)
        self.cache: Dict[float, Tuple[np.ndarray, float, float, CallFrontFixOperator]] = {}

    def residual_func(self, B_trial: float) -> float:
        """Evaluate trial boundary residual, caching solution profile."""
        if B_trial in self.cache:
            return self.cache[B_trial][1]

        v_trial, res, lin_res, L_op = solve_call_trial_step(
            v_old=self.v_old,
            t_old=self.t_old,
            t_new=self.t_new,
            B_old=self.B_old,
            B_trial=B_trial,
            x_grid=self.x_grid,
            sigma=self.sigma,
            r=self.r,
            scheme=self.scheme,
        )
        self.cache[B_trial] = (v_trial, res, lin_res, L_op)
        return res

    def solve_boundary(
        self,
        tol_res: float = 1e-10,
        tol_b: float = 1e-14,
        method: str = "brent",
        max_iter: int = 100,
        initial_step: float = 0.005,
    ) -> Tuple[float, np.ndarray, RootResult, CallFrontFixOperator]:
        """Find accepted free boundary root B_new and return cached profile."""
        # Sanitize initial guess to strictly lie inside [B_min_floor, B_max]
        guess = min(max(self.B_old, self.B_min_floor + 1e-8), self.B_max - 1e-8)

        root_res = solve_boundary_root(
            func=self.residual_func,
            B_guess=guess,
            B_min=self.B_min_floor,
            B_max_init=self.B_max,
            B_max_hard=self.B_max,
            initial_step=initial_step,
            tol_res=tol_res,
            tol_b=tol_b,
            method=method,
            max_iter=max_iter,
        )

        if not root_res.converged:
            v_fallback = self.cache[root_res.root][0] if root_res.root in self.cache else self.v_old
            L_fallback = self.cache[root_res.root][3] if root_res.root in self.cache else None
            return root_res.root, v_fallback, root_res, L_fallback

        if root_res.root not in self.cache:
            self.residual_func(root_res.root)

        v_acc, _, _, L_acc = self.cache[root_res.root]
        return root_res.root, v_acc, root_res, L_acc


@dataclass(frozen=True)
class CallStepDiagnostics:
    """Discrete diagnostics for an accepted Call front-fixing time step."""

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


def compute_call_discrete_diagnostics(
    v: np.ndarray,
    x_grid: np.ndarray,
    B: float,
    t: float,
    sigma: float,
    r: float,
    lin_res: float = 0.0,
    upwind_frac: float = 0.0,
    max_added_diff: float = 0.0,
) -> CallStepDiagnostics:
    """Compute discrete diagnostic metrics on the computed Call front-fixing solution.

    Physical coordinate conversion:
        For nodes j = 1..N: xi_j = B / x_j.
        x is strictly increasing from dx to 1.0, so xi is strictly decreasing from B / dx to B.
        Reversing gives strictly increasing physical coordinates:
            xi_{(k)} = B / x_{N-k},   u_{(k)} = v_{N-k} for k = 0..N-1.
        xi_{(0)} = B,  u_{(0)} = 1 - B.

    Physical shape checks:
        - Obstacle: u(xi) >= max(1 - xi, 0)
        - Non-negativity: u(xi) >= 0, and v(0) >= 0
        - Slope bounds: -1 <= du/dxi <= 0
        - Convexity: secant slopes du/dxi are non-decreasing
        (NEVER impose v_xx >= 0 in reciprocal coordinate x).

    Boundary curvature diagnostic:
        Theoretical: kappa = 2 / (sigma^2 * B^2) * [(1 - B)/t - r*B].
        Discrete:    u_xixi(B, t) = [v_xx(1, t) + 2 * v_x(1, t)] / B^2.
    """
    N = len(x_grid) - 1
    if N < 2:
        raise ValueError(
            f"compute_call_discrete_diagnostics requires at least N >= 2 intervals (got N={N})."
        )
    dx = float(x_grid[1] - x_grid[0])

    # 1. Map interior/boundary nodes x > 0 to physical coordinates xi = B / x
    # Sort in strictly increasing physical coordinates
    xi_sorted = B / x_grid[N:0:-1]
    u_sorted = v[N:0:-1]

    # 1. Obstacle violation: u(xi) >= max(1 - xi, 0)
    payoff = np.maximum(1.0 - xi_sorted, 0.0)
    obst_viol = float(np.max(np.maximum(payoff - u_sorted, 0.0)))

    # 2. Non-negativity violation: u(xi) >= 0, plus v(0) >= 0
    nonneg_viol = float(max(np.max(np.maximum(-u_sorted, 0.0)), np.maximum(-v[0], 0.0)))

    # 3. Slope bounds: -1 <= du/dxi <= 0 on non-uniform physical grid
    dxi = np.diff(xi_sorted)
    du = np.diff(u_sorted)
    slopes = du / dxi
    slope_lower_viol = float(np.max(np.maximum(-1.0 - slopes, 0.0))) if len(slopes) > 0 else 0.0
    slope_upper_viol = float(np.max(np.maximum(slopes - 0.0, 0.0))) if len(slopes) > 0 else 0.0

    # 4. Convexity: secant slopes du/dxi must be non-decreasing
    d_slopes = np.diff(slopes)
    convex_viol = float(np.max(np.maximum(-d_slopes, 0.0))) if len(d_slopes) > 0 else 0.0

    # 5. Smooth-pasting residual
    d_fd = (3.0 * v[N] - 4.0 * v[N - 1] + v[N - 2]) / (2.0 * dx)
    sp_res = float(abs(d_fd - B))

    # 6. Boundary curvature consistency diagnostic
    # Theoretical curvature: kappa = 2 / (sigma^2 * B^2) * [(1 - B) / t - r * B]
    theo_curv = (2.0 / (sigma**2 * B**2)) * ((1.0 - B) / t - r * B)
    # Discrete boundary curvature in physical coordinate xi:
    # u_xixi(B, t) = [v_xx(1, t) + 2 * v_x(1, t)] / B^2
    v_x_1 = (3.0 * v[N] - 4.0 * v[N - 1] + v[N - 2]) / (2.0 * dx)
    if N >= 3:
        v_xx_1 = (2.0 * v[N] - 5.0 * v[N - 1] + 4.0 * v[N - 2] - v[N - 3]) / (dx * dx)
    else:
        v_xx_1 = (v[N] - 2.0 * v[N - 1] + v[N - 2]) / (dx * dx)
    disc_curv = float((v_xx_1 + 2.0 * v_x_1) / (B**2))
    curv_res = float(abs(disc_curv - theo_curv))

    return CallStepDiagnostics(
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
class CallFrontFixResult:
    """Complete results from the American Call front-fixing stage."""

    time_nodes: np.ndarray
    boundary_history: np.ndarray
    profile_history: List[np.ndarray]
    value_at_xi_1_history: np.ndarray
    target_time: float
    target_inception_value: Optional[float]
    last_accepted_time: float
    last_accepted_value: float
    diagnostics: List[CallStepDiagnostics]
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


def march_call_frontfix(
    v_initial: np.ndarray,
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
    max_subdivision_levels: int = 5,
    scheme: str = "continuous",
    B_min_floor: float = 1e-6,
    catch_failure: bool = False,
) -> CallFrontFixResult:
    """March American Call front-fixing solver backward in calendar time.

    Args:
        v_initial: Initial profile at t_grid[0] (e.g. t_h from handover transfer).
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
        max_subdivision_levels: Maximum allowed retry subdivision depth (default 5).
        scheme: Spatial scheme.
        B_min_floor: Configurable positive lower floor for Call boundary search.
        catch_failure: If True, record incomplete result rather than raising on failure.

    Returns:
        CallFrontFixResult with complete histories, diagnostics, and near-inception value.
    """
    N = len(x_grid) - 1
    if N < 2:
        raise ValueError(f"march_call_frontfix requires at least N >= 2 intervals (got N={N}).")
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

    current_v = np.asarray(v_initial, dtype=np.float64).copy()
    current_B = float(B_initial)
    current_t = float(t_grid[0])

    time_nodes = [current_t]
    boundary_history = [current_B]
    profile_history = [current_v.copy()]

    # Initial diagnostic at handover
    init_diag = compute_call_discrete_diagnostics(
        v=current_v,
        x_grid=x_grid,
        B=current_B,
        t=current_t,
        sigma=sigma,
        r=r,
    )
    diagnostics_list = [init_diag]
    root_results_list: List[RootResult] = []

    # Value at xi = 1: in reciprocal coordinate x = B_c(t) / xi, at xi = 1 we have x = B_c(t)
    def interpolate_at_xi_1(v_vec: np.ndarray, B_val: float) -> float:
        x_target = float(B_val)
        if x_target >= 1.0:
            return float(1.0 - B_val)
        if x_target <= 0.0:
            return float(v_vec[0])
        dx = x_grid[1] - x_grid[0]
        idx = int(math.floor(x_target / dx))
        idx = max(0, min(len(x_grid) - 2, idx))
        x_left = x_grid[idx]
        weight = (x_target - x_left) / dx
        return float((1.0 - weight) * v_vec[idx] + weight * v_vec[idx + 1])

    val_xi_1_history = [interpolate_at_xi_1(current_v, current_B)]

    # Recursive step advancement with retry subdivision
    def advance_interval(
        v_start: np.ndarray,
        B_start: float,
        t_start: float,
        t_end: float,
        subdiv_level: int,
    ) -> Tuple[np.ndarray, float, List[float], List[float], List[np.ndarray], List[CallStepDiagnostics], List[RootResult]]:
        nonlocal total_retries, total_subdivisions

        solver = CallStepSolver(
            v_old=v_start,
            t_old=t_start,
            t_new=t_end,
            B_old=B_start,
            x_grid=x_grid,
            sigma=sigma,
            r=r,
            scheme=scheme,
            B_min_floor=B_min_floor,
        )

        try:
            B_new, v_new, r_res, L_op = solver.solve_boundary(
                tol_res=tol_res,
                tol_b=tol_b,
                method="brent",
            )

            # Verification of convergence and solution checks
            if not r_res.converged or abs(r_res.residual) > tol_res:
                raise RuntimeError(
                    f"Boundary root search failed on [{t_end:.6f}, {t_start:.6f}]: {r_res.message} (residual={r_res.residual:.2e})"
                )

            b_max_step = 1.0 / (1.0 + r * t_end)
            if not math.isfinite(B_new) or B_new < B_min_floor or B_new > b_max_step:
                raise RuntimeError(
                    f"Boundary value B_new={B_new:.8f} outside admissible domain "
                    f"[{B_min_floor:.2e}, {b_max_step:.8f}] on [{t_end:.6f}, {t_start:.6f}]"
                )

            if not np.all(np.isfinite(v_new)):
                raise RuntimeError(f"Non-finite solution vector on [{t_end:.6f}, {t_start:.6f}]")

            # Check linear solve residual (value-scaled)
            lin_res_abs = solver.cache[B_new][2] if B_new in solver.cache else 0.0
            v_max = float(np.max(np.abs(v_new)))
            lin_res_scaled = lin_res_abs / (1.0 + v_max)
            if lin_res_scaled > tol_lin:
                raise RuntimeError(
                    f"Linear solver residual failed on [{t_end:.6f}, {t_start:.6f}]: scaled residual {lin_res_scaled:.2e} > {tol_lin:.2e}"
                )

            # Compute discrete diagnostics
            upw_frac = L_op.upwind_fraction if L_op is not None else 0.0
            max_diff = L_op.max_added_diffusion if L_op is not None else 0.0
            diag = compute_call_discrete_diagnostics(
                v=v_new,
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

            return v_new, B_new, [t_end], [B_new], [v_new], [diag], [r_res]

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
            v_half, B_half, times_1, bounds_1, profs_1, diags_1, roots_1 = advance_interval(
                v_start=v_start,
                B_start=B_start,
                t_start=t_start,
                t_end=t_half,
                subdiv_level=subdiv_level + 1,
            )

            # Second half-step: t_half -> t_end
            v_final, B_final, times_2, bounds_2, profs_2, diags_2, roots_2 = advance_interval(
                v_start=v_half,
                B_start=B_half,
                t_start=t_half,
                t_end=t_end,
                subdiv_level=subdiv_level + 1,
            )

            return (
                v_final,
                B_final,
                times_1 + times_2,
                bounds_1 + bounds_2,
                profs_1 + profs_2,
                diags_1 + diags_2,
                roots_1 + roots_2,
            )

    # March through nominal time grid
    is_complete = True
    failure_message = None
    failed_subinterval = None

    for k in range(len(t_grid) - 1):
        t_start = t_grid[k]
        t_end = t_grid[k + 1]

        try:
            current_v, current_B, step_times, step_bounds, step_profs, step_diags, step_roots = advance_interval(
                v_start=current_v,
                B_start=current_B,
                t_start=t_start,
                t_end=t_end,
                subdiv_level=0,
            )

            for s_t, s_B, s_v, s_d, s_r in zip(step_times, step_bounds, step_profs, step_diags, step_roots):
                time_nodes.append(s_t)
                boundary_history.append(s_B)
                profile_history.append(s_v.copy())
                diagnostics_list.append(s_d)
                root_results_list.append(s_r)
                val_xi_1_history.append(interpolate_at_xi_1(s_v, s_B))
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

    return CallFrontFixResult(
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
            "B_min_floor": B_min_floor,
            "max_subdivision_levels": max_subdivision_levels,
        },
        is_complete=is_complete,
        failed_subinterval=failed_subinterval,
        failure_message=failure_message,
    )
