"""
Penalty start-up stage solver for American Asian options (Milestone 9).

Solves the continuous penalized obstacle problem:
    u_t + L u + rho * (g - u)^+ = 0,
on the penalty domain xi in [0, L] marching backward in calendar time from maturity
T to the handover time t_h = 0.9 * T.

Discrete Formulation:
    For decreasing calendar time dt = t_old - t_new > 0 (forward time-to-maturity tau = T - t),
    the theta-scheme discretization is:
        (u_old - u_new) / dt + [theta * L_* u_new + (1 - theta) * L_* u_old] + rho * (g - u_new)^+ = 0.
    Rearranging into linear and obstacle terms at time level t_new:
        (I - theta * dt * L_*) u_new - dt * rho * (g - u_new)^+ = (I + (1 - theta) * dt * L_*) u_old.
    Defining:
        A = I - theta * dt * L_*,
        c = (I + (1 - theta) * dt * L_*) u_old,
        D_ii = 1 if u_{new, i} < g_i else 0 (active set diagonal matrix),
    the piecewise-linear obstacle term is:
        (g - u_new)^+ = D * (g - u_new).
    Substituting yields the active-set linear system:
        (A + dt * rho * D) u_new = c + dt * rho * D * g.

Time-Stepping Schedule:
  - First TWO full nominal time intervals immediately following expiry:
    Implicit Euler (theta = 1.0), coefficients evaluated at t_new.
  - All subsequent intervals until t_h = 0.9 * T:
    Midpoint Crank-Nicolson (theta = 0.5), coefficients evaluated at t_mid.
  - If a startup interval is subdivided upon retry, implicit Euler is used throughout.
  - Initial condition: u(xi, T) = g(xi).

Boundary Conventions:
  - At xi = 0: Degenerate PDE row (u_1 - u_0)/(t * h), penalty is applied here too.
    No artificial lower Dirichlet value is imposed.
  - At xi = L: Prescribed Dirichlet value u(L, t) = g_upper(t).
    Put: u(L, t) = L - 1 (exercise region contact assumed).
    Call: u(L, t) = 0 (finite-domain truncation approximation).
    The prescribed endpoint is excluded from the active-set solve; its old and new
    boundary contributions enter the equation for node N - 1.

Active-Set Iteration:
  - Iterates solve (A + dt * rho * D) u = rhs until the active set D is consistent
    and the value-scaled nonlinear residual:
        ||F(u)||_inf <= atol + rtol * max(1, ||u||_inf, ||g||_inf),
    is satisfied on the actual returned solution u.
  - Maximum of 20 iterations. On failure, the step is retried as two half-steps
    allowing up to 3 subdivision levels. Failures are never silently accepted.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from .linalg import solve_tridiagonal
from .operators import TridiagonalOperator, build_similarity_spatial_operator
from .options import CallSpec, OptionSpec, PutSpec
from .params import GridParams, ModelParams, validate_params


@dataclass(frozen=True)
class PenaltyRetryDiagnostic:
    """Diagnostic details for a failed and retried penalty time step."""

    t_start: float
    t_end: float
    subdiv_level: int
    reason: str  # "stiff_system_residual_floor" or "active_set_oscillation" or other
    raw_residual: float
    acceptance_threshold: float
    normalized_residual: float
    iterations: int
    active_set_consistent: bool


class PenaltyConvergenceError(RuntimeError):
    """Exception raised when an active-set iteration fails to converge within max_iter."""

    def __init__(
        self,
        message: str,
        reason: str,
        raw_residual: float,
        acceptance_threshold: float,
        normalized_residual: float,
        iterations: int,
        active_set_consistent: bool,
    ):
        super().__init__(message)
        self.reason = reason
        self.raw_residual = raw_residual
        self.acceptance_threshold = acceptance_threshold
        self.normalized_residual = normalized_residual
        self.iterations = iterations
        self.active_set_consistent = active_set_consistent


def check_put_interior_contact_region(
    u: np.ndarray,
    xi_grid: np.ndarray,
    payoff_grid: np.ndarray,
    local_violation: float,
    min_adjacent_nodes: int = 5,
) -> Tuple[bool, int, float]:
    """Verify that the Put profile maintains a connected contact region at upper interior nodes.

    Rather than merely checking the boundary node or a single adjacent node, this function
    verifies that a contiguous block of at least min_adjacent_nodes immediately preceding the
    upper boundary node is in contact with the unclipped payoff g(xi) = xi - 1 within a
    measured-error contact tolerance:
        contact_threshold = max(10.0 * float(local_violation), 1e-12).

    Args:
        u: Solution vector of length N + 1.
        xi_grid: Uniform spatial grid of length N + 1.
        payoff_grid: Payoff values g(xi) = max(xi - 1, 0).
        local_violation: Measured obstacle violation max(g - u, 0) at this step.
        min_adjacent_nodes: Minimum number of contiguous interior nodes required (default: 5).

    Returns:
        is_contact_verified: True if at least min_adjacent_nodes contiguous upper interior nodes
            satisfy |u_i - g_i| <= contact_threshold.
        contiguous_count: Exact number of contiguous upper interior nodes in contact.
        contact_threshold: The contact tolerance used.
    """
    contact_threshold = max(10.0 * float(local_violation), 1e-12)
    N = len(u) - 1
    if N < min_adjacent_nodes + 1:
        return False, 0, contact_threshold

    # Count contiguous nodes starting from interior node N - 1 moving inward
    contiguous_count = 0
    for i in range(N - 1, 0, -1):
        g_i = payoff_grid[i]
        diff = abs(u[i] - g_i)
        if diff <= contact_threshold:
            contiguous_count += 1
        else:
            break

    is_verified = bool(contiguous_count >= min_adjacent_nodes)
    return is_verified, contiguous_count, contact_threshold


@dataclass(frozen=True)
class PenaltyStageResult:
    """Structured results from the penalty start-up stage simulation."""

    option_type: str
    spatial_grid: np.ndarray
    handover_profile: np.ndarray
    handover_time: float
    handover_at_xi_1: float
    accepted_times: np.ndarray
    step_violations: np.ndarray
    max_violation: float
    iterations_per_step: List[int]
    raw_residuals_per_step: List[float]
    normalized_residuals_per_step: List[float]
    active_nodes_per_step: List[int]
    upwind_fractions_per_step: List[float]
    num_retries: int
    num_subdivisions: int
    upper_boundary_contact: bool
    settings: Dict[str, Any]
    retry_diagnostics: List[PenaltyRetryDiagnostic] = field(default_factory=list)
    upper_contact_threshold: Optional[float] = None

    @property
    def residuals_per_step(self) -> List[float]:
        """Backwards-compatibility alias for normalized_residuals_per_step."""
        return self.normalized_residuals_per_step


def solve_penalty_step(
    u_old: np.ndarray,
    t_old: float,
    t_new: float,
    xi_grid: np.ndarray,
    payoff_grid: np.ndarray,
    theta: float,
    t_eval: float,
    rho: float,
    sigma: float,
    r: float,
    upper_dirichlet_new: float,
    upper_dirichlet_old: Optional[float] = None,
    scheme: str = "hybrid",
    max_iter: int = 20,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    L_op: Optional[TridiagonalOperator] = None,
) -> Tuple[np.ndarray, int, float, float, int, float]:
    """Execute a single active-set penalized time step.

    Solves:
        (A + dt * rho * D) u_new = c + dt * rho * D * g,
    for the unknown nodes i = 0, ..., N - 1, imposing u_new[N] = upper_dirichlet_new.

    Args:
        u_old: Solution array at t_old of length N + 1.
        t_old: Starting calendar time (t_old > t_new).
        t_new: Target calendar time.
        xi_grid: Uniform spatial grid of length N + 1.
        payoff_grid: Obstacle values g(xi) of length N + 1.
        theta: Time-stepping weight (in [0.5, 1.0]).
        t_eval: Time at which spatial operator L is evaluated.
        rho: Penalty parameter (strictly positive, e.g. 1e8).
        sigma: Volatility (sigma > 0).
        r: Risk-free interest rate (r >= 0).
        upper_dirichlet_new: Boundary value u(L, t_new).
        upper_dirichlet_old: Boundary value u(L, t_old) (defaults to u_old[-1]).
        scheme: Spatial discretization scheme ('hybrid', 'centered', or 'upwind').
        max_iter: Maximum active-set iterations (positive integer, default: 20).
        atol: Absolute residual tolerance (strictly positive, default: 1e-10).
        rtol: Relative residual tolerance (non-negative, default: 1e-10).
        L_op: Optional pre-constructed TridiagonalOperator (for testing/stubs).

    Returns:
        u_return: Validated float64 solution vector of length N + 1 at t_new.
        iterations: Number of active-set iterations performed.
        raw_residual: Final raw nonlinear residual ||F(u)||_inf on u_return.
        normalized_residual: Final normalized residual raw_residual / threshold.
        active_count: Number of active nodes in final state.
        upwind_fraction: Fraction of interior nodes using upwind stencils.

    Raises:
        RuntimeError: If active-set iteration fails to converge within max_iter.
        ValueError/TypeError: On invalid or non-finite inputs.
    """
    # 1. Parameter and input validation
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not (0.5 <= theta <= 1.0):
        raise ValueError(f"Theta must be a float in [0.5, 1.0], got {theta}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter}")
    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol <= 0.0:
        raise ValueError(f"Absolute tolerance atol must be a finite positive number, got {atol}")
    if isinstance(rtol, bool) or not isinstance(rtol, (int, float)) or not math.isfinite(rtol) or rtol < 0.0:
        raise ValueError(f"Relative tolerance rtol must be a finite non-negative number, got {rtol}")

    if isinstance(t_old, bool) or not isinstance(t_old, (int, float)) or not math.isfinite(t_old):
        raise ValueError(f"Calendar time t_old must be a finite number, got {t_old}")
    if isinstance(t_new, bool) or not isinstance(t_new, (int, float)) or not math.isfinite(t_new):
        raise ValueError(f"Calendar time t_new must be a finite number, got {t_new}")
    if t_new >= t_old:
        raise ValueError(f"Backward time step requires t_new < t_old: got t_new={t_new}, t_old={t_old}")
    if t_new <= 0.0:
        raise ValueError(f"Calendar time t_new must be strictly positive, got {t_new}")

    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"Penalty parameter rho must be a finite positive number, got {rho}")

    # Validate array inputs and dimensions
    if not isinstance(u_old, np.ndarray) or u_old.ndim != 1:
        raise ValueError("u_old must be a 1D NumPy array.")
    if not isinstance(xi_grid, np.ndarray) or xi_grid.ndim != 1:
        raise ValueError("xi_grid must be a 1D NumPy array.")
    if not isinstance(payoff_grid, np.ndarray) or payoff_grid.ndim != 1:
        raise ValueError("payoff_grid must be a 1D NumPy array.")

    num_nodes = len(xi_grid)
    if num_nodes < 3:
        raise ValueError(f"xi_grid must have at least 3 nodes, got {num_nodes}")
    if len(u_old) != num_nodes:
        raise ValueError(f"Length mismatch: len(u_old)={len(u_old)} != len(xi_grid)={num_nodes}")
    if len(payoff_grid) != num_nodes:
        raise ValueError(f"Length mismatch: len(payoff_grid)={len(payoff_grid)} != len(xi_grid)={num_nodes}")

    if not np.all(np.isfinite(u_old)):
        raise ValueError("u_old contains non-finite entries (NaN or Inf).")
    if not np.all(np.isfinite(xi_grid)):
        raise ValueError("xi_grid contains non-finite entries (NaN or Inf).")
    if not np.all(np.isfinite(payoff_grid)):
        raise ValueError("payoff_grid contains non-finite entries (NaN or Inf).")

    # Convert working arrays to validated float64 copies before solving (prevents integer truncation)
    u_old_f64 = np.asarray(u_old, dtype=np.float64).copy()
    payoff_f64 = np.asarray(payoff_grid, dtype=np.float64).copy()
    xi_f64 = np.asarray(xi_grid, dtype=np.float64).copy()

    dt = float(t_old - t_new)
    N = num_nodes - 1

    if isinstance(upper_dirichlet_new, bool) or not isinstance(upper_dirichlet_new, (int, float)):
        raise TypeError(f"upper_dirichlet_new must be a float, got {type(upper_dirichlet_new).__name__}")
    g_new = float(upper_dirichlet_new)
    if not math.isfinite(g_new):
        raise ValueError(f"upper_dirichlet_new must be finite, got {g_new}")

    if upper_dirichlet_old is not None:
        if isinstance(upper_dirichlet_old, bool) or not isinstance(upper_dirichlet_old, (int, float)):
            raise TypeError(f"upper_dirichlet_old must be a float, got {type(upper_dirichlet_old).__name__}")
        g_old = float(upper_dirichlet_old)
        if not math.isfinite(g_old):
            raise ValueError(f"upper_dirichlet_old must be finite, got {g_old}")
    else:
        g_old = float(u_old_f64[N])

    # Build or use spatial operator at evaluation time t_eval
    if L_op is None:
        L_op = build_similarity_spatial_operator(
            xi_grid=xi_f64,
            t=t_eval,
            sigma=sigma,
            r=r,
            scheme=scheme,
        )

    # Base operator A = I - theta * dt * L_op for unknowns 0..N-1
    A_main = 1.0 - theta * dt * L_op.main[:N]
    A_lower = -theta * dt * L_op.lower[: N - 1]
    A_upper = -theta * dt * L_op.upper[: N - 1]

    # Explicit right-hand side contribution c = (I + (1 - theta) * dt * L_op) * u_old
    c = np.zeros(N, dtype=np.float64)
    # Row 0
    c[0] = (1.0 + (1.0 - theta) * dt * L_op.main[0]) * u_old_f64[0] + (
        (1.0 - theta) * dt * L_op.upper[0]
    ) * u_old_f64[1]
    # Interior rows 1..N-2
    if N > 2:
        c[1 : N - 1] = (
            ((1.0 - theta) * dt * L_op.lower[: N - 2]) * u_old_f64[: N - 2]
            + (1.0 + (1.0 - theta) * dt * L_op.main[1 : N - 1]) * u_old_f64[1 : N - 1]
            + ((1.0 - theta) * dt * L_op.upper[1 : N - 1]) * u_old_f64[2:N]
        )
    # Row N-1 (neighboring upper boundary at node N)
    c[N - 1] = (
        ((1.0 - theta) * dt * L_op.lower[N - 2]) * u_old_f64[N - 2]
        + (1.0 + (1.0 - theta) * dt * L_op.main[N - 1]) * u_old_f64[N - 1]
        + ((1.0 - theta) * dt * L_op.upper[N - 1]) * g_old
    )

    # Upper boundary contribution to row N-1 from new time level:
    # A_{N-1, N} * u_new[N] = (-theta * dt * L_op.upper[N - 1]) * g_new
    # Moving this known term to RHS adds + theta * dt * L_op.upper[N - 1] * g_new
    b_coupling_RHS = theta * dt * L_op.upper[N - 1] * g_new

    g_sub = payoff_f64[:N]

    # Initialize active set from previous solution u_old
    # Explicit float64 trial array to prevent any integer-array truncation
    u_trial = np.empty(num_nodes, dtype=np.float64)
    u_trial[:N] = u_old_f64[:N]
    u_trial[N] = g_new

    active_set = (u_trial[:N] < g_sub).astype(np.float64)

    iterations = 0
    converged = False
    raw_res = float("inf")
    norm_res = float("inf")
    active_count = 0

    for it in range(1, max_iter + 1):
        iterations = it

        # Form linearized system (A + dt * rho * D)
        diag_penalty = dt * rho * active_set
        lhs_main = A_main + diag_penalty

        # RHS = c + dt * rho * D * g + boundary_coupling
        rhs = c + diag_penalty * g_sub
        rhs[N - 1] += b_coupling_RHS

        # Solve tridiagonal system for interior unknowns 0..N-1
        u_sub = solve_tridiagonal(A_lower, lhs_main, A_upper, rhs)

        # Store into float64 array
        u_trial[:N] = u_sub
        u_trial[N] = g_new

        # Recompute active set for trial solution
        new_active_set = (u_sub < g_sub).astype(np.float64)
        active_count = int(np.sum(new_active_set))

        # Compute full nonlinear residual F(u) on the actual solution u_trial:
        # F_i = (A u)_i - c_i - dt * rho * max(g_i - u_i, 0)
        Au = np.zeros(N, dtype=np.float64)
        Au[0] = A_main[0] * u_trial[0] + A_upper[0] * u_trial[1]
        if N > 2:
            Au[1 : N - 1] = (
                A_lower[: N - 2] * u_trial[: N - 2]
                + A_main[1 : N - 1] * u_trial[1 : N - 1]
                + A_upper[1 : N - 1] * u_trial[2:N]
            )
        Au[N - 1] = (
            A_lower[N - 2] * u_trial[N - 2]
            + A_main[N - 1] * u_trial[N - 1]
            - b_coupling_RHS
        )

        penalty_term = dt * rho * np.maximum(g_sub - u_trial[:N], 0.0)
        res_vector = Au - c - penalty_term
        raw_res = float(np.max(np.abs(res_vector)))

        # Value-scaled acceptance threshold:
        # ||F(u)||_inf <= atol + rtol * max(1, ||u||_inf, ||g||_inf)
        max_val_scale = max(1.0, float(np.max(np.abs(u_trial[:N]))), float(np.max(np.abs(g_sub))))
        tol_threshold = atol + rtol * max_val_scale
        norm_res = raw_res / tol_threshold

        active_set_consistent = np.array_equal(active_set, new_active_set)

        if active_set_consistent and (raw_res <= tol_threshold):
            converged = True
            break

        active_set = new_active_set

    if not converged:
        # Factual classification of observed termination condition:
        # If the active set was unchanged between the final two iterations, the active set
        # stabilized but the raw residual remained above the value-scaled acceptance threshold.
        # Floating-point residual stagnation due to discrete operator stiffness is a supported
        # interpretation where measured. If the active set changed on the final iteration,
        # the active set did not stabilize within max_iter.
        if active_set_consistent:
            failure_reason = "stable_active_set_residual_above_tolerance"
        else:
            failure_reason = "active_set_not_stabilized"

        raise PenaltyConvergenceError(
            f"Active-set iteration failed to converge within {max_iter} iterations "
            f"at t = {t_new:.6f} [{failure_reason}] (raw residual = {raw_res:.3e}, "
            f"threshold = {tol_threshold:.3e}, normalized = {norm_res:.3e}).",
            reason=failure_reason,
            raw_residual=raw_res,
            acceptance_threshold=tol_threshold,
            normalized_residual=norm_res,
            iterations=iterations,
            active_set_consistent=active_set_consistent,
        )

    # Return float64 copy of u_trial
    u_return = u_trial.copy()
    return u_return, iterations, raw_res, norm_res, active_count, L_op.upwind_fraction


def run_penalty_startup_stage(
    spec: OptionSpec,
    model: Optional[ModelParams] = None,
    grid: Optional[GridParams] = None,
    rho: float = 1e8,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    max_iter: int = 20,
    max_subdivision_levels: int = 3,
    step_observer: Optional[Callable[[int, float, float, float, float], None]] = None,
) -> PenaltyStageResult:
    """Run the complete penalty start-up stage for American Asian puts or calls.

    Marches backward from T to t_h = 0.9 * T using:
      - 2 full nominal steps of implicit Euler (theta = 1.0)
      - Remaining steps of midpoint Crank-Nicolson (theta = 0.5)
      - Up to max_subdivision_levels upon active-set non-convergence.

    Args:
        spec: OptionSpec instance (PutSpec or CallSpec).
        model: ModelParams instance (defaults to ModelParams()).
        grid: GridParams instance (if None, constructs maturity-scaled GridParams.default_for_T(model.T)).
        rho: Penalty parameter (default: 1e8).
        atol: Absolute nonlinear residual tolerance (default: 1e-10).
        rtol: Relative nonlinear residual tolerance (default: 1e-10).
        max_iter: Maximum active-set iterations per solve (positive integer, default: 20).
        max_subdivision_levels: Maximum retry subdivisions per nominal interval (non-negative integer, default: 3).
        step_observer: Optional callback observer(step_idx, theta, t_eval, t_old, t_new) for schedule testing.

    Returns:
        PenaltyStageResult containing the handover profile, diagnostics, and violation history.
    """
    if model is None:
        model = ModelParams()
    if grid is None:
        # Construct maturity-scaled grid defaults when model is supplied
        grid = GridParams.default_for_T(T=model.T)

    # Joint model/grid validation
    validate_params(model, grid)

    if isinstance(max_subdivision_levels, bool) or not isinstance(max_subdivision_levels, int) or max_subdivision_levels < 0:
        raise ValueError(f"max_subdivision_levels must be a non-negative integer, got {max_subdivision_levels}")

    T = model.T
    t_h = grid.t_h
    sigma = model.sigma
    r = model.r
    dxi = grid.dxi
    xi_max = grid.xi_max
    M_p = grid.M_p

    # Build spatial grid [0, xi_max]
    n_xi = round(xi_max / dxi)
    xi_grid = np.linspace(0.0, xi_max, n_xi + 1, dtype=np.float64)
    xi_grid[0] = 0.0
    idx_1 = round(1.0 / dxi)
    xi_grid[idx_1] = 1.0
    xi_grid[-1] = float(xi_max)

    # Initial condition at t = T: u(xi, T) = g(xi)
    payoff_grid = np.asarray(spec.payoff(xi_grid), dtype=np.float64)
    u_current = payoff_grid.copy()

    # Prescribed upper Dirichlet boundary functions:
    # Put: u(L, t) = L - 1 (exercise contact)
    # Call: u(L, t) = 0 (far-field domain truncation)
    is_put = spec.option_type == "put"
    L = float(xi_max)

    def get_upper_dirichlet(t_val: float) -> float:
        if is_put:
            return L - 1.0
        return 0.0

    # Nominal time grid from T down to t_h
    nominal_time_grid = np.linspace(T, t_h, M_p + 1, dtype=np.float64)

    # Tracking metrics
    accepted_times = [float(T)]
    step_violations = [0.0]  # Initial state satisfies u = g identically
    iterations_per_step: List[int] = []
    raw_residuals_per_step: List[float] = []
    normalized_residuals_per_step: List[float] = []
    active_nodes_per_step: List[int] = []
    upwind_fractions_per_step: List[float] = []
    retry_diagnostics: List[PenaltyRetryDiagnostic] = []
    total_retries = 0
    total_subdivisions = 0
    step_counter = 0

    # Recursive sub-stepping function
    def step_interval(
        u_start: np.ndarray,
        t_start: float,
        t_end: float,
        theta_scheme: float,
        subdiv_level: int,
    ) -> Tuple[np.ndarray, List[float]]:
        nonlocal total_retries, total_subdivisions, step_counter

        t_eval = t_end if theta_scheme == 1.0 else 0.5 * (t_start + t_end)
        g_new_bdry = get_upper_dirichlet(t_end)
        g_old_bdry = get_upper_dirichlet(t_start)

        if step_observer is not None:
            step_observer(step_counter, theta_scheme, t_eval, t_start, t_end)

        try:
            u_res, iters, raw_r, norm_r, n_act, upw_frac = solve_penalty_step(
                u_old=u_start,
                t_old=t_start,
                t_new=t_end,
                xi_grid=xi_grid,
                payoff_grid=payoff_grid,
                theta=theta_scheme,
                t_eval=t_eval,
                rho=rho,
                sigma=sigma,
                r=r,
                upper_dirichlet_new=g_new_bdry,
                upper_dirichlet_old=g_old_bdry,
                scheme="hybrid",
                max_iter=max_iter,
                atol=atol,
                rtol=rtol,
            )
            # Step succeeded
            step_counter += 1
            iterations_per_step.append(iters)
            raw_residuals_per_step.append(raw_r)
            normalized_residuals_per_step.append(norm_r)
            active_nodes_per_step.append(n_act)
            upwind_fractions_per_step.append(upw_frac)

            # Measure obstacle violation directly: max((g - u)^+)
            viol = float(np.max(np.maximum(payoff_grid - u_res, 0.0)))
            step_violations.append(viol)
            accepted_times.append(float(t_end))

            return u_res, [t_end]

        except RuntimeError as err:
            total_retries += 1
            if isinstance(err, PenaltyConvergenceError):
                retry_diagnostics.append(
                    PenaltyRetryDiagnostic(
                        t_start=t_start,
                        t_end=t_end,
                        subdiv_level=subdiv_level,
                        reason=err.reason,
                        raw_residual=err.raw_residual,
                        acceptance_threshold=err.acceptance_threshold,
                        normalized_residual=err.normalized_residual,
                        iterations=err.iterations,
                        active_set_consistent=err.active_set_consistent,
                    )
                )
            else:
                retry_diagnostics.append(
                    PenaltyRetryDiagnostic(
                        t_start=t_start,
                        t_end=t_end,
                        subdiv_level=subdiv_level,
                        reason="other_recorded_failure",
                        raw_residual=float("nan"),
                        acceptance_threshold=float("nan"),
                        normalized_residual=float("nan"),
                        iterations=0,
                        active_set_consistent=False,
                    )
                )

            if subdiv_level >= max_subdivision_levels:
                raise RuntimeError(
                    f"Penalty stage failed: active-set iteration did not converge on interval "
                    f"[{t_end:.6f}, {t_start:.6f}] after reaching maximum subdivision depth "
                    f"{max_subdivision_levels}. Error: {err}"
                )

            total_subdivisions += 1
            t_mid_sub = 0.5 * (t_start + t_end)

            # Retry interval as two half-steps using the exact same scheme (theta_scheme preserved)
            u_half, times_1 = step_interval(
                u_start=u_start,
                t_start=t_start,
                t_end=t_mid_sub,
                theta_scheme=theta_scheme,
                subdiv_level=subdiv_level + 1,
            )
            u_full, times_2 = step_interval(
                u_start=u_half,
                t_start=t_mid_sub,
                t_end=t_end,
                theta_scheme=theta_scheme,
                subdiv_level=subdiv_level + 1,
            )
            return u_full, times_1 + times_2

    # March through nominal intervals
    for k in range(M_p):
        t_old_k = nominal_time_grid[k]
        t_new_k = nominal_time_grid[k + 1]

        # Use implicit Euler (theta = 1.0) for first 2 nominal intervals, Crank-Nicolson (theta = 0.5) thereafter
        theta_k = 1.0 if k < 2 else 0.5

        u_current, _ = step_interval(
            u_start=u_current,
            t_start=t_old_k,
            t_end=t_new_k,
            theta_scheme=theta_k,
            subdiv_level=0,
        )

    handover_val_xi_1 = float(u_current[idx_1])
    max_viol = float(np.max(step_violations))

    # Check connected upper interior contact region for put
    upper_contact = False
    used_contact_threshold: Optional[float] = None
    if is_put:
        upper_contact, _, used_contact_threshold = check_put_interior_contact_region(
            u=u_current,
            xi_grid=xi_grid,
            payoff_grid=payoff_grid,
            local_violation=max_viol,
            min_adjacent_nodes=5,
        )

    return PenaltyStageResult(
        option_type=spec.option_type,
        spatial_grid=xi_grid,
        handover_profile=u_current,
        handover_time=float(t_h),
        handover_at_xi_1=handover_val_xi_1,
        accepted_times=np.array(accepted_times, dtype=np.float64),
        step_violations=np.array(step_violations, dtype=np.float64),
        max_violation=max_viol,
        iterations_per_step=iterations_per_step,
        raw_residuals_per_step=raw_residuals_per_step,
        normalized_residuals_per_step=normalized_residuals_per_step,
        active_nodes_per_step=active_nodes_per_step,
        upwind_fractions_per_step=upwind_fractions_per_step,
        num_retries=total_retries,
        num_subdivisions=total_subdivisions,
        upper_boundary_contact=upper_contact,
        settings={
            "r": r,
            "sigma": sigma,
            "T": T,
            "t_h": t_h,
            "t_min": grid.t_min,
            "N": grid.N,
            "M": grid.M,
            "rho": rho,
            "dxi": dxi,
            "xi_max": xi_max,
            "M_p": M_p,
            "max_iter": max_iter,
            "atol": atol,
            "rtol": rtol,
            "max_subdivision_levels": max_subdivision_levels,
        },
        retry_diagnostics=retry_diagnostics,
        upper_contact_threshold=used_contact_threshold,
    )


@dataclass(frozen=True)
class PenaltyContinuationResult:
    """Structured results from penalty full-horizon continuation on fixed spatial grid (Milestone 14)."""

    option_type: str
    spatial_grid: np.ndarray
    time_nodes: np.ndarray
    profile_history: List[np.ndarray]
    value_at_xi_1_history: np.ndarray
    target_time: float
    target_inception_value: Optional[float]
    last_accepted_time: float
    last_accepted_value: float
    step_violations: np.ndarray
    max_violation: float
    iterations_per_step: List[int]
    raw_residuals_per_step: List[float]
    normalized_residuals_per_step: List[float]
    active_nodes_per_step: List[int]
    upwind_fractions_per_step: List[float]
    num_retries: int
    num_subdivisions: int
    settings: Dict[str, Any]
    is_complete: bool = True
    failed_subinterval: Optional[Tuple[float, float]] = None
    failure_message: Optional[str] = None
    retry_diagnostics: List[PenaltyRetryDiagnostic] = field(default_factory=list)
    upper_contact_verified: Optional[bool] = None
    min_upper_contact_nodes: Optional[int] = None
    upper_contact_threshold: Optional[float] = None


def march_penalty_continuation(
    u_initial: np.ndarray,
    t_grid: np.ndarray,
    xi_grid: np.ndarray,
    spec: OptionSpec,
    model: ModelParams,
    rho: float = 1e9,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    max_iter: int = 20,
    max_subdivision_levels: int = 5,
    catch_failure: bool = False,
    record_all_profiles: bool = True,
) -> PenaltyContinuationResult:
    """March penalty solver from handover time t_h down to t_min on the fixed spatial grid.

    Uses midpoint Crank-Nicolson (theta = 0.5) throughout the entire continuation.
    Does NOT use profile transfer, front-fixing coordinates, or the free boundary as an input.

    Args:
        u_initial: Handover profile at t_grid[0] (length equal to xi_grid).
        t_grid: Decreasing calendar-time grid [t_h, ..., t_min] (e.g. quadratic M=800).
        xi_grid: Fixed uniform spatial grid on [0, xi_max].
        spec: OptionSpec (PutSpec or CallSpec).
        model: ModelParams containing r, sigma, T.
        rho: Penalty parameter (default: 1e9).
        atol: Absolute nonlinear residual tolerance (default: 1e-10).
        rtol: Relative nonlinear residual tolerance (default: 1e-10).
        max_iter: Maximum active-set iterations per solve (default: 20).
        max_subdivision_levels: Maximum retry subdivisions per nominal interval (default: 5).
        catch_failure: If True, returns incomplete result instead of raising on failure.
        record_all_profiles: If True, stores solution profile for every accepted step.

    Returns:
        PenaltyContinuationResult with complete trajectory, diagnostics, and residuals.
    """
    if len(t_grid) < 2:
        raise ValueError("t_grid must contain at least 2 time nodes.")
    if not np.all(np.isfinite(t_grid)):
        raise ValueError("All time nodes in t_grid must be finite numbers.")
    if np.any(t_grid <= 0.0):
        raise ValueError("All time nodes in t_grid must be strictly positive.")
    if not np.all(np.diff(t_grid) < 0.0):
        raise ValueError("t_grid must be strictly decreasing in calendar time.")

    num_xi = len(xi_grid)
    if num_xi < 3:
        raise ValueError("xi_grid must contain at least 3 nodes.")
    if not np.all(np.isfinite(xi_grid)):
        raise ValueError("All nodes in xi_grid must be finite.")
    if not np.all(np.diff(xi_grid) > 0.0):
        raise ValueError("xi_grid must be strictly increasing.")

    u_curr = np.asarray(u_initial, dtype=np.float64).copy()
    if len(u_curr) != num_xi:
        raise ValueError(f"u_initial length ({len(u_curr)}) does not match xi_grid ({num_xi}).")
    if not np.all(np.isfinite(u_curr)):
        raise ValueError("u_initial contains non-finite entries.")

    dxi = float(xi_grid[1] - xi_grid[0])
    idx_1 = int(round(1.0 / dxi))
    if idx_1 < 0 or idx_1 >= num_xi or not math.isclose(xi_grid[idx_1], 1.0, abs_tol=1e-8):
        raise ValueError("xi_grid does not contain xi = 1.0 at an exact grid node.")

    payoff_grid = np.asarray(spec.payoff(xi_grid), dtype=np.float64)
    is_put = spec.option_type == "put"
    L = float(xi_grid[-1])

    def get_upper_dirichlet(t_val: float) -> float:
        if is_put:
            return L - 1.0
        return 0.0

    current_t = float(t_grid[0])
    time_nodes = [current_t]
    profile_history = [u_curr.copy()] if record_all_profiles else []
    val_xi_1_history = [float(u_curr[idx_1])]
    initial_viol = float(np.max(np.maximum(payoff_grid - u_curr, 0.0)))
    step_violations = [initial_viol]

    iterations_per_step: List[int] = []
    raw_residuals_per_step: List[float] = []
    normalized_residuals_per_step: List[float] = []
    active_nodes_per_step: List[int] = []
    upwind_fractions_per_step: List[float] = []
    retry_diagnostics: List[PenaltyRetryDiagnostic] = []
    total_retries = 0
    total_subdivisions = 0

    upper_contact_verified: Optional[bool] = None
    min_upper_contact_nodes: Optional[int] = None
    used_contact_threshold: Optional[float] = None
    if is_put:
        upper_contact_verified = True
        init_ok, init_count, init_thresh = check_put_interior_contact_region(
            u=u_curr,
            xi_grid=xi_grid,
            payoff_grid=payoff_grid,
            local_violation=initial_viol,
            min_adjacent_nodes=5,
        )
        if not init_ok:
            upper_contact_verified = False
        min_upper_contact_nodes = init_count
        used_contact_threshold = init_thresh

    def step_interval(
        u_start: np.ndarray,
        t_start: float,
        t_end: float,
        subdiv_level: int,
    ) -> Tuple[np.ndarray, List[float], List[np.ndarray], List[float], List[float], List[int], List[float], List[float], List[int], List[float]]:
        nonlocal total_retries, total_subdivisions, upper_contact_verified, min_upper_contact_nodes, used_contact_threshold

        t_eval = 0.5 * (t_start + t_end)
        g_new_bdry = get_upper_dirichlet(t_end)
        g_old_bdry = get_upper_dirichlet(t_start)

        try:
            u_res, iters, raw_r, norm_r, n_act, upw_frac = solve_penalty_step(
                u_old=u_start,
                t_old=t_start,
                t_new=t_end,
                xi_grid=xi_grid,
                payoff_grid=payoff_grid,
                theta=0.5,  # Midpoint Crank-Nicolson throughout
                t_eval=t_eval,
                rho=rho,
                sigma=model.sigma,
                r=model.r,
                upper_dirichlet_new=g_new_bdry,
                upper_dirichlet_old=g_old_bdry,
                scheme="hybrid",
                max_iter=max_iter,
                atol=atol,
                rtol=rtol,
            )
            viol = float(np.max(np.maximum(payoff_grid - u_res, 0.0)))
            val_1 = float(u_res[idx_1])
            prof = [u_res.copy()] if record_all_profiles else []

            # Put contact region verification at accepted step
            if is_put:
                step_cont_ok, step_cont_count, step_thresh = check_put_interior_contact_region(
                    u=u_res,
                    xi_grid=xi_grid,
                    payoff_grid=payoff_grid,
                    local_violation=viol,
                    min_adjacent_nodes=5,
                )
                if not step_cont_ok:
                    upper_contact_verified = False
                if min_upper_contact_nodes is not None:
                    min_upper_contact_nodes = min(min_upper_contact_nodes, step_cont_count)
                used_contact_threshold = step_thresh

            return (
                u_res,
                [t_end],
                prof,
                [val_1],
                [viol],
                [iters],
                [raw_r],
                [norm_r],
                [n_act],
                [upw_frac],
            )

        except RuntimeError as err:
            total_retries += 1
            if isinstance(err, PenaltyConvergenceError):
                retry_diagnostics.append(
                    PenaltyRetryDiagnostic(
                        t_start=t_start,
                        t_end=t_end,
                        subdiv_level=subdiv_level,
                        reason=err.reason,
                        raw_residual=err.raw_residual,
                        acceptance_threshold=err.acceptance_threshold,
                        normalized_residual=err.normalized_residual,
                        iterations=err.iterations,
                        active_set_consistent=err.active_set_consistent,
                    )
                )
            else:
                retry_diagnostics.append(
                    PenaltyRetryDiagnostic(
                        t_start=t_start,
                        t_end=t_end,
                        subdiv_level=subdiv_level,
                        reason="other_recorded_failure",
                        raw_residual=float("nan"),
                        acceptance_threshold=float("nan"),
                        normalized_residual=float("nan"),
                        iterations=0,
                        active_set_consistent=False,
                    )
                )

            if subdiv_level >= max_subdivision_levels:
                raise RuntimeError(
                    f"Penalty continuation failed: active-set iteration did not converge on interval "
                    f"[{t_end:.6f}, {t_start:.6f}] after reaching maximum subdivision depth "
                    f"{max_subdivision_levels}. Error: {err}"
                )

            total_subdivisions += 1
            t_mid_sub = 0.5 * (t_start + t_end)

            # First half-step
            u_half, times_1, profs_1, vals_1, viols_1, iters_1, raw_1, norm_1, nact_1, upw_1 = step_interval(
                u_start=u_start,
                t_start=t_start,
                t_end=t_mid_sub,
                subdiv_level=subdiv_level + 1,
            )
            # Second half-step
            u_full, times_2, profs_2, vals_2, viols_2, iters_2, raw_2, norm_2, nact_2, upw_2 = step_interval(
                u_start=u_half,
                t_start=t_mid_sub,
                t_end=t_end,
                subdiv_level=subdiv_level + 1,
            )
            return (
                u_full,
                times_1 + times_2,
                profs_1 + profs_2,
                vals_1 + vals_2,
                viols_1 + viols_2,
                iters_1 + iters_2,
                raw_1 + raw_2,
                norm_1 + norm_2,
                nact_1 + nact_2,
                upw_1 + upw_2,
            )

    is_complete = True
    failed_subinterval = None
    failure_message = None

    M_nom = len(t_grid) - 1
    for k in range(M_nom):
        t_s = float(t_grid[k])
        t_e = float(t_grid[k + 1])
        try:
            u_curr, step_t, step_prof, step_v1, step_viols, step_iters, step_raw, step_norm, step_nact, step_upw = step_interval(
                u_start=u_curr,
                t_start=t_s,
                t_end=t_e,
                subdiv_level=0,
            )
            time_nodes.extend(step_t)
            if record_all_profiles:
                profile_history.extend(step_prof)
            val_xi_1_history.extend(step_v1)
            step_violations.extend(step_viols)
            iterations_per_step.extend(step_iters)
            raw_residuals_per_step.extend(step_raw)
            normalized_residuals_per_step.extend(step_norm)
            active_nodes_per_step.extend(step_nact)
            upwind_fractions_per_step.extend(step_upw)
        except RuntimeError as err:
            is_complete = False
            failed_subinterval = (t_e, t_s)
            failure_message = str(err)
            if not catch_failure:
                raise
            break

    target_time = float(t_grid[-1])
    last_accepted_time = float(time_nodes[-1])
    last_accepted_value = float(val_xi_1_history[-1])
    target_inc_val = last_accepted_value if is_complete else None
    max_viol = float(np.max(step_violations))

    return PenaltyContinuationResult(
        option_type=spec.option_type,
        spatial_grid=xi_grid,
        time_nodes=np.array(time_nodes, dtype=np.float64),
        profile_history=profile_history,
        value_at_xi_1_history=np.array(val_xi_1_history, dtype=np.float64),
        target_time=target_time,
        target_inception_value=target_inc_val,
        last_accepted_time=last_accepted_time,
        last_accepted_value=last_accepted_value,
        step_violations=np.array(step_violations, dtype=np.float64),
        max_violation=max_viol,
        iterations_per_step=iterations_per_step,
        raw_residuals_per_step=raw_residuals_per_step,
        normalized_residuals_per_step=normalized_residuals_per_step,
        active_nodes_per_step=active_nodes_per_step,
        upwind_fractions_per_step=upwind_fractions_per_step,
        num_retries=total_retries,
        num_subdivisions=total_subdivisions,
        settings={
            "option_type": spec.option_type,
            "r": model.r,
            "sigma": model.sigma,
            "T": model.T,
            "t_h": float(t_grid[0]),
            "t_min": target_time,
            "rho": rho,
            "dxi": dxi,
            "xi_max": L,
            "M": M_nom,
            "max_iter": max_iter,
            "atol": atol,
            "rtol": rtol,
            "max_subdivision_levels": max_subdivision_levels,
            "theta": 0.5,
        },
        is_complete=is_complete,
        failed_subinterval=failed_subinterval,
        failure_message=failure_message,
        retry_diagnostics=retry_diagnostics,
        upper_contact_verified=upper_contact_verified,
        min_upper_contact_nodes=min_upper_contact_nodes,
        upper_contact_threshold=used_contact_threshold,
    )
