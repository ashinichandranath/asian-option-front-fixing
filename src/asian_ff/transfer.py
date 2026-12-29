"""
Penalty-to-front-fixing profile transfer for Asian options (Milestone 11).

Provides high-accuracy profile transfer from the similarity-coordinate penalty
start-up stage at handover time t_h to the computational front-fixing grid x in [0, 1].

Key Methodological Elements:
  - Dynamic Boundary Extraction:
      Free boundary B_0 is determined from the verified Milestone 10 estimator (E3).
      It is never hard-coded or manually clamped.
  - Primary Spline Interpolation:
      Interpolates the original physical profile u(xi, t_h) itself using only
      continuation nodes plus the exact inserted boundary point:
        Put:  (B_0, B_0 - 1) with exact prescribed derivative u_xi(B_0) = +1.0.
              Left boundary (xi = 0): second-order forward derivative from penalty data.
        Call: (B_0, 1 - B_0) with exact prescribed derivative u_xi(B_0) = -1.0.
              Right boundary (xi = L): derivative zero as truncation approximation.
      SciPy's CubicSpline is configured with bc_type=((1, left_deriv), (1, right_deriv))
      and extrapolate=False. Boundary-node coincidence is handled without duplicates.
  - Front-Fixed Coordinate Mapping:
      Put:  xi = x * B_0.  At x = 0 inherits u(0); at x = 1, w(1) = B_0 - 1 exactly.
      Call: xi = B_0 / x for x > 0.  At x = 0, v(0) = 0 exactly without evaluating
            division by zero; at x = 1, v(1) = 1 - B_0 exactly.
            Queries beyond domain L are recorded as truncation approximations (value = 0).
  - Diagnostic Suite:
      Validates obstacle satisfaction, non-negativity, slope bounds, and convexity
      on grid nodes and a denser diagnostic sample. For the call, convexity is verified
      via non-decreasing nonuniform secant slopes d_i in physical coordinate xi.
      Separately records exact value residuals, analytic smooth-pasting residuals,
      three-point finite-difference smooth-pasting residuals, and boundary curvature.
  - Fallback:
      If CubicSpline fails profile checks, PCHIP is attempted with its own endpoint
      slopes recorded and validated. Failures are reported explicitly.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .boundary_estimation import (
    BoundaryEstimationResult,
    compute_theoretical_curvature,
    estimate_exercise_boundary,
)
from .options import CallSpec, OptionSpec, PutSpec
from .params import GridParams, ModelParams
from .penalty import PenaltyStageResult, run_penalty_startup_stage


@dataclass(frozen=True)
class ProfileDiagnostics:
    """Diagnostic evaluation metrics for transferred front-fixed profiles."""

    max_obstacle_violation: float
    max_nonnegativity_violation: float
    slope_lower_violation: float
    slope_upper_violation: float
    convexity_violation: float
    passes_obstacle: bool
    passes_nonnegativity: bool
    passes_slope: bool
    passes_convexity: bool
    all_passed: bool
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EndpointResiduals:
    """Exact, analytic, and discrete endpoint residuals at the free boundary x = 1."""

    exact_endpoint_value_residual: float
    analytic_smooth_pasting_residual: float
    finite_difference_smooth_pasting_residual: float
    finite_difference_derivative: float
    target_derivative: float
    boundary_curvature_interpolant: float
    boundary_curvature_theoretical: float
    boundary_curvature_residual: float


@dataclass(frozen=True)
class TransferResult:
    """Complete collection of transferred profile data, diagnostics, and metadata."""

    option_type: str
    B_0: float
    N: int
    dx: float
    x_grid: np.ndarray
    mapped_profile: np.ndarray
    interpolation_method: str  # 'cubic_spline' or 'pchip'
    is_valid: bool
    failure_reason: Optional[str]
    node_diagnostics: ProfileDiagnostics
    dense_diagnostics: ProfileDiagnostics
    endpoint_residuals: EndpointResiduals
    num_truncated_tail_queries: int
    settings: Dict[str, Any]


def evaluate_put_diagnostics(
    x_sample: np.ndarray,
    w_sample: np.ndarray,
    w_x_sample: np.ndarray,
    w_xx_sample: np.ndarray,
    B_0: float,
    tol_obs: float = 1e-6,
    tol_nonneg: float = 1e-7,
    tol_slope: float = 1e-4,
    tol_conv: float = 1e-4,
) -> ProfileDiagnostics:
    """Evaluate shape and bound diagnostics for the American Put front-fixed profile w(x)."""
    # 1. Obstacle: w(x) >= max(x * B_0 - 1, 0)
    payoff_sample = np.maximum(x_sample * B_0 - 1.0, 0.0)
    obs_diff = w_sample - payoff_sample
    min_obs = float(np.min(obs_diff))
    obs_viol = float(max(-min_obs, 0.0))
    passes_obs = bool(obs_viol <= tol_obs)

    # 2. Non-negativity: w(x) >= 0
    min_val = float(np.min(w_sample))
    nonneg_viol = float(max(-min_val, 0.0))
    passes_nonneg = bool(nonneg_viol <= tol_nonneg)

    # 3. Slope bounds: 0 <= w_x <= B_0
    min_slope = float(np.min(w_x_sample))
    max_slope = float(np.max(w_x_sample))
    slope_lower_viol = float(max(-min_slope, 0.0))
    slope_upper_viol = float(max(max_slope - B_0, 0.0))
    passes_slope = bool(slope_lower_viol <= tol_slope and slope_upper_viol <= tol_slope)

    # 4. Convexity: w_xx >= 0
    min_xx = float(np.min(w_xx_sample))
    conv_viol = float(max(-min_xx, 0.0))
    passes_conv = bool(conv_viol <= tol_conv)

    all_ok = passes_obs and passes_nonneg and passes_slope and passes_conv
    return ProfileDiagnostics(
        max_obstacle_violation=obs_viol,
        max_nonnegativity_violation=nonneg_viol,
        slope_lower_violation=slope_lower_viol,
        slope_upper_violation=slope_upper_viol,
        convexity_violation=conv_viol,
        passes_obstacle=passes_obs,
        passes_nonnegativity=passes_nonneg,
        passes_slope=passes_slope,
        passes_convexity=passes_conv,
        all_passed=all_ok,
        details={"min_obstacle_margin": min_obs, "min_value": min_val, "min_w_xx": min_xx},
    )


def evaluate_call_diagnostics(
    x_sample: np.ndarray,
    v_sample: np.ndarray,
    v_x_sample: np.ndarray,
    B_0: float,
    tol_obs: float = 1e-6,
    tol_nonneg: float = 1e-7,
    tol_slope: float = 1e-4,
    tol_conv: float = 1e-4,
) -> ProfileDiagnostics:
    """Evaluate shape and bound diagnostics for the American Call front-fixed profile v(x).

    Convexity is verified in physical similarity coordinates xi = B_0 / x using
    non-decreasing nonuniform secant slopes, as v_xx can naturally be negative.
    """
    # 1. Obstacle: v(x) >= max(1 - B_0 / x, 0) for x > 0; v(0) >= 0
    mask_pos = x_sample > 1e-12
    obs_viol = 0.0
    if np.any(mask_pos):
        xi_pos = B_0 / x_sample[mask_pos]
        payoff_pos = np.maximum(1.0 - xi_pos, 0.0)
        obs_diff = v_sample[mask_pos] - payoff_pos
        min_obs = float(np.min(obs_diff))
        obs_viol = float(max(-min_obs, 0.0))

    # Check x = 0 point explicitly
    if np.any(~mask_pos):
        v0_min = float(np.min(v_sample[~mask_pos]))
        obs_viol = max(obs_viol, float(max(-v0_min, 0.0)))
    passes_obs = bool(obs_viol <= tol_obs)

    # 2. Non-negativity: v(x) >= 0
    min_val = float(np.min(v_sample))
    nonneg_viol = float(max(-min_val, 0.0))
    passes_nonneg = bool(nonneg_viol <= tol_nonneg)

    # 3. Slope bounds: -1 <= u_xi <= 0 <==> 0 <= (x^2 / B_0) * v_x <= 1
    # This implies v_x >= 0 and scaled derivative <= 1.
    scaled_slope = (x_sample ** 2) * v_x_sample / B_0
    min_v_x = float(np.min(v_x_sample))
    max_scaled = float(np.max(scaled_slope))
    slope_lower_viol = float(max(-min_v_x, 0.0))
    slope_upper_viol = float(max(max_scaled - 1.0, 0.0))
    passes_slope = bool(slope_lower_viol <= tol_slope and slope_upper_viol <= tol_slope)

    # 4. Convexity: Non-decreasing secant slopes on finite physical coordinates
    # Filter x > 0 and sort mapped xi coordinates increasingly
    if np.count_nonzero(mask_pos) >= 3:
        xi_mapped = B_0 / x_sample[mask_pos]
        u_mapped = v_sample[mask_pos]
        sort_idx = np.argsort(xi_mapped)
        xi_sorted = xi_mapped[sort_idx]
        u_sorted = u_mapped[sort_idx]

        # Secant slopes d_i = (u_{i+1} - u_i) / (xi_{i+1} - xi_i)
        d_xi = np.diff(xi_sorted)
        valid_d = d_xi > 1e-12
        secant_slopes = np.diff(u_sorted)[valid_d] / d_xi[valid_d]

        if len(secant_slopes) >= 2:
            secant_diffs = np.diff(secant_slopes)
            min_sec_diff = float(np.min(secant_diffs))
            conv_viol = float(max(-min_sec_diff, 0.0))
        else:
            conv_viol = 0.0
    else:
        conv_viol = 0.0
    passes_conv = bool(conv_viol <= tol_conv)

    all_ok = passes_obs and passes_nonneg and passes_slope and passes_conv
    return ProfileDiagnostics(
        max_obstacle_violation=obs_viol,
        max_nonnegativity_violation=nonneg_viol,
        slope_lower_violation=slope_lower_viol,
        slope_upper_violation=slope_upper_viol,
        convexity_violation=conv_viol,
        passes_obstacle=passes_obs,
        passes_nonnegativity=passes_nonneg,
        passes_slope=passes_slope,
        passes_convexity=passes_conv,
        all_passed=all_ok,
        details={"min_value": min_val, "min_v_x": min_v_x, "max_scaled_slope": max_scaled},
    )


def transfer_penalty_to_front_fixing(
    spec: OptionSpec,
    stage_result: PenaltyStageResult,
    r: float,
    sigma: float,
    N_front: int = 200,
    boundary_result: Optional[BoundaryEstimationResult] = None,
    B_0: Optional[float] = None,
    t_h: Optional[float] = None,
    allow_pchip_fallback: bool = True,
    manufactured_mode: bool = False,
    tol_obs: float = 1e-6,
    tol_nonneg: float = 1e-7,
    tol_slope: float = 1e-4,
    tol_conv: float = 1e-4,
    tol_endpoint_val: float = 1e-12,
    tol_smooth_pasting: float = 1e-10,
    _force_primary_failure: bool = False,
) -> TransferResult:
    """Execute penalty-to-front-fixing profile transfer.

    Args:
        spec: Option specification (PutSpec or CallSpec).
        stage_result: Simulation output from run_penalty_startup_stage.
        r: Risk-free rate (r >= 0).
        sigma: Volatility (sigma > 0).
        N_front: Number of spatial intervals on [0, 1] (default: 200).
        boundary_result: Pre-computed boundary estimation result (optional).
        B_0: Pre-computed boundary location (optional; in production, must match E3).
        t_h: Handover calendar time (defaults to stage_result.handover_time).
        allow_pchip_fallback: Whether to attempt PCHIP if CubicSpline fails (default: True).
        manufactured_mode: If True, enables manufactured-profile testing with custom B_0.
            If False (production path), enforces full boundary estimator screening.
        tol_obs: Obstacle tolerance.
        tol_nonneg: Non-negativity tolerance.
        tol_slope: Slope violation tolerance.
        tol_conv: Convexity violation tolerance.
        tol_endpoint_val: Tolerance on exact endpoint value matching at boundary (default: 1e-12).
        tol_smooth_pasting: Tolerance on analytic smooth-pasting derivative residual (default: 1e-10).
        _force_primary_failure: Internal testing flag to simulate primary failure.

    Returns:
        TransferResult containing mapped profile, residuals, and diagnostic flags.
    """
    option_type = spec.option_type
    if stage_result.option_type != option_type:
        raise ValueError(
            f"Option spec '{option_type}' does not match stage result '{stage_result.option_type}'."
        )

    if t_h is None:
        t_h = stage_result.handover_time
    elif not math.isclose(stage_result.handover_time, t_h, abs_tol=1e-12):
        raise ValueError(
            f"Handover time mismatch: stage_result has {stage_result.handover_time}, caller passed {t_h}."
        )

    xi_raw = np.asarray(stage_result.spatial_grid, dtype=np.float64)
    u_raw = np.asarray(stage_result.handover_profile, dtype=np.float64)
    h_pen = float(xi_raw[1] - xi_raw[0])
    L = float(xi_raw[-1])

    # 1. Boundary Determination and Screening
    if not manufactured_mode:
        if boundary_result is None:
            boundary_result = estimate_exercise_boundary(spec, stage_result, r=r, sigma=sigma, t_h=t_h)

        # Validate consistency of boundary_result with stage data and option
        if boundary_result.option_type != option_type:
            raise ValueError(
                f"Boundary result option_type '{boundary_result.option_type}' does not match spec '{option_type}'."
            )
        if not math.isclose(boundary_result.t_h, t_h, abs_tol=1e-12):
            raise ValueError(
                f"Boundary result t_h={boundary_result.t_h} does not match handover time t_h={t_h}."
            )
        if not math.isclose(boundary_result.dxi, h_pen, abs_tol=1e-12):
            raise ValueError(
                f"Boundary result dxi={boundary_result.dxi} does not match stage grid spacing {h_pen}."
            )

        # Enforce boundary estimator screening before automatic transfer
        if not boundary_result.is_usable:
            raise ValueError(
                f"Cannot transfer profile: boundary estimator failed required screening: {boundary_result.unusable_reason}"
            )

        # Explicit B_0 input must not silently bypass production screening
        if B_0 is not None:
            if not math.isclose(float(B_0), float(boundary_result.e3.estimate), abs_tol=1e-8):
                raise ValueError(
                    f"Explicit boundary B_0={B_0} does not match verified estimator E3={boundary_result.e3.estimate}. "
                    "In production mode, B_0 must match the screened estimator. Use manufactured_mode=True for synthetic tests."
                )
        else:
            B_0 = float(boundary_result.e3.estimate)

    else:
        # Manufactured-test mode: validates finite, domain, and physical bounds
        if B_0 is None:
            if boundary_result is not None and boundary_result.e3.estimate is not None:
                B_0 = float(boundary_result.e3.estimate)
            else:
                raise ValueError("B_0 must be provided or available from boundary_result in manufactured_mode.")
        B_0 = float(B_0)
        if not math.isfinite(B_0) or B_0 <= 0.0:
            raise ValueError(f"Manufactured B_0 must be finite and positive, got {B_0}.")
        if B_0 > L:
            raise ValueError(f"Manufactured B_0={B_0} is outside the computational domain [0, {L}].")
        if option_type == "put" and B_0 < 1.0:
            raise ValueError(f"Manufactured Put boundary B_0={B_0} violates necessary bound B_p >= 1.0.")
        if option_type == "call":
            c_bound = 1.0 / (1.0 + r * t_h)
            if B_0 > c_bound + 1e-12:
                raise ValueError(f"Manufactured Call boundary B_0={B_0} violates necessary bound B_c <= {c_bound:.6f}.")

    # 2. Build continuation interpolation dataset
    # Continuation nodes are nodes in the continuation region (strictly outside contact)
    # and on the continuation side of the free boundary B_0.
    if option_type == "put":
        # Put exercise region is at large xi (indices >= k).
        # Continuation nodes are indices < k and xi < B_0.
        k_contact = boundary_result.contact_indices[0] if (boundary_result and boundary_result.contact_indices) else len(xi_raw)
        cont_mask = (np.arange(len(xi_raw)) < k_contact) & (xi_raw < (B_0 - 1e-12))
        xi_cont = xi_raw[cont_mask]
        u_cont = u_raw[cont_mask]

        # Insert exact boundary node: (B_0, B_0 - 1)
        xi_interp = np.append(xi_cont, B_0)
        u_interp = np.append(u_cont, B_0 - 1.0)

        # Left derivative at xi = 0: second-order forward difference from penalty data
        deriv_left = float((-3.0 * u_raw[0] + 4.0 * u_raw[1] - u_raw[2]) / (2.0 * h_pen))
        # Right derivative at xi = B_0: exact smooth-pasting u_xi(B_0) = +1.0
        deriv_right = 1.0
        bc_type_cs = ((1, deriv_left), (1, deriv_right))

    else:  # call
        # Call exercise region is at small xi (indices <= k).
        # Continuation nodes are indices > k and xi > B_0.
        k_contact = boundary_result.contact_indices[-1] if (boundary_result and boundary_result.contact_indices) else -1
        cont_mask = (np.arange(len(xi_raw)) > k_contact) & (xi_raw > (B_0 + 1e-12))
        xi_cont = xi_raw[cont_mask]
        u_cont = u_raw[cont_mask]

        # Prepend exact boundary node: (B_0, 1 - B_0)
        xi_interp = np.insert(xi_cont, 0, B_0)
        u_interp = np.insert(u_cont, 0, 1.0 - B_0)

        # Left derivative at xi = B_0: exact smooth-pasting u_xi(B_0) = -1.0
        deriv_left = -1.0
        # Right derivative at xi = L: truncation approximation u_xi(L) = 0.0
        deriv_right = 0.0
        bc_type_cs = ((1, deriv_left), (1, deriv_right))

    # Ensure strictly increasing interpolation coordinates
    if np.any(np.diff(xi_interp) <= 0.0):
        raise ValueError("Interpolation coordinates xi_interp are not strictly increasing.")

    # 3. Computational front-fixed grid on [0, 1]
    dx = 1.0 / N_front
    x_grid = np.linspace(0.0, 1.0, N_front + 1, dtype=np.float64)

    # 4. Helper to perform mapping and diagnostics for a given interpolant
    def evaluate_candidate_interpolant(
        method_name: str,
    ) -> Tuple[np.ndarray, ProfileDiagnostics, ProfileDiagnostics, EndpointResiduals, int]:
        num_tail_queries = 0

        if method_name == "cubic_spline":
            interpolant = CubicSpline(xi_interp, u_interp, bc_type=bc_type_cs, extrapolate=False)
        elif method_name == "pchip":
            interpolant = PchipInterpolator(xi_interp, u_interp, extrapolate=False)
        else:
            raise ValueError(f"Unknown interpolation method '{method_name}'")

        # Map to front-fixed grid
        mapped_profile = np.zeros(N_front + 1, dtype=np.float64)
        mapped_profile_x = np.zeros(N_front + 1, dtype=np.float64)
        mapped_profile_xx = np.zeros(N_front + 1, dtype=np.float64)

        if option_type == "put":
            # xi = x * B_0; w(x) = u(x * B_0)
            mapped_profile[0] = float(u_raw[0])
            mapped_profile_x[0] = float(interpolant(0.0, 1) * B_0)
            mapped_profile_xx[0] = float(interpolant(0.0, 2) * (B_0 ** 2))

            for j in range(1, N_front):
                xj = x_grid[j]
                xi_query = xj * B_0
                mapped_profile[j] = float(interpolant(xi_query))
                mapped_profile_x[j] = float(interpolant(xi_query, 1) * B_0)
                mapped_profile_xx[j] = float(interpolant(xi_query, 2) * (B_0 ** 2))

            # Set exact boundary endpoint
            mapped_profile[N_front] = B_0 - 1.0
            mapped_profile_x[N_front] = float(interpolant(B_0, 1) * B_0)
            mapped_profile_xx[N_front] = float(interpolant(B_0, 2) * (B_0 ** 2))

            # Dense diagnostic evaluation
            N_dense = 4 * N_front
            x_dense = np.linspace(0.5 * dx, 1.0 - 0.5 * dx, N_dense, dtype=np.float64)
            xi_dense = x_dense * B_0
            w_dense = interpolant(xi_dense)
            w_x_dense = interpolant(xi_dense, 1) * B_0
            w_xx_dense = interpolant(xi_dense, 2) * (B_0 ** 2)

            node_diag = evaluate_put_diagnostics(
                x_grid, mapped_profile, mapped_profile_x, mapped_profile_xx, B_0,
                tol_obs, tol_nonneg, tol_slope, tol_conv,
            )
            dense_diag = evaluate_put_diagnostics(
                x_dense, w_dense, w_x_dense, w_xx_dense, B_0,
                tol_obs, tol_nonneg, tol_slope, tol_conv,
            )

            # Endpoint smooth-pasting residuals
            target_deriv = B_0  # w_x(1) = B_0
            exact_val_res = abs(mapped_profile[N_front] - (B_0 - 1.0))
            analytic_sp_res = abs(mapped_profile_x[N_front] - target_deriv)
            # One-sided 3-point backward difference at x = 1: (3*w_N - 4*w_{N-1} + w_{N-2}) / (2*dx)
            fd_deriv = (3.0 * mapped_profile[N_front] - 4.0 * mapped_profile[N_front - 1] + mapped_profile[N_front - 2]) / (2.0 * dx)
            fd_sp_res = abs(fd_deriv - target_deriv)

        else:  # call
            # xi = B_0 / x; v(x) = u(B_0 / x)
            # Limiting endpoint x = 0 is set exactly to 0
            mapped_profile[0] = 0.0
            mapped_profile_x[0] = 0.0

            for j in range(1, N_front):
                xj = x_grid[j]
                xi_query = B_0 / xj
                if xi_query <= L:
                    val = float(interpolant(xi_query))
                    u_xi = float(interpolant(xi_query, 1))
                else:
                    # Truncation domain approximation
                    val = 0.0
                    u_xi = 0.0
                    num_tail_queries += 1
                mapped_profile[j] = val
                # v_x(x) = - (B_0 / x^2) * u_xi(B_0 / x)
                mapped_profile_x[j] = float(- (B_0 / (xj ** 2)) * u_xi)

            # Set exact boundary endpoint
            mapped_profile[N_front] = 1.0 - B_0
            u_xi_1 = float(interpolant(B_0, 1))
            mapped_profile_x[N_front] = float(- B_0 * u_xi_1)

            # Dense diagnostic evaluation
            N_dense = 4 * N_front
            x_dense = np.linspace(0.5 * dx, 1.0 - 0.5 * dx, N_dense, dtype=np.float64)
            v_dense = np.zeros(N_dense, dtype=np.float64)
            v_x_dense = np.zeros(N_dense, dtype=np.float64)
            for k in range(N_dense):
                xd = x_dense[k]
                xi_q = B_0 / xd
                if xi_q <= L:
                    v_dense[k] = float(interpolant(xi_q))
                    v_x_dense[k] = float(- (B_0 / (xd ** 2)) * interpolant(xi_q, 1))
                else:
                    v_dense[k] = 0.0
                    v_x_dense[k] = 0.0

            node_diag = evaluate_call_diagnostics(
                x_grid, mapped_profile, mapped_profile_x, B_0,
                tol_obs, tol_nonneg, tol_slope, tol_conv,
            )
            dense_diag = evaluate_call_diagnostics(
                x_dense, v_dense, v_x_dense, B_0,
                tol_obs, tol_nonneg, tol_slope, tol_conv,
            )

            # Endpoint smooth-pasting residuals
            target_deriv = B_0  # v_x(1) = B_0
            exact_val_res = max(abs(mapped_profile[N_front] - (1.0 - B_0)), abs(mapped_profile[0] - 0.0))
            analytic_sp_res = abs(mapped_profile_x[N_front] - target_deriv)
            # One-sided 3-point backward difference at x = 1: (3*v_N - 4*v_{N-1} + v_{N-2}) / (2*dx)
            fd_deriv = (3.0 * mapped_profile[N_front] - 4.0 * mapped_profile[N_front - 1] + mapped_profile[N_front - 2]) / (2.0 * dx)
            fd_sp_res = abs(fd_deriv - target_deriv)

        # Boundary curvature comparison
        # Spline second derivative at B_0: u_xixi(B_0)
        try:
            interp_curv = float(interpolant(B_0, 2))
        except Exception:
            interp_curv = float("nan")

        try:
            theo_curv = compute_theoretical_curvature(option_type, B_0, t_h, r, sigma)
        except Exception:
            theo_curv = float("nan")

        curv_res = abs(interp_curv - theo_curv) if math.isfinite(interp_curv) and math.isfinite(theo_curv) else float("nan")

        resids = EndpointResiduals(
            exact_endpoint_value_residual=exact_val_res,
            analytic_smooth_pasting_residual=analytic_sp_res,
            finite_difference_smooth_pasting_residual=fd_sp_res,
            finite_difference_derivative=fd_deriv,
            target_derivative=target_deriv,
            boundary_curvature_interpolant=interp_curv,
            boundary_curvature_theoretical=theo_curv,
            boundary_curvature_residual=curv_res,
        )

        return mapped_profile, node_diag, dense_diag, resids, num_tail_queries

    # Acceptance validation function requiring all criteria:
    # 1. Finite mapped values
    # 2. Passing node and dense shape checks
    # 3. Passing exact endpoint-value matching (<= tol_endpoint_val)
    # 4. Passing analytic smooth-pasting condition (<= tol_smooth_pasting)
    def check_candidate_acceptance(
        m_prof: np.ndarray,
        nd: ProfileDiagnostics,
        dd: ProfileDiagnostics,
        er: EndpointResiduals,
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if not np.all(np.isfinite(m_prof)):
            reasons.append("Mapped profile contains non-finite values.")
        if not nd.all_passed:
            reasons.append(f"Grid node shape diagnostics failed: {nd.details}")
        if not dd.all_passed:
            reasons.append(f"Dense sample shape diagnostics failed: {dd.details}")
        if er.exact_endpoint_value_residual > tol_endpoint_val:
            reasons.append(
                f"Endpoint value residual {er.exact_endpoint_value_residual:.2e} > tolerance {tol_endpoint_val:.2e}."
            )
        if er.analytic_smooth_pasting_residual > tol_smooth_pasting:
            reasons.append(
                f"Analytic smooth-pasting residual {er.analytic_smooth_pasting_residual:.2e} > tolerance {tol_smooth_pasting:.2e}."
            )
        return len(reasons) == 0, reasons

    # Try primary CubicSpline
    prof_cs, n_diag_cs, d_diag_cs, ep_res_cs, n_tail_cs = evaluate_candidate_interpolant("cubic_spline")
    cs_accepted, cs_reasons = check_candidate_acceptance(prof_cs, n_diag_cs, d_diag_cs, ep_res_cs)

    if _force_primary_failure:
        cs_accepted = False
        cs_reasons.append("Simulated primary failure (_force_primary_failure=True).")

    prof = prof_cs
    n_diag = n_diag_cs
    d_diag = d_diag_cs
    ep_res = ep_res_cs
    n_tail = n_tail_cs
    is_valid = cs_accepted
    method_used = "cubic_spline"
    failure_reason = None
    fallback_diag_dict: Optional[Dict[str, Any]] = None

    if not is_valid:
        primary_failure_msg = "; ".join(cs_reasons)
        if allow_pchip_fallback:
            # Attempt PCHIP fallback
            prof_p, n_diag_p, d_diag_p, ep_res_p, n_tail_p = evaluate_candidate_interpolant("pchip")
            pchip_accepted, pchip_reasons = check_candidate_acceptance(prof_p, n_diag_p, d_diag_p, ep_res_p)
            fallback_diag_dict = {
                "method": "pchip",
                "node_diagnostics": n_diag_p,
                "dense_diagnostics": d_diag_p,
                "endpoint_residuals": ep_res_p,
                "reasons": pchip_reasons,
            }
            if pchip_accepted:
                prof = prof_p
                n_diag = n_diag_p
                d_diag = d_diag_p
                ep_res = ep_res_p
                n_tail = n_tail_p
                is_valid = True
                method_used = "pchip"
            else:
                failure_reason = (
                    f"CubicSpline rejected: [{primary_failure_msg}]. "
                    f"PCHIP fallback rejected: [{'; '.join(pchip_reasons)}]."
                )
        else:
            failure_reason = f"CubicSpline rejected: [{primary_failure_msg}] and fallback is disabled."

    return TransferResult(
        option_type=option_type,
        B_0=B_0,
        N=N_front,
        dx=dx,
        x_grid=x_grid,
        mapped_profile=prof,
        interpolation_method=method_used,
        is_valid=is_valid,
        failure_reason=failure_reason,
        node_diagnostics=n_diag,
        dense_diagnostics=d_diag,
        endpoint_residuals=ep_res,
        num_truncated_tail_queries=n_tail,
        settings={
            "r": r,
            "sigma": sigma,
            "t_h": t_h,
            "N_front": N_front,
            "manufactured_mode": manufactured_mode,
            "tol_obs": tol_obs,
            "tol_nonneg": tol_nonneg,
            "tol_slope": tol_slope,
            "tol_conv": tol_conv,
            "tol_endpoint_val": tol_endpoint_val,
            "tol_smooth_pasting": tol_smooth_pasting,
            "primary_diagnostics": {
                "method": "cubic_spline",
                "accepted": cs_accepted,
                "reasons": cs_reasons,
                "endpoint_residuals": ep_res_cs,
            },
            "fallback_diagnostics": fallback_diag_dict,
        },
    )
