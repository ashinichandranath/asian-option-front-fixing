"""
Exercise-boundary estimators and curvature diagnostics for Asian options (Milestone 10).

Provides boundary extraction methods at the penalty-to-front-fixing handover time t_h:
  - Unclipped linear gap formulation:
      Put:  ell(xi) = xi - 1,  gap(xi) = u_penalty(xi, t_h) - (xi - 1)
      Call: ell(xi) = 1 - xi,  gap(xi) = u_penalty(xi, t_h) - (1 - xi)
    The unclipped branch avoids the payoff kink at xi = 1 and prevents far-field zero
    values in the Call from being falsely classified as exercise contact.
  - Operational contact-detection threshold:
      epsilon = max(10 * E_pen, 1e-12)
    where E_pen is the maximum measured penalty obstacle violation across accepted steps.
    Epsilon is an empirical contact-detection threshold, NOT a certified boundary-error bound.
  - Connected contact region detection:
      Put:  Scanned inward from large xi (index N downward).
      Call: Scanned outward from xi = 0 (index 0 upward).
    Disconnected or isolated interior near-zero gaps are never classified as contact.
  - Three distinct estimators:
      E1: The contact node immediately adjacent to the continuation region.
      E2: Linear interpolation of the threshold contour gap = epsilon across the boundary cell.
          Estimates the epsilon contour, not the exact zero-gap boundary.
      E3: Linear regression of sqrt(gap) = m * xi + c using eligible continuation nodes,
          skipping nodes with gap <= 10 * epsilon and extrapolating to B = -c / m.
  - Curvature and resolution diagnostics:
      Theoretical boundary curvature:
        Put:  kappa = 2 / (sigma^2 * B^2) * [(B - 1) / t_h + r * B]
        Call: kappa = 2 / (sigma^2 * B^2) * [(1 - B) / t_h - r * B]
      Fitted curvature: 2 * m^2
      Discretization resolution ratio:
        resolution_ratio = (0.5 * kappa * h^2) / epsilon
      Screening threshold: resolution_ratio >= 100 for E3 usability.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .options import CallSpec, OptionSpec, PutSpec
from .params import GridParams, ModelParams
from .penalty import PenaltyStageResult


@dataclass(frozen=True)
class EstimatorResult:
    """Result of a single boundary estimator."""

    name: str
    estimate: Optional[float]
    is_valid: bool
    failure_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class E3FitDetails:
    """Detailed diagnostic metrics from the E3 linear regression."""

    slope_m: float
    intercept_c: float
    fitted_curvature: float  # 2 * m^2
    theoretical_curvature: float  # kappa(B)
    rmse: float
    max_residual: float
    selected_indices: List[int]
    selected_xi: List[float]
    selected_gaps: List[float]
    num_nodes_requested: int
    num_nodes_used: int


@dataclass(frozen=True)
class BoundaryEstimationResult:
    """Complete collection of boundary estimates and diagnostics at handover time t_h."""

    option_type: str
    t_h: float
    dxi: float
    rho: float
    epsilon: float
    contact_indices: List[int]
    contact_xi_range: Tuple[float, float]
    e1: EstimatorResult
    e2: EstimatorResult
    e3: EstimatorResult
    e3_details: Optional[E3FitDetails]
    theoretical_curvature: float
    resolution_ratio: float
    passes_resolution_threshold: bool
    is_usable: bool
    unusable_reason: Optional[str]
    fit_window_sensitivity: Dict[int, Optional[float]]
    penalty_diagnostics: Dict[str, Any]


def compute_unclipped_linear_gap(
    option_type: str,
    xi_grid: np.ndarray,
    u_profile: np.ndarray,
) -> np.ndarray:
    """Compute the unclipped linear gap u(xi, t_h) - ell(xi).

    Args:
        option_type: 'put' or 'call'.
        xi_grid: Array of spatial coordinates xi.
        u_profile: Array of option values u(xi, t_h).

    Returns:
        gap array of same shape as xi_grid.
    """
    if option_type == "put":
        ell = xi_grid - 1.0
    elif option_type == "call":
        ell = 1.0 - xi_grid
    else:
        raise ValueError(f"Unknown option_type '{option_type}', expected 'put' or 'call'.")
    return u_profile - ell


def compute_theoretical_curvature(
    option_type: str,
    B: float,
    t: float,
    r: float,
    sigma: float,
) -> float:
    """Compute the original-coordinate free boundary curvature kappa = u_xixi(B, t).

    Formulas retain the B^2 denominator from Milestone 4:
      Put:  kappa = 2 / (sigma^2 * B^2) * [(B - 1) / t + r * B]
      Call: kappa = 2 / (sigma^2 * B^2) * [(1 - B) / t - r * B]

    Args:
        option_type: 'put' or 'call'.
        B: Free boundary location (B > 0).
        t: Calendar time (t > 0).
        r: Risk-free rate (r >= 0).
        sigma: Volatility (sigma > 0).

    Returns:
        Curvature kappa > 0.
    """
    if B <= 0.0 or not math.isfinite(B):
        raise ValueError(f"Boundary B must be strictly positive and finite, got {B}")
    if t <= 0.0 or not math.isfinite(t):
        raise ValueError(f"Time t must be strictly positive and finite, got {t}")
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"Volatility sigma must be strictly positive and finite, got {sigma}")
    if r < 0.0 or not math.isfinite(r):
        raise ValueError(f"Interest rate r must be non-negative and finite, got {r}")

    denom = (sigma ** 2) * (B ** 2)
    if option_type == "put":
        bracket = (B - 1.0) / t + r * B
    elif option_type == "call":
        bracket = (1.0 - B) / t - r * B
    else:
        raise ValueError(f"Unknown option_type '{option_type}', expected 'put' or 'call'.")

    return (2.0 / denom) * bracket


def estimate_exercise_boundary(
    spec: OptionSpec,
    stage_result: PenaltyStageResult,
    r: float,
    sigma: float,
    t_h: Optional[float] = None,
    fit_window_nodes: int = 4,
    min_fit_nodes: int = 3,
    resolution_threshold: float = 100.0,
    locality_multiplier: float = 3.0,
) -> BoundaryEstimationResult:
    """Extract and assess hand-over exercise-boundary estimators E1, E2, E3.

    Args:
        spec: Option specification (PutSpec or CallSpec).
        stage_result: Result from run_penalty_startup_stage.
        r: Risk-free interest rate (r >= 0).
        sigma: Volatility (sigma > 0).
        t_h: Handover time (defaults to stage_result.handover_time).
        fit_window_nodes: Number of nearest continuation nodes for E3 fit (default: 4).
        min_fit_nodes: Minimum required usable nodes for E3 fit (default: 3).
        resolution_threshold: Screening threshold for resolution_ratio (default: 100.0).
        locality_multiplier: Multiplier for maximum local extrapolation distance (default: 3.0).

    Returns:
        BoundaryEstimationResult containing E1, E2, E3, curvature, and diagnostic metrics.

    Note on Usability vs Study-Level Readiness:
        The 'is_usable' flag indicates only that the local estimator screens passed
        (i.e. E3 is valid, in-domain, local, and resolution_ratio >= 100). It does NOT
        certify study-level grid/rho/window stability or asymptotic convergence.
    """
    option_type = spec.option_type
    if stage_result.option_type != option_type:
        raise ValueError(
            f"Option specification mismatch: spec is '{option_type}', but stage_result "
            f"is for '{stage_result.option_type}'."
        )

    if stage_result.max_violation < 0.0 or not math.isfinite(stage_result.max_violation):
        raise ValueError(
            f"Stage max_violation must be finite and non-negative, got {stage_result.max_violation}."
        )

    if min_fit_nodes < 2:
        raise ValueError(f"min_fit_nodes must be at least 2, got {min_fit_nodes}.")
    if fit_window_nodes < min_fit_nodes:
        raise ValueError(
            f"fit_window_nodes ({fit_window_nodes}) cannot be less than min_fit_nodes ({min_fit_nodes})."
        )

    if t_h is None:
        t_h = stage_result.handover_time

    xi_grid = np.asarray(stage_result.spatial_grid, dtype=np.float64)
    u_profile = np.asarray(stage_result.handover_profile, dtype=np.float64)
    N_nodes = len(xi_grid)
    if N_nodes < 4:
        raise ValueError("Spatial grid must contain at least 4 nodes.")
    if len(u_profile) != N_nodes:
        raise ValueError(f"Length mismatch: xi_grid has {N_nodes} nodes, u_profile has {len(u_profile)}.")
    if not np.all(np.isfinite(xi_grid)) or not np.all(np.isfinite(u_profile)):
        raise ValueError("Inputs contain non-finite (NaN or Inf) values.")

    # Validate 1D strictly increasing uniform grid
    diffs = np.diff(xi_grid)
    if np.any(diffs <= 0.0):
        raise ValueError("Spatial grid xi_grid must be strictly increasing.")
    h = float(diffs[0])
    if not np.allclose(diffs, h, atol=1e-12, rtol=1e-10):
        raise ValueError("Spatial grid xi_grid must be uniformly spaced.")
    xi_max = float(xi_grid[-1])

    # 1. Unclipped linear gap and operational threshold
    gap = compute_unclipped_linear_gap(option_type, xi_grid, u_profile)
    epsilon = max(10.0 * stage_result.max_violation, 1e-12)

    # 2. Identify connected contact region from the exercise side
    contact_indices: List[int] = []
    contact_failure_reason: Optional[str] = None

    if option_type == "put":
        # Scan inward from rightmost node N-1 down to 0
        if gap[-1] > epsilon:
            contact_failure_reason = (
                f"Put exercise boundary not contained in domain: right boundary node "
                f"xi={xi_grid[-1]} has gap={gap[-1]:.4e} > epsilon={epsilon:.4e}."
            )
        else:
            curr = N_nodes - 1
            while curr >= 0 and gap[curr] <= epsilon:
                contact_indices.append(curr)
                curr -= 1
            contact_indices.reverse()  # ascending order

            if len(contact_indices) == N_nodes:
                contact_failure_reason = "Entire domain detected in exercise contact (no continuation region)."
            elif len(contact_indices) == 0:
                contact_failure_reason = "No connected contact nodes found at right boundary."

    elif option_type == "call":
        # Scan outward from leftmost node 0 up to N-1
        if gap[0] > epsilon:
            contact_failure_reason = (
                f"Call exercise boundary not contained in domain: left boundary node "
                f"xi={xi_grid[0]} has gap={gap[0]:.4e} > epsilon={epsilon:.4e}."
            )
        else:
            curr = 0
            while curr < N_nodes and gap[curr] <= epsilon:
                contact_indices.append(curr)
                curr += 1

            if len(contact_indices) == N_nodes:
                contact_failure_reason = "Entire domain detected in exercise contact (no continuation region)."
            elif len(contact_indices) == 0:
                contact_failure_reason = "No connected contact nodes found at left boundary."

    if contact_indices:
        contact_xi_range = (float(xi_grid[contact_indices[0]]), float(xi_grid[contact_indices[-1]]))
    else:
        contact_xi_range = (float("nan"), float("nan"))

    # If contact region detection failed, return invalid estimators
    if contact_failure_reason is not None:
        fail_e1 = EstimatorResult("E1", None, False, contact_failure_reason)
        fail_e2 = EstimatorResult("E2", None, False, contact_failure_reason)
        fail_e3 = EstimatorResult("E3", None, False, contact_failure_reason)
        return BoundaryEstimationResult(
            option_type=option_type,
            t_h=t_h,
            dxi=h,
            rho=float(stage_result.settings.get("rho", 0.0)),
            epsilon=epsilon,
            contact_indices=contact_indices,
            contact_xi_range=contact_xi_range,
            e1=fail_e1,
            e2=fail_e2,
            e3=fail_e3,
            e3_details=None,
            theoretical_curvature=float("nan"),
            resolution_ratio=float("nan"),
            passes_resolution_threshold=False,
            is_usable=False,
            unusable_reason=contact_failure_reason,
            fit_window_sensitivity={},
            penalty_diagnostics={
                "max_violation": stage_result.max_violation,
                "max_raw_residual": max(stage_result.raw_residuals_per_step),
                "max_norm_residual": max(stage_result.normalized_residuals_per_step),
            },
        )

    # 3. Estimator E1: Contact node immediately adjacent to continuation region
    if option_type == "put":
        # Contact is [k, N-1], adjacent continuation node is k - 1
        k = contact_indices[0]
        e1_val = float(xi_grid[k])
        adj_cont_idx = k - 1
        adj_contact_idx = k
    else:  # call
        # Contact is [0, k], adjacent continuation node is k + 1
        k = contact_indices[-1]
        e1_val = float(xi_grid[k])
        adj_cont_idx = k + 1
        adj_contact_idx = k

    e1_res = EstimatorResult(
        name="E1",
        estimate=e1_val,
        is_valid=True,
        metadata={"node_index": adj_contact_idx, "adjacent_continuation_index": adj_cont_idx},
    )

    # 4. Estimator E2: Linear interpolation of threshold contour gap = epsilon
    xi_cont = xi_grid[adj_cont_idx]
    gap_cont = gap[adj_cont_idx]
    xi_contc = xi_grid[adj_contact_idx]
    gap_contc = gap[adj_contact_idx]

    denom_e2 = gap_cont - gap_contc
    if abs(denom_e2) < 1e-15:
        e2_res = EstimatorResult(
            name="E2",
            estimate=None,
            is_valid=False,
            failure_reason="Degenerate gap difference between adjacent nodes for E2 interpolation.",
        )
    else:
        # Linear interpolation of gap = epsilon between contact and continuation nodes
        e2_val = float(xi_contc + (epsilon - gap_contc) * (xi_cont - xi_contc) / denom_e2)
        e2_res = EstimatorResult(
            name="E2",
            estimate=e2_val,
            is_valid=True,
            metadata={
                "cell_bracket": (float(min(xi_contc, xi_cont)), float(max(xi_contc, xi_cont))),
                "threshold_epsilon": epsilon,
            },
        )

    # 5. Theoretical curvature reference & resolution ratio using preliminary boundary
    prelim_B = e2_res.estimate if e2_res.is_valid and e2_res.estimate is not None else e1_val
    try:
        kappa_ref = compute_theoretical_curvature(option_type, prelim_B, t_h, r, sigma)
    except Exception as exc:
        kappa_ref = float("nan")

    if math.isfinite(kappa_ref) and kappa_ref > 0.0:
        resolution_ratio = float((0.5 * kappa_ref * (h ** 2)) / epsilon)
        passes_res = bool(resolution_ratio >= resolution_threshold)
    else:
        resolution_ratio = 0.0
        passes_res = False

    # 6. Helper function to fit E3 for a given window size
    def fit_e3_regression(n_req: int) -> Tuple[EstimatorResult, Optional[E3FitDetails]]:
        """Fit sqrt(gap) = m * xi + c on n_req nearest eligible continuation nodes."""
        eligible_indices: List[int] = []

        if option_type == "put":
            # Search continuation nodes to the left of contact (decreasing index from adj_cont_idx)
            idx = adj_cont_idx
            while idx >= 0:
                if gap[idx] > 10.0 * epsilon:
                    eligible_indices.append(idx)
                    if len(eligible_indices) == n_req:
                        break
                idx -= 1
            eligible_indices.reverse()  # sort in increasing xi for stability

        else:  # call
            # Search continuation nodes to the right of contact (increasing index from adj_cont_idx)
            idx = adj_cont_idx
            while idx < N_nodes:
                if gap[idx] > 10.0 * epsilon:
                    eligible_indices.append(idx)
                    if len(eligible_indices) == n_req:
                        break
                idx += 1

        n_used = len(eligible_indices)
        if n_used < min_fit_nodes:
            return EstimatorResult(
                name="E3",
                estimate=None,
                is_valid=False,
                failure_reason=(
                    f"Insufficient eligible continuation nodes with gap > 10*epsilon: "
                    f"found {n_used}, required at least {min_fit_nodes}."
                ),
            ), None

        x_fit = xi_grid[eligible_indices]
        gap_fit = gap[eligible_indices]

        if np.any(gap_fit <= 0.0):
            return EstimatorResult(
                name="E3",
                estimate=None,
                is_valid=False,
                failure_reason="Non-positive gap encountered in continuation nodes selected for sqrt fit.",
            ), None

        y_fit = np.sqrt(gap_fit)

        # Fit y = m * x + c via 1D linear regression
        try:
            poly_coeff, residuals, _, _, _ = np.polyfit(x_fit, y_fit, 1, full=True)
            m = float(poly_coeff[0])
            c = float(poly_coeff[1])
        except Exception as e:
            return EstimatorResult(
                name="E3",
                estimate=None,
                is_valid=False,
                failure_reason=f"Linear regression failed: {str(e)}.",
            ), None

        if abs(m) < 1e-14 or not math.isfinite(m) or not math.isfinite(c):
            return EstimatorResult(
                name="E3",
                estimate=None,
                is_valid=False,
                failure_reason=f"Degenerate or non-finite regression slope m={m}.",
            ), None

        # Slope sign check
        if option_type == "put" and m >= 0.0:
            return EstimatorResult(
                name="E3",
                estimate=float(-c / m),
                is_valid=False,
                failure_reason=f"Invalid fit slope for Put: expected m < 0, got {m:.6e}.",
            ), None

        if option_type == "call" and m <= 0.0:
            return EstimatorResult(
                name="E3",
                estimate=float(-c / m),
                is_valid=False,
                failure_reason=f"Invalid fit slope for Call: expected m > 0, got {m:.6e}.",
            ), None

        B_est = float(-c / m)

        # In-domain check: root must lie within the computational domain [0, xi_max]
        if B_est < 0.0 or B_est > xi_max:
            return EstimatorResult(
                name="E3",
                estimate=B_est,
                is_valid=False,
                failure_reason=f"Estimated boundary {B_est:.6f} is outside computational domain [0, {xi_max:.4f}].",
            ), None

        # Appropriate exercise side check relative to continuation fitting nodes
        if option_type == "put" and B_est <= float(np.max(x_fit)):
            return EstimatorResult(
                name="E3",
                estimate=B_est,
                is_valid=False,
                failure_reason=(
                    f"Put estimated boundary {B_est:.6f} is not on the exercise side of its continuation "
                    f"fitting nodes (max fitting xi = {float(np.max(x_fit)):.6f})."
                ),
            ), None

        if option_type == "call" and B_est >= float(np.min(x_fit)):
            return EstimatorResult(
                name="E3",
                estimate=B_est,
                is_valid=False,
                failure_reason=(
                    f"Call estimated boundary {B_est:.6f} is not on the exercise side of its continuation "
                    f"fitting nodes (min fitting xi = {float(np.min(x_fit)):.6f})."
                ),
            ), None

        # Locality check relative to detected contact transition
        xi_contact_ref = float(xi_grid[adj_contact_idx])
        xi_cont_ref = float(xi_grid[adj_cont_idx])
        window_span = float(np.max(x_fit) - np.min(x_fit))
        nearest_fit_xi = float(np.max(x_fit) if option_type == "put" else np.min(x_fit))
        skipped_dist = float(abs(xi_cont_ref - nearest_fit_xi))
        locality_limit = locality_multiplier * (window_span + skipped_dist + h)
        dist_to_contact = abs(B_est - xi_contact_ref)

        if dist_to_contact > locality_limit:
            return EstimatorResult(
                name="E3",
                estimate=B_est,
                is_valid=False,
                failure_reason=(
                    f"Extrapolated boundary {B_est:.6f} is too distant from contact transition at {xi_contact_ref:.6f} "
                    f"(distance {dist_to_contact:.6f} > locality limit {locality_limit:.6f})."
                ),
            ), None

        # Necessary boundary bound check
        if option_type == "put":
            # Put necessary lower bound is 1.0
            if B_est < 1.0:
                return EstimatorResult(
                    name="E3",
                    estimate=B_est,
                    is_valid=False,
                    failure_reason=f"Estimated Put boundary {B_est:.6f} violates necessary bound B_p >= 1.0.",
                ), None
        elif option_type == "call":
            # Call necessary upper bound is 1 / (1 + r * t_h)
            bound_c = 1.0 / (1.0 + r * t_h)
            if B_est <= 0.0 or B_est > bound_c + 1e-12:
                return EstimatorResult(
                    name="E3",
                    estimate=B_est,
                    is_valid=False,
                    failure_reason=(
                        f"Estimated Call boundary {B_est:.6f} violates necessary bound "
                        f"0 < B_c <= {bound_c:.6f}."
                    ),
                ), None

        # Compute regression fit diagnostics
        y_pred = m * x_fit + c
        fit_resids = np.abs(y_fit - y_pred)
        rmse = float(np.sqrt(np.mean(fit_resids ** 2)))
        max_res = float(np.max(fit_resids))
        fitted_kappa = 2.0 * (m ** 2)

        try:
            theo_kappa = compute_theoretical_curvature(option_type, B_est, t_h, r, sigma)
        except Exception:
            theo_kappa = float("nan")

        details = E3FitDetails(
            slope_m=m,
            intercept_c=c,
            fitted_curvature=fitted_kappa,
            theoretical_curvature=theo_kappa,
            rmse=rmse,
            max_residual=max_res,
            selected_indices=eligible_indices,
            selected_xi=[float(x) for x in x_fit],
            selected_gaps=[float(g) for g in gap_fit],
            num_nodes_requested=n_req,
            num_nodes_used=n_used,
        )

        return EstimatorResult(
            name="E3",
            estimate=B_est,
            is_valid=True,
            metadata={
                "fitted_curvature": fitted_kappa,
                "theoretical_curvature": theo_kappa,
                "rmse": rmse,
                "max_residual": max_res,
                "selected_indices": eligible_indices,
            },
        ), details

    # Fit default E3 window
    e3_res, e3_det = fit_e3_regression(fit_window_nodes)

    # Multi-window sensitivity diagnostics (e.g. 3, 4, 5 nodes)
    sensitivity_dict: Dict[int, Optional[float]] = {}
    for w in [3, 4, 5]:
        w_res, _ = fit_e3_regression(w)
        sensitivity_dict[w] = w_res.estimate if w_res.is_valid else None

    # Compute final theoretical curvature using validated E3 boundary (or fallback to reference)
    final_theo_kappa = (
        e3_det.theoretical_curvature
        if e3_det is not None and math.isfinite(e3_det.theoretical_curvature)
        else kappa_ref
    )

    # Resolution ratio evaluated strictly with final_theo_kappa:
    # resolution_ratio = 0.5 * theoretical_curvature * h^2 / epsilon
    if math.isfinite(final_theo_kappa) and final_theo_kappa > 0.0:
        resolution_ratio = float((0.5 * final_theo_kappa * (h ** 2)) / epsilon)
        passes_res = bool(resolution_ratio >= resolution_threshold)
    else:
        resolution_ratio = 0.0
        passes_res = False

    # Local usability screening evaluation:
    # Requires valid E3 AND resolution_ratio >= resolution_threshold
    unusable_reasons: List[str] = []
    if not e3_res.is_valid:
        unusable_reasons.append(f"E3 invalid: {e3_res.failure_reason}")
    if not passes_res:
        unusable_reasons.append(
            f"Resolution ratio {resolution_ratio:.2f} below screening threshold {resolution_threshold:.1f}"
        )

    is_overall_usable = len(unusable_reasons) == 0
    final_unusable_reason = "; ".join(unusable_reasons) if unusable_reasons else None

    return BoundaryEstimationResult(
        option_type=option_type,
        t_h=t_h,
        dxi=h,
        rho=float(stage_result.settings.get("rho", 0.0)),
        epsilon=epsilon,
        contact_indices=contact_indices,
        contact_xi_range=contact_xi_range,
        e1=e1_res,
        e2=e2_res,
        e3=e3_res,
        e3_details=e3_det,
        theoretical_curvature=final_theo_kappa,
        resolution_ratio=resolution_ratio,
        passes_resolution_threshold=passes_res,
        is_usable=is_overall_usable,
        unusable_reason=final_unusable_reason,
        fit_window_sensitivity=sensitivity_dict,
        penalty_diagnostics={
            "max_violation": stage_result.max_violation,
            "max_raw_residual": max(stage_result.raw_residuals_per_step),
            "max_norm_residual": max(stage_result.normalized_residuals_per_step),
        },
    )
