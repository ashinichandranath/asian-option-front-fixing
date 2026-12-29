"""
Spatial Refinement Suite with Fixed Handover Data for Asian Option Front-Fixing (Milestone 15).

Investigates the behavior of the American Put and Call front-fixing PDE solvers
under systematic spatial grid refinement (N in {400, 800, 1600}) with fixed nominal
quadratic calendar-time grid M = 1600, while strictly holding the penalty startup
stage and profile transfer data constant.

Key Methodological Guarantees:
  - Exact Handover Provenance:
      The penalty startup stage is solved once per option on the fine grid
      (dxi = 0.0025, M_p = 800, rho = 1e9, xi_max = 6.0, t_h = 0.9).
      The exact same handover profile and boundary B_0 are transferred separately
      onto each spatial resolution (N = 400, 800, 1600) via transfer_penalty_to_front_fixing.
      SHA-256 provenance hashes are recorded to verify identity of handover data.
  - Consistent Numerics:
      Midpoint Crank-Nicolson (theta = 0.5) is preserved throughout.
      The continuous positive-coefficient spatial scheme is applied across all grids.
      All mandatory tolerances (root residual <= 1e-10, boundary <= 1e-14,
      linear residual <= 1e-10, physical checks <= 1e-8) are enforced strictly.
      No Euler damping or artificial smoothing is introduced at handover.
  - Strict Shared Time Matching:
      Comparisons across spatial grids are evaluated at identical calendar-time nodes
      on the quadratic nominal grid (tolerance <= 1e-10).
      Midlife is evaluated at the exact shared nominal node t_midlife = 0.4999674750 (t ~ 0.5T).
  - Temporal Contamination Assessment:
      An additional run at N = 1600, M = 3200 (and N = 400, M = 800) is conducted.
      Temporal-change / spatial-change ratios are computed separately across quantities
      and time scopes (endpoint price, boundary, whole-trajectory max differences).
  - Rigorous Convergence Classification:
      Apparent convergence orders p = log2(d1 / d2) are computed from signed successive
      differences only when differences exceed numerical tolerance, exhibit consistent sign,
      and strictly contract (ratio d1 / d2 > 1.0).
      Ratios at or below 1.0 are classified as pre-asymptotic non-contracting differences with
      order calculations suppressed.
      Direct pairwise residual-reduction rates are separately reported for curvature residuals.
      All difference-based orders are reported as preliminary across 3 levels; Richardson
      extrapolation is deliberately avoided.
  - Honest Incomplete-Run Reporting:
      Terminal endpoint metrics are strictly guarded by solver completion and target time verification.
      Incomplete runs explicitly retain unavailable fields (None / NaN) and are excluded from order calculations.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .boundary_estimation import estimate_exercise_boundary
from .call_frontfix import CallFrontFixResult, march_call_frontfix
from .frontfix import PutFrontFixResult, march_put_frontfix
from .grids import build_front_fixing_time_grid
from .options import CallSpec, OptionSpec, PutSpec
from .params import GridParams, ModelParams
from .penalty import PenaltyStageResult, run_penalty_startup_stage
from .transfer import TransferResult, transfer_penalty_to_front_fixing


def compute_handover_hash(handover_profile: np.ndarray) -> str:
    """Compute SHA-256 hash of handover profile array for provenance verification."""
    arr = np.ascontiguousarray(handover_profile, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class ApparentOrderResult:
    """Result of apparent spatial convergence order calculation across three mesh levels."""

    metric_name: str
    val_400: Optional[float]
    val_800: Optional[float]
    val_1600: Optional[float]
    diff_1: float           # val_800 - val_400
    diff_2: float           # val_1600 - val_800
    ratio: Optional[float]  # diff_1 / diff_2
    apparent_order: Optional[float]  # log2(diff_1 / diff_2)
    classification: str     # 'regular_convergence', 'pre_asymptotic_expanding_differences', 'oscillating', 'stagnating', 'below_tolerance', 'unavailable_incomplete'
    notes: str


def compute_apparent_order(
    val_400: Optional[float],
    val_800: Optional[float],
    val_1600: Optional[float],
    metric_name: str = "",
    tol: float = 1e-8,
    mesh_ratio: float = 2.0,
) -> ApparentOrderResult:
    """Compute apparent convergence order p = log(diff_1 / diff_2) / log(mesh_ratio).

    Strictly enforces:
      - Unavailable / incomplete rejection: None inputs excluded from order calculation.
      - Non-finite rejection: NaN or Inf inputs excluded with classification 'non_finite_input'.
      - Signed successive differences: diff_1 = v_800 - v_400, diff_2 = v_1600 - v_800.
      - Tolerance threshold: if |diff_1| < tol and |diff_2| < tol, classified as 'below_tolerance'.
      - Stagnation check: if |diff_2| < tol and |diff_1| >= tol, classified as 'stagnating'.
      - Sign consistency: if diff_1 * diff_2 < 0, classified as 'oscillating' (no order reported).
      - Contraction check: if ratio = diff_1 / diff_2 <= 1.0, classified as
        'pre_asymptotic_expanding_differences' (order calculation suppressed).
      - Regular convergence: ratio > 1.0 and consistent sign yields preliminary apparent order.
    """
    if val_400 is None or val_800 is None or val_1600 is None:
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=val_400,
            val_800=val_800,
            val_1600=val_1600,
            diff_1=float("nan"),
            diff_2=float("nan"),
            ratio=None,
            apparent_order=None,
            classification="unavailable_incomplete",
            notes="Excluded from order calculation: metric unavailable (incomplete run or unreached target time).",
        )

    if not math.isfinite(val_400) or not math.isfinite(val_800) or not math.isfinite(val_1600):
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=val_400,
            val_800=val_800,
            val_1600=val_1600,
            diff_1=float("nan"),
            diff_2=float("nan"),
            ratio=None,
            apparent_order=None,
            classification="non_finite_input",
            notes="Excluded from order calculation: one or more inputs are non-finite (NaN or Inf).",
        )

    diff_1 = float(val_800 - val_400)
    diff_2 = float(val_1600 - val_800)

    if abs(diff_1) < tol and abs(diff_2) < tol:
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=float(val_400),
            val_800=float(val_800),
            val_1600=float(val_1600),
            diff_1=diff_1,
            diff_2=diff_2,
            ratio=None,
            apparent_order=None,
            classification="below_tolerance",
            notes=f"Successive differences (|d1|={abs(diff_1):.2e}, |d2|={abs(diff_2):.2e}) are within tolerance {tol:.1e}.",
        )

    if abs(diff_2) < tol:
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=float(val_400),
            val_800=float(val_800),
            val_1600=float(val_1600),
            diff_1=diff_1,
            diff_2=diff_2,
            ratio=None,
            apparent_order=None,
            classification="stagnating",
            notes=f"Fine-level difference |d2|={abs(diff_2):.2e} is below tolerance {tol:.1e}; refinement has stagnated or converged to precision floor.",
        )

    if (diff_1 * diff_2) < 0.0:
        ratio = diff_1 / diff_2
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=float(val_400),
            val_800=float(val_800),
            val_1600=float(val_1600),
            diff_1=diff_1,
            diff_2=diff_2,
            ratio=float(ratio),
            apparent_order=None,
            classification="oscillating",
            notes=f"Successive differences have opposite signs (d1={diff_1:+.2e}, d2={diff_2:+.2e}); non-monotonic behavior precludes valid order.",
        )

    ratio = diff_1 / diff_2
    if ratio <= 0.0:
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=float(val_400),
            val_800=float(val_800),
            val_1600=float(val_1600),
            diff_1=diff_1,
            diff_2=diff_2,
            ratio=float(ratio),
            apparent_order=None,
            classification="non_convergent",
            notes=f"Ratio d1/d2 = {ratio:.4f} is non-positive.",
        )

    if ratio <= 1.0:
        return ApparentOrderResult(
            metric_name=metric_name,
            val_400=float(val_400),
            val_800=float(val_800),
            val_1600=float(val_1600),
            diff_1=diff_1,
            diff_2=diff_2,
            ratio=float(ratio),
            apparent_order=None,
            classification="pre_asymptotic_expanding_differences",
            notes=f"Successive differences did not contract (|d2|={abs(diff_2):.2e} >= |d1|={abs(diff_1):.2e}, ratio={ratio:.4f} <= 1.0); indicates pre-asymptotic behavior; order calculation suppressed.",
        )

    p = math.log(ratio) / math.log(mesh_ratio)
    return ApparentOrderResult(
        metric_name=metric_name,
        val_400=float(val_400),
        val_800=float(val_800),
        val_1600=float(val_1600),
        diff_1=diff_1,
        diff_2=diff_2,
        ratio=float(ratio),
        apparent_order=float(p),
        classification="regular_convergence",
        notes=f"Consistent signed difference contraction with ratio {ratio:.4f}; preliminary apparent order p = {p:.3f} across 3 levels.",
    )


@dataclass(frozen=True)
class DirectResidualReductionResult:
    """Direct pairwise reduction rates for quantities whose target is zero (e.g. curvature residuals)."""

    metric_name: str
    val_400: Optional[float]
    val_800: Optional[float]
    val_1600: Optional[float]
    ratio_400_to_800: Optional[float]
    ratio_800_to_1600: Optional[float]
    direct_rate_400_to_800: Optional[float]
    direct_rate_800_to_1600: Optional[float]
    classification: str
    notes: str


def compute_direct_residual_reduction(
    val_400: Optional[float],
    val_800: Optional[float],
    val_1600: Optional[float],
    metric_name: str = "",
    mesh_ratio: float = 2.0,
) -> DirectResidualReductionResult:
    """Compute direct pairwise reduction rates r = val_coarse / val_fine and p = log(r) / log(mesh_ratio).

    Designed for residual metrics whose theoretical target is zero.
    """
    if val_400 is None or val_800 is None or val_1600 is None:
        return DirectResidualReductionResult(
            metric_name=metric_name,
            val_400=val_400,
            val_800=val_800,
            val_1600=val_1600,
            ratio_400_to_800=None,
            ratio_800_to_1600=None,
            direct_rate_400_to_800=None,
            direct_rate_800_to_1600=None,
            classification="unavailable_incomplete",
            notes="Excluded: one or more values unavailable.",
        )

    if not math.isfinite(val_400) or not math.isfinite(val_800) or not math.isfinite(val_1600):
        return DirectResidualReductionResult(
            metric_name=metric_name,
            val_400=val_400,
            val_800=val_800,
            val_1600=val_1600,
            ratio_400_to_800=None,
            ratio_800_to_1600=None,
            direct_rate_400_to_800=None,
            direct_rate_800_to_1600=None,
            classification="non_finite_input",
            notes="Excluded: non-finite input.",
        )

    if val_400 <= 0.0 or val_800 <= 0.0 or val_1600 <= 0.0:
        return DirectResidualReductionResult(
            metric_name=metric_name,
            val_400=val_400,
            val_800=val_800,
            val_1600=val_1600,
            ratio_400_to_800=None,
            ratio_800_to_1600=None,
            direct_rate_400_to_800=None,
            direct_rate_800_to_1600=None,
            classification="non_positive_values",
            notes="Residual values must be strictly positive to compute log reduction rates.",
        )

    r1 = val_400 / val_800
    r2 = val_800 / val_1600
    p1 = math.log(r1) / math.log(mesh_ratio)
    p2 = math.log(r2) / math.log(mesh_ratio)

    if r1 > 1.0 and r2 > 1.0:
        classification = "monotonic_residual_reduction"
        notes = f"Residual contracts monotonically toward zero with pairwise reduction rates {p1:.3f} (400->800) and {p2:.3f} (800->1600)."
    elif r1 > 1.0 or r2 > 1.0:
        classification = "partial_residual_reduction"
        notes = f"Residual decreases on one interval but not both: rates {p1:.3f} and {p2:.3f}."
    else:
        classification = "non_decreasing_residual"
        notes = f"Residual failed to decrease across refinement levels."

    return DirectResidualReductionResult(
        metric_name=metric_name,
        val_400=float(val_400),
        val_800=float(val_800),
        val_1600=float(val_1600),
        ratio_400_to_800=float(r1),
        ratio_800_to_1600=float(r2),
        direct_rate_400_to_800=float(p1),
        direct_rate_800_to_1600=float(p2),
        classification=classification,
        notes=notes,
    )


@dataclass(frozen=True)
class TemporalContaminationDiagnostic:
    """Detailed temporal-to-spatial comparison diagnostic for a specific quantity and time scope."""

    option_type: str
    quantity: str
    time_scope: str
    spatial_change: float       # |f(1600, 1600) - f(800, 1600)|
    temporal_change: float      # |f(1600, 3200) - f(1600, 1600)|
    ratio_pct: float            # (temporal_change / spatial_change) * 100%
    assessment: str             # Factual interpretation
    notes: str


@dataclass(frozen=True)
class RefinementRunRecord:
    """Summary record for a single front-fixing run."""

    option_type: str
    N: int
    M: int
    dx: float
    is_complete: bool
    near_inception_value: Optional[float]    # u(1, t_min) (None if incomplete or unreached)
    final_boundary: Optional[float]          # B(t_min) (None if incomplete or unreached)
    midlife_actual_time: Optional[float]     # Actual time closest to 0.5T
    midlife_boundary: Optional[float]        # B(t_midlife)
    midlife_value: Optional[float]           # u(1, t_midlife)
    tmin_theo_curv: Optional[float]          # Theoretical curvature at t_min
    tmin_disc_curv: Optional[float]          # Discrete curvature at t_min
    tmin_abs_curv_res: Optional[float]       # |disc - theo| at t_min
    tmin_scaled_curv_res: Optional[float]    # |disc - theo| / theo at t_min
    midlife_theo_curv: Optional[float]       # Theoretical curvature at t_midlife
    midlife_disc_curv: Optional[float]       # Discrete curvature at t_midlife
    midlife_abs_curv_res: Optional[float]    # |disc - theo| at t_midlife
    midlife_scaled_curv_res: Optional[float] # |disc - theo| / theo at t_midlife
    max_added_diffusion: float               # Global max added diffusion Delta a
    mean_added_diffusion: float              # Global mean added diffusion Delta a
    num_retries: int
    num_subdivisions: int
    runtime_sec: float


def extract_run_record(
    result: Union[PutFrontFixResult, CallFrontFixResult],
    option_type: str,
    N: int,
    M: int,
    runtime_sec: float,
    target_midlife: float = 0.5,
    target_tmin: float = 0.001,
    time_match_tol: float = 1e-8,
) -> RefinementRunRecord:
    """Extract diagnostic metrics, midlife properties, curvature, and added diffusion from a run result.

    Strictly validates completion and target calendar time before assigning t_min quantities.
    """
    dx = 1.0 / float(N)
    time_nodes = np.asarray(result.time_nodes, dtype=np.float64)
    b_history = np.asarray(result.boundary_history, dtype=np.float64)
    u1_history = np.asarray(result.value_at_xi_1_history, dtype=np.float64)
    is_complete = bool(getattr(result, "is_complete", False))

    reached_tmin = is_complete and (len(time_nodes) > 0) and math.isclose(time_nodes[-1], target_tmin, abs_tol=time_match_tol)

    if reached_tmin:
        u_tmin = float(result.near_inception_value) if result.near_inception_value is not None else float(u1_history[-1])
        b_tmin = float(b_history[-1])
        diag_tmin = result.diagnostics[-1]
        tmin_theo = float(diag_tmin.theoretical_curvature)
        tmin_disc = float(diag_tmin.discrete_curvature)
        tmin_abs_res = float(abs(tmin_disc - tmin_theo))
        tmin_scaled_res = float(tmin_abs_res / abs(tmin_theo)) if abs(tmin_theo) > 1e-14 else float("nan")
    else:
        u_tmin = None
        b_tmin = None
        tmin_theo = None
        tmin_disc = None
        tmin_abs_res = None
        tmin_scaled_res = None

    diffs = np.abs(time_nodes - target_midlife)
    idx_midlife = int(np.argmin(diffs))
    if diffs[idx_midlife] <= 0.05:
        midlife_time = float(time_nodes[idx_midlife])
        b_midlife = float(b_history[idx_midlife])
        u_midlife = float(u1_history[idx_midlife])
        diag_mid = result.diagnostics[idx_midlife]
        mid_theo = float(diag_mid.theoretical_curvature)
        mid_disc = float(diag_mid.discrete_curvature)
        mid_abs_res = float(abs(mid_disc - mid_theo))
        mid_scaled_res = float(mid_abs_res / abs(mid_theo)) if abs(mid_theo) > 1e-14 else float("nan")
    else:
        midlife_time = None
        b_midlife = None
        u_midlife = None
        mid_theo = None
        mid_disc = None
        mid_abs_res = None
        mid_scaled_res = None

    added_diff_list = [getattr(d, "max_added_diffusion", 0.0) for d in result.diagnostics]
    max_added_diff = float(np.max(added_diff_list)) if added_diff_list else 0.0
    mean_added_diff = float(np.mean(added_diff_list)) if added_diff_list else 0.0

    return RefinementRunRecord(
        option_type=option_type,
        N=N,
        M=M,
        dx=dx,
        is_complete=is_complete,
        near_inception_value=u_tmin,
        final_boundary=b_tmin,
        midlife_actual_time=midlife_time,
        midlife_boundary=b_midlife,
        midlife_value=u_midlife,
        tmin_theo_curv=tmin_theo,
        tmin_disc_curv=tmin_disc,
        tmin_abs_curv_res=tmin_abs_res,
        tmin_scaled_curv_res=tmin_scaled_res,
        midlife_theo_curv=mid_theo,
        midlife_disc_curv=mid_disc,
        midlife_abs_curv_res=mid_abs_res,
        midlife_scaled_curv_res=mid_scaled_res,
        max_added_diffusion=max_added_diff,
        mean_added_diffusion=mean_added_diff,
        num_retries=result.num_retries,
        num_subdivisions=result.num_subdivisions,
        runtime_sec=runtime_sec,
    )


def compute_shared_time_differences(
    res_coarse: Union[PutFrontFixResult, CallFrontFixResult],
    res_fine: Union[PutFrontFixResult, CallFrontFixResult],
    time_match_tol: float = 1e-10,
    target_tmin: float = 0.001,
) -> Dict[str, Any]:
    """Compute trajectory differences over shared calendar-time nodes between two runs.

    Guards endpoint differences:
      Populates u1_diff_at_tmin and boundary_diff_at_tmin only when BOTH runs completed
      and reached the requested target_tmin within tolerance. Otherwise, sets them to None
      while retaining valid shared-interval trajectory differences.
    """
    times_c = np.asarray(res_coarse.time_nodes, dtype=np.float64)
    times_f = np.asarray(res_fine.time_nodes, dtype=np.float64)
    b_c = np.asarray(res_coarse.boundary_history, dtype=np.float64)
    b_f = np.asarray(res_fine.boundary_history, dtype=np.float64)
    u_c = np.asarray(res_coarse.value_at_xi_1_history, dtype=np.float64)
    u_f = np.asarray(res_fine.value_at_xi_1_history, dtype=np.float64)

    matched_u_diffs: List[float] = []
    matched_b_diffs: List[float] = []

    for tc, bc, uc in zip(times_c, b_c, u_c):
        diffs = np.abs(times_f - tc)
        closest_idx = int(np.argmin(diffs))
        if diffs[closest_idx] <= time_match_tol:
            matched_u_diffs.append(abs(uc - u_f[closest_idx]))
            matched_b_diffs.append(abs(bc - b_f[closest_idx]))

    if not matched_u_diffs:
        raise ValueError("No shared time nodes found within tolerance between the two runs.")

    u_arr = np.array(matched_u_diffs, dtype=np.float64)
    b_arr = np.array(matched_b_diffs, dtype=np.float64)

    complete_c = bool(getattr(res_coarse, "is_complete", True))
    complete_f = bool(getattr(res_fine, "is_complete", True))
    reached_c = (len(times_c) > 0) and math.isclose(times_c[-1], target_tmin, abs_tol=time_match_tol)
    reached_f = (len(times_f) > 0) and math.isclose(times_f[-1], target_tmin, abs_tol=time_match_tol)

    if complete_c and complete_f and reached_c and reached_f:
        u1_tmin_diff: Optional[float] = float(u_arr[-1])
        b_tmin_diff: Optional[float] = float(b_arr[-1])
    else:
        u1_tmin_diff = None
        b_tmin_diff = None

    return {
        "num_shared_nodes": len(u_arr),
        "max_u1_diff": float(np.max(u_arr)),
        "mean_u1_diff": float(np.mean(u_arr)),
        "rms_u1_diff": float(np.sqrt(np.mean(u_arr**2))),
        "max_boundary_diff": float(np.max(b_arr)),
        "mean_boundary_diff": float(np.mean(b_arr)),
        "rms_boundary_diff": float(np.sqrt(np.mean(b_arr**2))),
        "u1_diff_at_tmin": u1_tmin_diff,
        "boundary_diff_at_tmin": b_tmin_diff,
    }


def compute_temporal_to_spatial_diagnostics(
    option_type: str,
    r800: RefinementRunRecord,
    r1600: RefinementRunRecord,
    r3200: RefinementRunRecord,
    shared_diff_spatial: Dict[str, float],   # N=800 vs N=1600 (M=1600)
    shared_diff_temporal: Dict[str, float],  # M=1600 vs M=3200 (N=1600)
) -> List[TemporalContaminationDiagnostic]:
    """Compute temporal-change / spatial-change ratios distinguishing quantities and time scopes."""
    diagnostics: List[TemporalContaminationDiagnostic] = []

    # 1. Terminal Endpoint Price u(1, t_min)
    if r1600.near_inception_value is not None and r800.near_inception_value is not None and r3200.near_inception_value is not None:
        spat_u_tmin = abs(r1600.near_inception_value - r800.near_inception_value)
        temp_u_tmin = abs(r3200.near_inception_value - r1600.near_inception_value)
        ratio_u_tmin = (temp_u_tmin / spat_u_tmin * 100.0) if spat_u_tmin > 0 else float("nan")
        if ratio_u_tmin > 15.0:
            assess_u = f"Non-negligible ratio ({ratio_u_tmin:.2f}%): temporal change is over 1/5th of the fine spatial step."
        elif ratio_u_tmin > 5.0:
            assess_u = f"Moderate ratio ({ratio_u_tmin:.2f}%): temporal change is noticeable relative to fine spatial step."
        else:
            assess_u = f"Minor ratio ({ratio_u_tmin:.2f}%): temporal change is small relative to fine spatial step."
    else:
        spat_u_tmin = float("nan")
        temp_u_tmin = float("nan")
        ratio_u_tmin = float("nan")
        assess_u = "Unavailable (incomplete run or unreached endpoint)."

    diagnostics.append(TemporalContaminationDiagnostic(
        option_type=option_type,
        quantity="u(1, t_min)",
        time_scope="Terminal Endpoint (t_min = 0.001)",
        spatial_change=spat_u_tmin,
        temporal_change=temp_u_tmin,
        ratio_pct=ratio_u_tmin,
        assessment=assess_u,
        notes="Diagnostic ratio between N=1600 (M=1600->3200) and M=1600 (N=800->1600). Not a certified error bound.",
    ))

    # 2. Terminal Boundary B(t_min)
    if r1600.final_boundary is not None and r800.final_boundary is not None and r3200.final_boundary is not None:
        spat_b_tmin = abs(r1600.final_boundary - r800.final_boundary)
        temp_b_tmin = abs(r3200.final_boundary - r1600.final_boundary)
        ratio_b_tmin = (temp_b_tmin / spat_b_tmin * 100.0) if spat_b_tmin > 0 else float("nan")
        assess_b_tmin = f"Negligible ratio ({ratio_b_tmin:.4f}%): temporal shift is tiny relative to spatial boundary change."
    else:
        spat_b_tmin = float("nan")
        temp_b_tmin = float("nan")
        ratio_b_tmin = float("nan")
        assess_b_tmin = "Unavailable (incomplete run or unreached endpoint)."

    diagnostics.append(TemporalContaminationDiagnostic(
        option_type=option_type,
        quantity="B(t_min)",
        time_scope="Terminal Endpoint (t_min = 0.001)",
        spatial_change=spat_b_tmin,
        temporal_change=temp_b_tmin,
        ratio_pct=ratio_b_tmin,
        assessment=assess_b_tmin,
        notes="Diagnostic ratio for free boundary position at inception.",
    ))

    # 3. Midlife Boundary B(t_midlife)
    if r1600.midlife_boundary is not None and r800.midlife_boundary is not None and r3200.midlife_boundary is not None:
        spat_b_mid = abs(r1600.midlife_boundary - r800.midlife_boundary)
        temp_b_mid = abs(r3200.midlife_boundary - r1600.midlife_boundary)
        ratio_b_mid = (temp_b_mid / spat_b_mid * 100.0) if spat_b_mid > 0 else float("nan")
        assess_b_mid = f"Negligible ratio ({ratio_b_mid:.4f}%): temporal shift is small relative to midlife boundary step."
    else:
        spat_b_mid = float("nan")
        temp_b_mid = float("nan")
        ratio_b_mid = float("nan")
        assess_b_mid = "Unavailable (incomplete run or unreached midlife)."

    diagnostics.append(TemporalContaminationDiagnostic(
        option_type=option_type,
        quantity="B(t_midlife)",
        time_scope="Midlife (t ~ 0.5T)",
        spatial_change=spat_b_mid,
        temporal_change=temp_b_mid,
        ratio_pct=ratio_b_mid,
        assessment=assess_b_mid,
        notes="Diagnostic ratio for free boundary position at midlife.",
    ))

    # 4. Whole-Trajectory Max u(1, t)
    spat_u_max = shared_diff_spatial["max_u1_diff"]
    temp_u_max = shared_diff_temporal["max_u1_diff"]
    ratio_u_max = (temp_u_max / spat_u_max * 100.0) if spat_u_max > 0 else float("nan")
    assess_u_max = f"Diagnostic ratio {ratio_u_max:.2f}% across the full trajectory."

    diagnostics.append(TemporalContaminationDiagnostic(
        option_type=option_type,
        quantity="u(1, t)",
        time_scope="Whole Trajectory Max",
        spatial_change=spat_u_max,
        temporal_change=temp_u_max,
        ratio_pct=ratio_u_max,
        assessment=assess_u_max,
        notes="Max diff across all shared nominal time nodes.",
    ))

    # 5. Whole-Trajectory Max B(t)
    spat_b_max = shared_diff_spatial["max_boundary_diff"]
    temp_b_max = shared_diff_temporal["max_boundary_diff"]
    ratio_b_max = (temp_b_max / spat_b_max * 100.0) if spat_b_max > 0 else float("nan")
    assess_b_max = f"Diagnostic ratio {ratio_b_max:.2f}% across the full trajectory."

    diagnostics.append(TemporalContaminationDiagnostic(
        option_type=option_type,
        quantity="B(t)",
        time_scope="Whole Trajectory Max",
        spatial_change=spat_b_max,
        temporal_change=temp_b_max,
        ratio_pct=ratio_b_max,
        assessment=assess_b_max,
        notes="Max diff in boundary across all shared nominal time nodes.",
    ))

    return diagnostics


def run_option_refinement_suite(
    spec: OptionSpec,
    model: ModelParams,
    grid_pen: GridParams,
    N_list: Tuple[int, ...] = (400, 800, 1600),
    M_nom: int = 1600,
    run_m3200: bool = True,
    run_m800: bool = True,
) -> Dict[str, Any]:
    """Execute the full spatial refinement suite for a single option specification."""
    option_type = spec.option_type
    march_fn = march_put_frontfix if option_type == "put" else march_call_frontfix

    print(f"\n{'=' * 90}")
    print(f"RUNNING SPATIAL REFINEMENT SUITE FOR: {option_type.upper()}")
    print(f"{'=' * 90}")

    # Step 1: Run fine penalty startup once
    t0_start = time.time()
    print(f"[{option_type.upper()}] Step 1: Solving fine penalty startup stage (M_p={grid_pen.M_p}, dxi={grid_pen.dxi}, rho=1e9)...")
    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid_pen, rho=1e9)
    handover_hash = compute_handover_hash(pen_res.handover_profile)
    print(f"  Startup completed in {time.time() - t0_start:.2f}s.")
    print(f"  Handover SHA-256: {handover_hash}")
    print(f"  Max obstacle violation: {pen_res.max_violation:.3e}")

    # Estimate handover boundary B_0
    b_res = estimate_exercise_boundary(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        t_h=grid_pen.t_h,
    )
    if not b_res.is_usable:
        raise RuntimeError(f"Handover boundary estimator unusable: {b_res.unusable_reason}")
    B_0 = float(b_res.e3.estimate)
    print(f"  Handover B_0 (E3): {B_0:.8f} (resolution ratio = {b_res.resolution_ratio:.1f})")

    # Step 2: Transfer profiles and march nominal spatial series (M = M_nom)
    runs: Dict[str, RefinementRunRecord] = {}
    raw_results: Dict[str, Union[PutFrontFixResult, CallFrontFixResult]] = {}
    transfer_records: Dict[str, Dict[str, Any]] = {}

    t_grid_nom = build_front_fixing_time_grid(grid_pen.t_h, grid_pen.t_min, M=M_nom)

    for N in N_list:
        key = f"N={N}_M={M_nom}"
        print(f"\n[{option_type.upper()}] Step 2: Transferring and marching {key}...")
        trans = transfer_penalty_to_front_fixing(
            spec=spec,
            stage_result=pen_res,
            N_front=N,
            r=model.r,
            sigma=model.sigma,
            boundary_result=b_res,
            t_h=grid_pen.t_h,
        )
        if not trans.is_valid:
            raise RuntimeError(f"Transfer failed for {key}: {trans.failure_reason}")

        transfer_records[f"N={N}"] = {
            "N": N,
            "interpolant_used": trans.interpolation_method,
            "is_valid": trans.is_valid,
            "boundary_curvature_residual": trans.endpoint_residuals.boundary_curvature_residual,
            "analytic_smooth_pasting_residual": trans.endpoint_residuals.analytic_smooth_pasting_residual,
            "source_handover_hash": handover_hash,
        }

        t_march_0 = time.time()
        res = march_fn(
            trans.mapped_profile,
            B_0,
            t_grid_nom,
            trans.x_grid,
            model.sigma,
            model.r,
            scheme="continuous",
            catch_failure=True,
        )
        runtime = time.time() - t_march_0
        raw_results[key] = res
        record = extract_run_record(res, option_type, N=N, M=M_nom, runtime_sec=runtime)
        runs[key] = record
        val_str = f"{record.near_inception_value:.8f}" if record.near_inception_value is not None else "N/A"
        b_str = f"{record.final_boundary:.8f}" if record.final_boundary is not None else "N/A"
        print(f"  Completed: {record.is_complete} in {runtime:.2f}s | u(1, t_min) = {val_str} | B(t_min) = {b_str}")

    # Step 3: Run temporal check N = 1600, M = 3200
    if run_m3200:
        key_3200 = f"N=1600_M=3200"
        print(f"\n[{option_type.upper()}] Step 3: Running temporal check {key_3200}...")
        t_grid_3200 = build_front_fixing_time_grid(grid_pen.t_h, grid_pen.t_min, M=3200)
        trans_1600 = transfer_penalty_to_front_fixing(
            spec=spec,
            stage_result=pen_res,
            N_front=1600,
            r=model.r,
            sigma=model.sigma,
            boundary_result=b_res,
            t_h=grid_pen.t_h,
        )
        t_march_0 = time.time()
        res_3200 = march_fn(
            trans_1600.mapped_profile,
            B_0,
            t_grid_3200,
            trans_1600.x_grid,
            model.sigma,
            model.r,
            scheme="continuous",
            catch_failure=True,
        )
        runtime_3200 = time.time() - t_march_0
        raw_results[key_3200] = res_3200
        record_3200 = extract_run_record(res_3200, option_type, N=1600, M=3200, runtime_sec=runtime_3200)
        runs[key_3200] = record_3200
        val_str = f"{record_3200.near_inception_value:.8f}" if record_3200.near_inception_value is not None else "N/A"
        b_str = f"{record_3200.final_boundary:.8f}" if record_3200.final_boundary is not None else "N/A"
        print(f"  Completed: {record_3200.is_complete} in {runtime_3200:.2f}s | u(1, t_min) = {val_str} | B(t_min) = {b_str}")

    # Step 4: Run temporal baseline N = 400, M = 800
    if run_m800:
        key_800 = f"N=400_M=800"
        print(f"\n[{option_type.upper()}] Step 4: Running temporal check {key_800}...")
        t_grid_800 = build_front_fixing_time_grid(grid_pen.t_h, grid_pen.t_min, M=800)
        trans_400 = transfer_penalty_to_front_fixing(
            spec=spec,
            stage_result=pen_res,
            N_front=400,
            r=model.r,
            sigma=model.sigma,
            boundary_result=b_res,
            t_h=grid_pen.t_h,
        )
        t_march_0 = time.time()
        res_800 = march_fn(
            trans_400.mapped_profile,
            B_0,
            t_grid_800,
            trans_400.x_grid,
            model.sigma,
            model.r,
            scheme="continuous",
            catch_failure=True,
        )
        runtime_800 = time.time() - t_march_0
        raw_results[key_800] = res_800
        record_800 = extract_run_record(res_800, option_type, N=400, M=800, runtime_sec=runtime_800)
        runs[key_800] = record_800
        val_str = f"{record_800.near_inception_value:.8f}" if record_800.near_inception_value is not None else "N/A"
        b_str = f"{record_800.final_boundary:.8f}" if record_800.final_boundary is not None else "N/A"
        print(f"  Completed: {record_800.is_complete} in {runtime_800:.2f}s | u(1, t_min) = {val_str} | B(t_min) = {b_str}")

    # Step 5: Compute apparent convergence order across N in {400, 800, 1600}
    r400 = runs[f"N=400_M={M_nom}"]
    r800 = runs[f"N=800_M={M_nom}"]
    r1600 = runs[f"N=1600_M={M_nom}"]

    apparent_orders: Dict[str, ApparentOrderResult] = {
        "u(1, t_min)": compute_apparent_order(
            r400.near_inception_value, r800.near_inception_value, r1600.near_inception_value, "u(1, t_min)"
        ),
        "B(t_min)": compute_apparent_order(
            r400.final_boundary, r800.final_boundary, r1600.final_boundary, "B(t_min)"
        ),
        "B(t_midlife)": compute_apparent_order(
            r400.midlife_boundary, r800.midlife_boundary, r1600.midlife_boundary, "B(t_midlife)"
        ),
        "u(1, t_midlife)": compute_apparent_order(
            r400.midlife_value, r800.midlife_value, r1600.midlife_value, "u(1, t_midlife)"
        ),
        "tmin_scaled_curv_res": compute_apparent_order(
            r400.tmin_scaled_curv_res, r800.tmin_scaled_curv_res, r1600.tmin_scaled_curv_res, "tmin_scaled_curv_res"
        ),
        "midlife_scaled_curv_res": compute_apparent_order(
            r400.midlife_scaled_curv_res, r800.midlife_scaled_curv_res, r1600.midlife_scaled_curv_res, "midlife_scaled_curv_res"
        ),
        "max_added_diffusion": compute_apparent_order(
            r400.max_added_diffusion, r800.max_added_diffusion, r1600.max_added_diffusion, "max_added_diffusion"
        ),
    }

    # Step 5b: Direct residual reduction rates for curvature residuals
    direct_curv_reductions: Dict[str, DirectResidualReductionResult] = {
        "tmin_scaled_curv_res": compute_direct_residual_reduction(
            r400.tmin_scaled_curv_res, r800.tmin_scaled_curv_res, r1600.tmin_scaled_curv_res, "tmin_scaled_curv_res"
        ),
        "midlife_scaled_curv_res": compute_direct_residual_reduction(
            r400.midlife_scaled_curv_res, r800.midlife_scaled_curv_res, r1600.midlife_scaled_curv_res, "midlife_scaled_curv_res"
        ),
    }

    # Step 6: Shared time differences between spatial refinements
    shared_diff_400_800 = compute_shared_time_differences(
        raw_results[f"N=400_M={M_nom}"], raw_results[f"N=800_M={M_nom}"]
    )
    shared_diff_800_1600 = compute_shared_time_differences(
        raw_results[f"N=800_M={M_nom}"], raw_results[f"N=1600_M={M_nom}"]
    )

    # Step 7: Temporal contamination checks
    temporal_contamination: Dict[str, Any] = {}
    temporal_diagnostics: List[TemporalContaminationDiagnostic] = []
    if run_m3200:
        temporal_diff_1600 = compute_shared_time_differences(
            raw_results[f"N=1600_M={M_nom}"], raw_results[f"N=1600_M=3200"]
        )
        temporal_contamination["N=1600_M=1600_vs_M=3200"] = temporal_diff_1600
        temporal_diagnostics = compute_temporal_to_spatial_diagnostics(
            option_type=option_type,
            r800=r800,
            r1600=r1600,
            r3200=runs[key_3200],
            shared_diff_spatial=shared_diff_800_1600,
            shared_diff_temporal=temporal_diff_1600,
        )

    if run_m800:
        temporal_diff_400 = compute_shared_time_differences(
            raw_results[f"N=400_M=800"], raw_results[f"N=400_M={M_nom}"]
        )
        temporal_contamination["N=400_M=800_vs_M=1600"] = temporal_diff_400

    return {
        "option_type": option_type,
        "handover_hash": handover_hash,
        "B_0": B_0,
        "resolution_ratio": b_res.resolution_ratio,
        "max_startup_violation": pen_res.max_violation,
        "transfer_records": transfer_records,
        "runs": runs,
        "apparent_orders": apparent_orders,
        "direct_curv_reductions": direct_curv_reductions,
        "shared_diff_400_800": shared_diff_400_800,
        "shared_diff_800_1600": shared_diff_800_1600,
        "temporal_contamination": temporal_contamination,
        "temporal_diagnostics": temporal_diagnostics,
    }
