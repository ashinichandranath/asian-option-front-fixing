"""
Penalty Startup and Handover Sensitivity Suite for Asian Options (Milestone 16).

Systematically evaluates sensitivity of Asian Put and Call front-fixing solutions
to the penalty parameter rho and startup stage discretization, holding the front-fixing
grid fixed at N = 1600, M = 3200.

Methodological Framework:
  Configurations Evaluated:
    - Case A: dxi = 0.0025,  M_p = 800,  rho = 1.0e+09 (Baseline from M15)
    - Case B: dxi = 0.0025,  M_p = 800,  rho = 4.0e+09 (Parameter sensitivity at fixed grid)
    - Case C: dxi = 0.00125, M_p = 1600, rho = 4.0e+09 (Grid refinement at elevated rho)

  Transitions:
    - A -> B: Isolates numerical sensitivity to rho under identical nominal startup discretization.
    - B -> C: Isolates startup space-time refinement at fixed rho = 4e9.
    - A -> C: Combined effect of penalty hardening and startup mesh refinement.

  Front-Fixing Setup:
    Held strictly fixed at N = 1600, M = 3200 (quadratic time grid) across all cases.
    Midpoint Crank-Nicolson (theta = 0.5), continuous spatial stencil, root tolerance |R| <= 1e-10,
    physical tolerances <= 1e-8, and estimator usability checks enforced throughout.
    Implicit Euler is used only for the first two full nominal startup intervals; no Euler restart at handover.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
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
from .spatial_refinement import (
    RefinementRunRecord,
    compute_handover_hash,
    compute_shared_time_differences,
    extract_run_record,
)
from .transfer import TransferResult, transfer_penalty_to_front_fixing


@dataclass(frozen=True)
class CaseConfig:
    """Specification of penalty startup configuration."""

    case_id: str
    dxi: float
    M_p: int
    rho: float
    description: str


CASE_A = CaseConfig(
    case_id="A",
    dxi=0.0025,
    M_p=800,
    rho=1.0e9,
    description="Baseline (dxi=0.0025, M_p=800, rho=1e9)",
)
CASE_B = CaseConfig(
    case_id="B",
    dxi=0.0025,
    M_p=800,
    rho=4.0e9,
    description="Elevated rho (dxi=0.0025, M_p=800, rho=4e9)",
)
CASE_C = CaseConfig(
    case_id="C",
    dxi=0.00125,
    M_p=1600,
    rho=4.0e9,
    description="Refined startup (dxi=0.00125, M_p=1600, rho=4e9)",
)


@dataclass(frozen=True)
class CaseStartupRecord:
    """Record of penalty startup and boundary estimation results for a case."""

    case_id: str
    option_type: str
    dxi: float
    M_p: int
    rho: float
    handover_hash: str
    max_obstacle_violation: float
    max_raw_nonlinear_residual: float = 0.0
    max_normalized_nonlinear_residual: float = 0.0
    num_accepted_intervals: int = 0
    num_stored_time_nodes: int = 0
    num_retries: int = 0
    num_subdivisions: int = 0
    e1_estimate: float = 0.0
    e2_estimate: float = 0.0
    e3_estimate: float = 0.0
    resolution_ratio: float = 0.0
    is_usable: bool = True
    unusable_reason: Optional[str] = None
    B_0: float = 0.0
    startup_u_at_xi_1_th: float = 0.0
    runtime_sec: float = 0.0
    # Backwards compatibility fields
    max_linear_residual: Optional[float] = None
    num_accepted_steps: Optional[int] = None

    def __post_init__(self):
        if self.max_linear_residual is not None and self.max_normalized_nonlinear_residual == 0.0:
            object.__setattr__(self, "max_normalized_nonlinear_residual", float(self.max_linear_residual))
        if self.max_linear_residual is None:
            object.__setattr__(self, "max_linear_residual", float(self.max_normalized_nonlinear_residual))
        if self.num_accepted_steps is not None and self.num_accepted_intervals == 0:
            object.__setattr__(self, "num_accepted_intervals", int(self.num_accepted_steps))
        if self.num_accepted_steps is None:
            object.__setattr__(self, "num_accepted_steps", int(self.num_accepted_intervals))


@dataclass(frozen=True)
class CasePairComparison:
    """Signed and absolute comparison between two sensitivity cases."""

    case_pair: str              # e.g. 'A_to_B', 'B_to_C', 'A_to_C'
    case_from: str
    case_to: str
    option_type: str
    delta_startup_u1_th: float  # u1(th, to) - u1(th, from)
    abs_delta_startup_u1_th: float
    delta_B0: float             # B0(to) - B0(from)
    abs_delta_B0: float
    delta_u1_tmin: Optional[float]
    abs_delta_u1_tmin: Optional[float]
    delta_B_tmin: Optional[float]
    abs_delta_B_tmin: Optional[float]
    delta_B_midlife: Optional[float]
    abs_delta_B_midlife: Optional[float]
    delta_scaled_curv_res_tmin: Optional[float]
    abs_delta_scaled_curv_res_tmin: Optional[float]
    ratio_to_m15_spatial_u1: Optional[float]
    ratio_to_m15_spatial_B: Optional[float]
    notes: str


def run_case_startup(
    case_cfg: CaseConfig,
    spec: OptionSpec,
    model: ModelParams,
    t_h: float = 0.9,
    t_min: float = 0.001,
    xi_max: float = 6.0,
) -> Tuple[CaseStartupRecord, PenaltyStageResult, Any]:
    """Execute penalty startup and boundary estimation for one case without running front-fixing."""
    option_type = spec.option_type
    grid_pen = GridParams(
        t_h=t_h,
        t_min=t_min,
        dxi=case_cfg.dxi,
        xi_max=xi_max,
        M_p=case_cfg.M_p,
    )

    t0 = time.time()
    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid_pen, rho=case_cfg.rho)
    t_startup = time.time() - t0
    handover_hash = compute_handover_hash(pen_res.handover_profile)

    b_res = estimate_exercise_boundary(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        t_h=t_h,
    )

    B_0 = float(b_res.e3.estimate)

    idx_xi_1 = int(round(1.0 / case_cfg.dxi))
    u1_th = float(pen_res.handover_profile[idx_xi_1])

    max_raw_res = (
        float(np.max(pen_res.raw_residuals_per_step))
        if len(pen_res.raw_residuals_per_step) > 0
        else 0.0
    )
    max_norm_res = (
        float(np.max(pen_res.normalized_residuals_per_step))
        if len(pen_res.normalized_residuals_per_step) > 0
        else 0.0
    )

    num_intervals = len(pen_res.iterations_per_step)
    num_nodes = len(pen_res.accepted_times)

    startup_record = CaseStartupRecord(
        case_id=case_cfg.case_id,
        option_type=option_type,
        dxi=case_cfg.dxi,
        M_p=case_cfg.M_p,
        rho=case_cfg.rho,
        handover_hash=handover_hash,
        max_obstacle_violation=float(pen_res.max_violation),
        max_raw_nonlinear_residual=max_raw_res,
        max_normalized_nonlinear_residual=max_norm_res,
        num_accepted_intervals=num_intervals,
        num_stored_time_nodes=num_nodes,
        num_retries=pen_res.num_retries,
        num_subdivisions=pen_res.num_subdivisions,
        e1_estimate=float(b_res.e1.estimate),
        e2_estimate=float(b_res.e2.estimate),
        e3_estimate=B_0,
        resolution_ratio=float(b_res.resolution_ratio),
        is_usable=b_res.is_usable,
        unusable_reason=b_res.unusable_reason,
        B_0=B_0,
        startup_u_at_xi_1_th=u1_th,
        runtime_sec=t_startup,
    )

    if not b_res.is_usable:
        print(f"  WARNING: Handover boundary estimator failed usability: {b_res.unusable_reason}")

    return startup_record, pen_res, b_res


def run_single_case(
    case_cfg: CaseConfig,
    spec: OptionSpec,
    model: ModelParams,
    t_h: float = 0.9,
    t_min: float = 0.001,
    xi_max: float = 6.0,
    N_ff: int = 1600,
    M_ff: int = 3200,
) -> Tuple[CaseStartupRecord, RefinementRunRecord, Union[PutFrontFixResult, CallFrontFixResult]]:
    """Execute penalty startup, boundary estimation, transfer, and front-fixing march for one case."""
    option_type = spec.option_type
    march_fn = march_put_frontfix if option_type == "put" else march_call_frontfix

    print(f"\n--- Running Case {case_cfg.case_id} for {option_type.upper()} ({case_cfg.description}) ---")
    startup_record, pen_res, b_res = run_case_startup(
        case_cfg=case_cfg,
        spec=spec,
        model=model,
        t_h=t_h,
        t_min=t_min,
        xi_max=xi_max,
    )
    B_0 = startup_record.B_0

    # Transfer onto front-fixing grid N_ff
    t_trans_0 = time.time()
    trans = transfer_penalty_to_front_fixing(
        spec=spec,
        stage_result=pen_res,
        N_front=N_ff,
        r=model.r,
        sigma=model.sigma,
        boundary_result=b_res,
        t_h=t_h,
    )
    if not trans.is_valid:
        raise RuntimeError(f"Profile transfer failed for Case {case_cfg.case_id}: {trans.failure_reason}")

    # March front-fixing backward using M_ff
    t_grid_ff = build_front_fixing_time_grid(t_h, t_min, M=M_ff)
    t_ff_0 = time.time()
    res_ff = march_fn(
        trans.mapped_profile,
        B_0,
        t_grid_ff,
        trans.x_grid,
        model.sigma,
        model.r,
        scheme="continuous",
        catch_failure=True,
    )
    t_ff_elapsed = time.time() - t_ff_0

    ff_record = extract_run_record(
        res_ff,
        option_type=option_type,
        N=N_ff,
        M=M_ff,
        runtime_sec=t_ff_elapsed,
        target_midlife=0.5,
        target_tmin=t_min,
    )

    val_str = f"{ff_record.near_inception_value:.8f}" if ff_record.near_inception_value is not None else "N/A"
    b_str = f"{ff_record.final_boundary:.8f}" if ff_record.final_boundary is not None else "N/A"
    print(f"  Case {case_cfg.case_id} complete: {ff_record.is_complete} | B_0={B_0:.8f} | u(1, t_min)={val_str} | B(t_min)={b_str}")

    return startup_record, ff_record, res_ff


def compare_case_pair(
    case_from_id: str,
    case_to_id: str,
    s_from: CaseStartupRecord,
    ff_from: RefinementRunRecord,
    s_to: CaseStartupRecord,
    ff_to: RefinementRunRecord,
    m15_spatial_u1_diff: Optional[float] = None,
    m15_spatial_b_diff: Optional[float] = None,
) -> CasePairComparison:
    """Compute signed and absolute differences between two cases, relating to M15 spatial step."""
    pair_name = f"{case_from_id}_to_{case_to_id}"
    option_type = s_from.option_type

    delta_u1_th = s_to.startup_u_at_xi_1_th - s_from.startup_u_at_xi_1_th
    abs_delta_u1_th = abs(delta_u1_th)

    delta_b0 = s_to.B_0 - s_from.B_0
    abs_delta_b0 = abs(delta_b0)

    # Near-inception values
    if ff_to.near_inception_value is not None and ff_from.near_inception_value is not None:
        delta_u1_tmin = ff_to.near_inception_value - ff_from.near_inception_value
        abs_delta_u1_tmin = abs(delta_u1_tmin)
    else:
        delta_u1_tmin = None
        abs_delta_u1_tmin = None

    if ff_to.final_boundary is not None and ff_from.final_boundary is not None:
        delta_b_tmin = ff_to.final_boundary - ff_from.final_boundary
        abs_delta_b_tmin = abs(delta_b_tmin)
    else:
        delta_b_tmin = None
        abs_delta_b_tmin = None

    if ff_to.midlife_boundary is not None and ff_from.midlife_boundary is not None:
        delta_b_mid = ff_to.midlife_boundary - ff_from.midlife_boundary
        abs_delta_b_mid = abs(delta_b_mid)
    else:
        delta_b_mid = None
        abs_delta_b_mid = None

    if ff_to.tmin_scaled_curv_res is not None and ff_from.tmin_scaled_curv_res is not None:
        delta_curv = ff_to.tmin_scaled_curv_res - ff_from.tmin_scaled_curv_res
        abs_delta_curv = abs(delta_curv)
    else:
        delta_curv = None
        abs_delta_curv = None

    # Ratios relative to M15 finest spatial differences
    ratio_u1 = (abs_delta_u1_tmin / m15_spatial_u1_diff * 100.0) if (abs_delta_u1_tmin is not None and m15_spatial_u1_diff and m15_spatial_u1_diff > 0) else None
    ratio_b = (abs_delta_b_tmin / m15_spatial_b_diff * 100.0) if (abs_delta_b_tmin is not None and m15_spatial_b_diff and m15_spatial_b_diff > 0) else None

    if pair_name == "A_to_B":
        notes = "Penalty parameter sensitivity: rho increased from 1e9 to 4e9 at fixed nominal startup grid."
    elif pair_name == "B_to_C":
        notes = "Startup discretization sensitivity: startup mesh halved (dxi=0.0025->0.00125, M_p=800->1600) at fixed rho=4e9."
    else:
        notes = "Combined sensitivity: baseline Case A to fully refined Case C."

    return CasePairComparison(
        case_pair=pair_name,
        case_from=case_from_id,
        case_to=case_to_id,
        option_type=option_type,
        delta_startup_u1_th=delta_u1_th,
        abs_delta_startup_u1_th=abs_delta_u1_th,
        delta_B0=delta_b0,
        abs_delta_B0=abs_delta_b0,
        delta_u1_tmin=delta_u1_tmin,
        abs_delta_u1_tmin=abs_delta_u1_tmin,
        delta_B_tmin=delta_b_tmin,
        abs_delta_B_tmin=abs_delta_b_tmin,
        delta_B_midlife=delta_b_mid,
        abs_delta_B_midlife=abs_delta_b_mid,
        delta_scaled_curv_res_tmin=delta_curv,
        abs_delta_scaled_curv_res_tmin=abs_delta_curv,
        ratio_to_m15_spatial_u1=ratio_u1,
        ratio_to_m15_spatial_B=ratio_b,
        notes=notes,
    )
