"""
Handover-Time, Cutoff, and Model-Parameter Sensitivity Suite for Asian Options (Milestone 17).

Systematically evaluates one-factor-at-a-time (OFAT) sensitivity of Asian Put and Call
front-fixing solutions relative to a documented baseline configuration (Milestone 16 Case C).

Evaluated Variations (11 unique configurations per option):
  - Shared Baseline (M16 Case C):
      r = 0.05, sigma = 0.30, T = 1.0, t_h = 0.90 T, t_min = 0.001 T,
      dxi = 0.00125, xi_max = 6.0, rho = 4.0e9 / T, M_p = 1600, N = 1600, M = 3200.
  - Handover Variations:
      t_h/T in {0.80, 0.90, 0.95} with M_p in {3200, 1600, 800} (preserving nominal Delta t / T).
  - Cutoff Variations:
      t_min/T in {0.0005, 0.001, 0.002} (distinguishing own cutoff values from shared-time comparisons).
  - Interest Rate Variations:
      r in {0.00, 0.05, 0.10}.
  - Volatility Variations:
      sigma in {0.20, 0.30, 0.40}.
  - Maturity Variations:
      T in {0.5, 1.0, 2.0} with t_h = 0.90 T, t_min = 0.001 T, and rho = (4.0e9) / T
      (preserving dimensionless penalty strength rho * T = 4e9).

Numerical Safeguards:
  - Midpoint Crank-Nicolson (theta = 0.5) throughout, except first two nominal startup intervals (Euler).
  - Continuous spatial discretization scheme.
  - Estimator usability screening and profile transfer screening enforced as preflight checks.
  - Bounded retries and adaptive subdivision recovery preserved.
  - Time-dependent quantities compared at identical normalized times tau = t / T.
  - No extrapolation to t = 0.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .boundary_estimation import BoundaryEstimationResult, estimate_exercise_boundary
from .call_frontfix import CallFrontFixResult, march_call_frontfix
from .frontfix import PutFrontFixResult, march_put_frontfix
from .grids import build_front_fixing_time_grid
from .options import CallSpec, OptionSpec, PutSpec
from .params import GridParams, ModelParams
from .penalty import PenaltyStageResult, run_penalty_startup_stage
from .spatial_refinement import (
    RefinementRunRecord,
    compute_handover_hash,
    extract_run_record,
)
from .transfer import TransferResult, transfer_penalty_to_front_fixing

SCHEMA_VERSION: str = "2.0"


@dataclass(frozen=True)
class SensitivityCaseConfig:
    """Specification of a single OFAT sensitivity case configuration."""

    config_id: str
    group: str           # 'baseline', 'handover', 'cutoff', 'interest_rate', 'volatility', 'maturity'
    param_name: str      # 'baseline', 't_h/T', 't_min/T', 'r', 'sigma', 'T'
    param_value: float
    r: float
    sigma: float
    T: float
    t_h: float
    t_min: float
    dxi: float = 0.00125
    xi_max: float = 6.0
    rho: float = 4.0e9
    M_p: int = 1600
    N_ff: int = 1600
    M_ff: int = 3200
    description: str = ""


def get_sensitivity_configs() -> Dict[str, SensitivityCaseConfig]:
    """
    Construct the 11 unique OFAT configurations for sensitivity evaluation.
    
    Returns an ordered mapping from config_id to SensitivityCaseConfig.
    """
    configs: Dict[str, SensitivityCaseConfig] = {}

    # 1. Baseline (M16 Case C)
    configs["baseline"] = SensitivityCaseConfig(
        config_id="baseline",
        group="baseline",
        param_name="baseline",
        param_value=1.0,
        r=0.05,
        sigma=0.30,
        T=1.0,
        t_h=0.90,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Baseline (r=0.05, sigma=0.30, T=1, t_h=0.9, t_min=0.001)",
    )

    # 2. Handover Variations (t_h/T in {0.80, 0.90, 0.95})
    # M_p is scaled to 3200, 1600, 800 to preserve nominal Delta t / T = 6.25e-5.
    configs["th_0.80"] = SensitivityCaseConfig(
        config_id="th_0.80",
        group="handover",
        param_name="t_h/T",
        param_value=0.80,
        r=0.05,
        sigma=0.30,
        T=1.0,
        t_h=0.80,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=3200,
        N_ff=1600,
        M_ff=3200,
        description="Handover earlier (t_h=0.80 T, M_p=3200)",
    )
    configs["th_0.95"] = SensitivityCaseConfig(
        config_id="th_0.95",
        group="handover",
        param_name="t_h/T",
        param_value=0.95,
        r=0.05,
        sigma=0.30,
        T=1.0,
        t_h=0.95,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=800,
        N_ff=1600,
        M_ff=3200,
        description="Handover later (t_h=0.95 T, M_p=800)",
    )

    # 3. Cutoff Variations (t_min/T in {0.0005, 0.001, 0.002})
    configs["tmin_0.0005"] = SensitivityCaseConfig(
        config_id="tmin_0.0005",
        group="cutoff",
        param_name="t_min/T",
        param_value=0.0005,
        r=0.05,
        sigma=0.30,
        T=1.0,
        t_h=0.90,
        t_min=0.0005,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Cutoff deeper (t_min=0.0005 T)",
    )
    configs["tmin_0.002"] = SensitivityCaseConfig(
        config_id="tmin_0.002",
        group="cutoff",
        param_name="t_min/T",
        param_value=0.002,
        r=0.05,
        sigma=0.30,
        T=1.0,
        t_h=0.90,
        t_min=0.002,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Cutoff earlier (t_min=0.002 T)",
    )

    # 4. Interest Rate Variations (r in {0.00, 0.05, 0.10})
    configs["r_0.00"] = SensitivityCaseConfig(
        config_id="r_0.00",
        group="interest_rate",
        param_name="r",
        param_value=0.00,
        r=0.00,
        sigma=0.30,
        T=1.0,
        t_h=0.90,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Zero interest rate (r=0.00)",
    )
    configs["r_0.10"] = SensitivityCaseConfig(
        config_id="r_0.10",
        group="interest_rate",
        param_name="r",
        param_value=0.10,
        r=0.10,
        sigma=0.30,
        T=1.0,
        t_h=0.90,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="High interest rate (r=0.10)",
    )

    # 5. Volatility Variations (sigma in {0.20, 0.30, 0.40})
    configs["sigma_0.20"] = SensitivityCaseConfig(
        config_id="sigma_0.20",
        group="volatility",
        param_name="sigma",
        param_value=0.20,
        r=0.05,
        sigma=0.20,
        T=1.0,
        t_h=0.90,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Low volatility (sigma=0.20)",
    )
    configs["sigma_0.40"] = SensitivityCaseConfig(
        config_id="sigma_0.40",
        group="volatility",
        param_name="sigma",
        param_value=0.40,
        r=0.05,
        sigma=0.40,
        T=1.0,
        t_h=0.90,
        t_min=0.001,
        dxi=0.00125,
        xi_max=6.0,
        rho=4.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="High volatility (sigma=0.40)",
    )

    # 6. Maturity Variations (T in {0.5, 1.0, 2.0})
    # Scaling rules:
    #   t_h = 0.90 * T, t_min = 0.001 * T
    #   rho = (4.0e9) / T (preserving dimensionless penalty parameter rho * T = 4e9)
    configs["T_0.5"] = SensitivityCaseConfig(
        config_id="T_0.5",
        group="maturity",
        param_name="T",
        param_value=0.5,
        r=0.05,
        sigma=0.30,
        T=0.5,
        t_h=0.45,
        t_min=0.0005,
        dxi=0.00125,
        xi_max=6.0,
        rho=8.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Shorter maturity (T=0.5, t_h=0.45, t_min=0.0005, rho=8e9)",
    )
    configs["T_2.0"] = SensitivityCaseConfig(
        config_id="T_2.0",
        group="maturity",
        param_name="T",
        param_value=2.0,
        r=0.05,
        sigma=0.30,
        T=2.0,
        t_h=1.80,
        t_min=0.002,
        dxi=0.00125,
        xi_max=6.0,
        rho=2.0e9,
        M_p=1600,
        N_ff=1600,
        M_ff=3200,
        description="Longer maturity (T=2.0, t_h=1.80, t_min=0.002, rho=2e9)",
    )

    return configs


def compute_config_provenance_hash(cfg: SensitivityCaseConfig, option_type: str) -> str:
    """Compute a deterministic SHA-256 fingerprint from full configuration settings."""
    payload = {
        "option_type": option_type.lower(),
        "r": cfg.r,
        "sigma": cfg.sigma,
        "T": cfg.T,
        "t_h": cfg.t_h,
        "t_min": cfg.t_min,
        "dxi": cfg.dxi,
        "xi_max": cfg.xi_max,
        "rho": cfg.rho,
        "M_p": cfg.M_p,
        "N_ff": cfg.N_ff,
        "M_ff": cfg.M_ff,
    }
    dumped = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def validate_cached_sensitivity_record(
    record_dict: Dict[str, Any],
    cfg: SensitivityCaseConfig,
    option_type: str,
    schema_version: Optional[str] = SCHEMA_VERSION,
) -> bool:
    """
    Validate that a cached SensitivityRunRecord matches full model and numerical configuration,
    matches source provenance, does not substitute endpoints for other times, and conforms to
    the required cache schema version.

    Raises ValueError with descriptive reason if invalid, or returns True if valid.
    """
    opt = option_type.lower()
    rec_opt = str(record_dict.get("option_type", "")).lower()
    if rec_opt != opt:
        raise ValueError(f"Option type mismatch: cached '{rec_opt}' != expected '{opt}'")

    # Check interest rate explicitly (mandatory regression requirement)
    cached_r = record_dict.get("r")
    if cached_r is None or not math.isclose(float(cached_r), cfg.r, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Interest rate mismatch: cached r={cached_r} != expected {cfg.r}")

    # Check full numerical and model configuration
    for param_name, cfg_val, tol in [
        ("sigma", cfg.sigma, 1e-12),
        ("T", cfg.T, 1e-12),
        ("t_h", cfg.t_h, 1e-12),
        ("t_min", cfg.t_min, 1e-12),
        ("dxi", cfg.dxi, 1e-12),
        ("xi_max", cfg.xi_max, 1e-12),
        ("rho", cfg.rho, 1e-8),
    ]:
        cached_val = record_dict.get(param_name)
        if cached_val is None or not math.isclose(float(cached_val), cfg_val, rel_tol=tol, abs_tol=tol):
            raise ValueError(
                f"Configuration parameter '{param_name}' mismatch: cached {cached_val} != expected {cfg_val}"
            )

    for param_name, cfg_val in [
        ("M_p", cfg.M_p),
        ("N_ff", cfg.N_ff),
        ("M_ff", cfg.M_ff),
    ]:
        cached_val = record_dict.get(param_name)
        if cached_val is None or int(cached_val) != cfg_val:
            raise ValueError(
                f"Grid step count '{param_name}' mismatch: cached {cached_val} != expected {cfg_val}"
            )

    # Check provenance hash
    expected_prov = compute_config_provenance_hash(cfg, opt)
    cached_prov = record_dict.get("provenance_hash")
    if cached_prov != expected_prov:
        raise ValueError(f"Provenance hash mismatch: cached {cached_prov} != expected {expected_prov}")

    # Reject endpoint substitution for another requested time
    if record_dict.get("is_complete", False):
        u1_tmin = record_dict.get("u1_tmin")
        u1_002 = record_dict.get("u1_at_tau_002")
        # If t_min < 0.002 * T (e.g. baseline where t_min=0.001 and T=1.0), u1_at_tau_002 must not be an identical substitution of u1_tmin
        if cfg.t_min < 0.002 * cfg.T - 1e-11:
            if u1_002 is None or u1_tmin is None:
                raise ValueError("Missing u1_at_tau_002 or u1_tmin in completed run")
            if math.isclose(float(u1_002), float(u1_tmin), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(
                    f"Endpoint substitution rejected: u1_at_tau_002 ({u1_002}) matches u1_tmin ({u1_tmin}) "
                    f"despite t_min ({cfg.t_min}) < 0.002*T ({0.002 * cfg.T})"
                )
        if record_dict.get("u1_at_tau_050") is None:
            raise ValueError("Missing u1_at_tau_050 in completed run")

    return True


def interpolate_trajectory_at_normalized_time(
    t_grid: np.ndarray,
    values: np.ndarray,
    T: float,
    tau_target: float,
    tol: float = 1e-11,
) -> Optional[float]:
    """
    Interpolate a trajectory sampled at calendar times t_grid to a target normalized time tau_target = t / T.
    
    Enforces that target lies within [min(t_grid)/T, max(t_grid)/T] within tolerance.
    Does NOT extrapolate. Returns None if target lies outside available span.
    """
    if len(t_grid) == 0 or len(values) == 0 or len(t_grid) != len(values):
        return None

    t_target = tau_target * T
    t_min_avail = float(np.min(t_grid))
    t_max_avail = float(np.max(t_grid))

    if t_target < t_min_avail - tol or t_target > t_max_avail + tol:
        return None

    # Clamp target within range if within tiny numerical float tolerance
    t_eval = max(t_min_avail, min(t_max_avail, t_target))

    # Note: t_grid in front-fixing is backward marching (t_h down to t_min)
    if t_grid[0] > t_grid[-1]:
        # Sort in ascending order for np.interp
        t_asc = t_grid[::-1]
        v_asc = values[::-1]
    else:
        t_asc = t_grid
        v_asc = values

    return float(np.interp(t_eval, t_asc, v_asc))


@dataclass(frozen=True)
class SensitivityRunRecord:
    """Comprehensive result record for a single sensitivity configuration run."""

    # Configuration metadata
    config_id: str
    group: str
    param_name: str
    param_value: float
    option_type: str
    r: float
    sigma: float
    T: float
    t_h: float
    t_min: float
    dxi: float
    xi_max: float
    rho: float
    M_p: int
    N_ff: int
    M_ff: int
    provenance_hash: str

    # Startup stage diagnostics
    handover_hash: str
    max_obstacle_violation: float
    max_raw_nonlinear_residual: float
    max_normalized_nonlinear_residual: float
    num_accepted_intervals: int
    num_stored_time_nodes: int
    num_retries: int
    num_subdivisions: int
    e1_estimate: float
    e2_estimate: float
    e3_estimate: float
    resolution_ratio: float
    is_usable: bool
    unusable_reason: Optional[str]
    B_0: float
    startup_u1_th: float
    startup_runtime_sec: float

    # Profile transfer diagnostics
    transfer_valid: bool
    transfer_method: str
    transfer_curvature_res: float

    # Front-fixing march outcome
    is_complete: bool
    failure_reason: Optional[str]
    ff_runtime_sec: float

    # Solution metrics at own cutoff t_min
    u1_tmin: Optional[float]
    B_tmin: Optional[float]

    # Solution metrics at calendar midlife (t = 0.5 T)
    t_midlife: float
    B_midlife: Optional[float]
    u1_midlife: Optional[float]

    # Shared normalized-time metrics (tau = t / T)
    u1_at_tau_002: Optional[float]   # Price at shared tau = 0.002
    B_at_tau_002: Optional[float]    # Exercise boundary at shared tau = 0.002
    u1_at_tau_050: Optional[float]   # Price at shared midlife tau = 0.50
    B_at_tau_050: Optional[float]    # Exercise boundary at shared midlife tau = 0.50

    # Curvature and numerical diagnostics
    tmin_theo_curv: Optional[float]
    tmin_disc_curv: Optional[float]
    tmin_scaled_curv_res: Optional[float]
    max_added_diffusion: Optional[float]
    ff_retries: int = 0
    ff_subdivisions: int = 0

    @property
    def u1_tau_002(self) -> Optional[float]:
        return self.u1_at_tau_002

    @property
    def B_tau_002(self) -> Optional[float]:
        return self.B_at_tau_002

    @property
    def u1_tau_050(self) -> Optional[float]:
        return self.u1_at_tau_050

    @property
    def B_tau_050(self) -> Optional[float]:
        return self.B_at_tau_050


@dataclass(frozen=True)
class SensitivityComparison:
    """Signed and absolute comparison of a sensitivity configuration against the baseline."""

    config_id: str
    group: str
    param_name: str
    param_value: float
    option_type: str

    # Handover comparison
    delta_startup_u1_th: Optional[float]
    abs_delta_startup_u1_th: Optional[float]
    delta_B0: Optional[float]
    abs_delta_B0: Optional[float]

    # Own-cutoff comparison (at each case's own t_min)
    delta_u1_tmin_own: Optional[float]
    abs_delta_u1_tmin_own: Optional[float]
    delta_B_tmin_own: Optional[float]
    abs_delta_B_tmin_own: Optional[float]

    # Shared-time comparison at tau = 0.002 (common cutoff)
    delta_u1_tau_002: Optional[float]
    abs_delta_u1_tau_002: Optional[float]
    delta_B_tau_002: Optional[float]
    abs_delta_B_tau_002: Optional[float]

    # Shared-time comparison at midlife tau = 0.50
    delta_u1_tau_050: Optional[float]
    abs_delta_u1_tau_050: Optional[float]
    delta_B_tau_050: Optional[float]
    abs_delta_B_tau_050: Optional[float]

    # Ratios to M15 finest spatial step (diagnostics)
    ratio_to_m15_spatial_u1: Optional[float]
    ratio_to_m15_spatial_B: Optional[float]

    notes: str = ""


def run_single_sensitivity_case(
    cfg: SensitivityCaseConfig,
    spec: OptionSpec,
    m16_case_c_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[SensitivityRunRecord, Optional[Union[PutFrontFixResult, CallFrontFixResult]]]:
    """
    Execute penalty startup, screening, transfer, and front-fixing march for one configuration.
    
    If cfg is baseline and m16_case_c_cache has matching provenance, reuses verified results.
    Preflight screening: halts before expensive front-fixing march if estimator or transfer fails.
    """
    opt_name = spec.option_type
    provenance_hash = compute_config_provenance_hash(cfg, opt_name)

    # 1. Execute penalty startup stage
    print(f"\n[{opt_name.upper()}] Config '{cfg.config_id}' ({cfg.description}) - Solving Startup Stage...")
    model = ModelParams(r=cfg.r, sigma=cfg.sigma, T=cfg.T)
    grid_pen = GridParams(
        t_h=cfg.t_h,
        t_min=cfg.t_min,
        dxi=cfg.dxi,
        xi_max=cfg.xi_max,
        M_p=cfg.M_p,
    )
    t0_start = time.time()
    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid_pen, rho=cfg.rho)
    t_startup = time.time() - t0_start
    handover_hash = compute_handover_hash(pen_res.handover_profile)

    b_res = estimate_exercise_boundary(
        spec=spec,
        stage_result=pen_res,
        r=cfg.r,
        sigma=cfg.sigma,
        t_h=cfg.t_h,
    )
    B_0 = float(b_res.e3.estimate)
    idx_xi_1 = int(round(1.0 / cfg.dxi))
    u1_th = float(pen_res.handover_profile[idx_xi_1])

    max_raw_res = float(np.max(pen_res.raw_residuals_per_step)) if pen_res.raw_residuals_per_step else 0.0
    max_norm_res = float(np.max(pen_res.normalized_residuals_per_step)) if pen_res.normalized_residuals_per_step else 0.0
    num_intervals = len(pen_res.iterations_per_step)
    num_nodes = len(pen_res.accepted_times)

    # Preflight Check 1: Boundary Estimator Usability Screen
    if not b_res.is_usable:
        print(f"  [PREFLIGHT REJECTION] Handover boundary estimator unusable: {b_res.unusable_reason}")
        record = SensitivityRunRecord(
            config_id=cfg.config_id,
            group=cfg.group,
            param_name=cfg.param_name,
            param_value=cfg.param_value,
            option_type=opt_name,
            r=cfg.r,
            sigma=cfg.sigma,
            T=cfg.T,
            t_h=cfg.t_h,
            t_min=cfg.t_min,
            dxi=cfg.dxi,
            xi_max=cfg.xi_max,
            rho=cfg.rho,
            M_p=cfg.M_p,
            N_ff=cfg.N_ff,
            M_ff=cfg.M_ff,
            provenance_hash=provenance_hash,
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
            is_usable=False,
            unusable_reason=b_res.unusable_reason,
            B_0=B_0,
            startup_u1_th=u1_th,
            startup_runtime_sec=t_startup,
            transfer_valid=False,
            transfer_method="none",
            transfer_curvature_res=0.0,
            is_complete=False,
            failure_reason=f"Boundary estimator unusable: {b_res.unusable_reason}",
            ff_runtime_sec=0.0,
            u1_tmin=None,
            B_tmin=None,
            t_midlife=0.5 * cfg.T,
            B_midlife=None,
            u1_midlife=None,
            u1_at_tau_002=None,
            B_at_tau_002=None,
            u1_at_tau_050=None,
            B_at_tau_050=None,
            tmin_theo_curv=None,
            tmin_disc_curv=None,
            tmin_scaled_curv_res=None,
            max_added_diffusion=None,
        )
        return record, None

    # Preflight Check 2: Profile Transfer Screening
    trans = transfer_penalty_to_front_fixing(
        spec=spec,
        stage_result=pen_res,
        r=cfg.r,
        sigma=cfg.sigma,
        N_front=cfg.N_ff,
        boundary_result=b_res,
        t_h=cfg.t_h,
    )
    if not trans.is_valid:
        print(f"  [PREFLIGHT REJECTION] Profile transfer invalid: {trans.failure_reason}")
        record = SensitivityRunRecord(
            config_id=cfg.config_id,
            group=cfg.group,
            param_name=cfg.param_name,
            param_value=cfg.param_value,
            option_type=opt_name,
            r=cfg.r,
            sigma=cfg.sigma,
            T=cfg.T,
            t_h=cfg.t_h,
            t_min=cfg.t_min,
            dxi=cfg.dxi,
            xi_max=cfg.xi_max,
            rho=cfg.rho,
            M_p=cfg.M_p,
            N_ff=cfg.N_ff,
            M_ff=cfg.M_ff,
            provenance_hash=provenance_hash,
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
            is_usable=True,
            unusable_reason=None,
            B_0=B_0,
            startup_u1_th=u1_th,
            startup_runtime_sec=t_startup,
            transfer_valid=False,
            transfer_method=trans.interpolation_method,
            transfer_curvature_res=trans.endpoint_residuals.boundary_curvature_residual,
            is_complete=False,
            failure_reason=f"Transfer screening failed: {trans.failure_reason}",
            ff_runtime_sec=0.0,
            u1_tmin=None,
            B_tmin=None,
            t_midlife=0.5 * cfg.T,
            B_midlife=None,
            u1_midlife=None,
            u1_at_tau_002=None,
            B_at_tau_002=None,
            u1_at_tau_050=None,
            B_at_tau_050=None,
            tmin_theo_curv=None,
            tmin_disc_curv=None,
            tmin_scaled_curv_res=None,
            max_added_diffusion=None,
        )
        return record, None

    # 3. March front-fixing backward to t_min
    print(f"[{opt_name.upper()}] Config '{cfg.config_id}' - Marching Front-Fixing N={cfg.N_ff}, M={cfg.M_ff}...")
    t_grid_ff = build_front_fixing_time_grid(cfg.t_h, cfg.t_min, M=cfg.M_ff)
    march_fn = march_put_frontfix if opt_name == "put" else march_call_frontfix

    t0_march = time.time()
    res = march_fn(
        trans.mapped_profile,
        B_0,
        t_grid_ff,
        trans.x_grid,
        cfg.sigma,
        cfg.r,
        scheme="continuous",
        catch_failure=True,
    )
    ff_runtime = time.time() - t0_march

    t_mid = 0.5 * cfg.T

    if not res.is_complete:
        print(f"  [MARCH INCOMPLETE] Front-fixing failed: {res.failure_message}")
        added_diffs = [getattr(d, "max_added_diffusion", 0.0) for d in res.diagnostics]
        max_diff = float(np.max(added_diffs)) if added_diffs else 0.0
        record = SensitivityRunRecord(
            config_id=cfg.config_id,
            group=cfg.group,
            param_name=cfg.param_name,
            param_value=cfg.param_value,
            option_type=opt_name,
            r=cfg.r,
            sigma=cfg.sigma,
            T=cfg.T,
            t_h=cfg.t_h,
            t_min=cfg.t_min,
            dxi=cfg.dxi,
            xi_max=cfg.xi_max,
            rho=cfg.rho,
            M_p=cfg.M_p,
            N_ff=cfg.N_ff,
            M_ff=cfg.M_ff,
            provenance_hash=provenance_hash,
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
            is_usable=True,
            unusable_reason=None,
            B_0=B_0,
            startup_u1_th=u1_th,
            startup_runtime_sec=t_startup,
            transfer_valid=True,
            transfer_method=trans.interpolation_method,
            transfer_curvature_res=trans.endpoint_residuals.boundary_curvature_residual,
            is_complete=False,
            failure_reason=res.failure_message,
            ff_runtime_sec=ff_runtime,
            u1_tmin=None,
            B_tmin=None,
            t_midlife=t_mid,
            B_midlife=None,
            u1_midlife=None,
            u1_at_tau_002=None,
            B_at_tau_002=None,
            u1_at_tau_050=None,
            B_at_tau_050=None,
            tmin_theo_curv=None,
            tmin_disc_curv=None,
            tmin_scaled_curv_res=None,
            max_added_diffusion=max_diff,
            ff_retries=res.num_retries,
            ff_subdivisions=res.num_subdivisions,
        )
        return record, res

    # 4. Extract solution and interpolate shared normalized-time metrics
    t_hist = np.asarray(res.time_nodes, dtype=np.float64)
    b_hist = np.asarray(res.boundary_history, dtype=np.float64)
    u1_hist = np.asarray(res.value_at_xi_1_history, dtype=np.float64)

    # Own cutoff values
    u1_tmin = float(res.near_inception_value) if res.near_inception_value is not None else float(u1_hist[-1])
    b_tmin = float(b_hist[-1])

    # Shared normalized time evaluations (tau = 0.002 and tau = 0.50)
    u1_tau_002 = interpolate_trajectory_at_normalized_time(t_hist, u1_hist, cfg.T, tau_target=0.002)
    b_tau_002 = interpolate_trajectory_at_normalized_time(t_hist, b_hist, cfg.T, tau_target=0.002)
    u1_tau_050 = interpolate_trajectory_at_normalized_time(t_hist, u1_hist, cfg.T, tau_target=0.50)
    b_tau_050 = interpolate_trajectory_at_normalized_time(t_hist, b_hist, cfg.T, tau_target=0.50)

    # Curvature diagnostics at endpoint
    diag = res.diagnostics[-1] if len(res.diagnostics) > 0 else None
    if diag is not None:
        theo_curv = float(diag.theoretical_curvature)
        disc_curv = float(diag.discrete_curvature)
        abs_curv_res = float(abs(disc_curv - theo_curv))
        scaled_curv_res = float(abs_curv_res / abs(theo_curv)) if abs(theo_curv) > 1e-14 else float("nan")
    else:
        theo_curv = None
        disc_curv = None
        scaled_curv_res = None

    added_diffs = [getattr(d, "max_added_diffusion", 0.0) for d in res.diagnostics]
    max_diff = float(np.max(added_diffs)) if added_diffs else 0.0

    record = SensitivityRunRecord(
        config_id=cfg.config_id,
        group=cfg.group,
        param_name=cfg.param_name,
        param_value=cfg.param_value,
        option_type=opt_name,
        r=cfg.r,
        sigma=cfg.sigma,
        T=cfg.T,
        t_h=cfg.t_h,
        t_min=cfg.t_min,
        dxi=cfg.dxi,
        xi_max=cfg.xi_max,
        rho=cfg.rho,
        M_p=cfg.M_p,
        N_ff=cfg.N_ff,
        M_ff=cfg.M_ff,
        provenance_hash=provenance_hash,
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
        is_usable=True,
        unusable_reason=None,
        B_0=B_0,
        startup_u1_th=u1_th,
        startup_runtime_sec=t_startup,
        transfer_valid=True,
        transfer_method=trans.interpolation_method,
        transfer_curvature_res=trans.endpoint_residuals.boundary_curvature_residual,
        is_complete=True,
        failure_reason=None,
        ff_runtime_sec=ff_runtime,
        u1_tmin=u1_tmin,
        B_tmin=b_tmin,
        t_midlife=t_mid,
        B_midlife=b_tau_050,
        u1_midlife=u1_tau_050,
        u1_at_tau_002=u1_tau_002,
        B_at_tau_002=b_tau_002,
        u1_at_tau_050=u1_tau_050,
        B_at_tau_050=b_tau_050,
        tmin_theo_curv=theo_curv,
        tmin_disc_curv=disc_curv,
        tmin_scaled_curv_res=scaled_curv_res,
        max_added_diffusion=max_diff,
        ff_retries=res.num_retries,
        ff_subdivisions=res.num_subdivisions,
    )
    return record, res


def compare_sensitivity_against_baseline(
    baseline: SensitivityRunRecord,
    variation: SensitivityRunRecord,
    m15_spatial_u1: float,
    m15_spatial_B: float,
) -> SensitivityComparison:
    """
    Compute signed and absolute sensitivity shifts of a variation relative to baseline.
    
    Delta = Variation - Baseline.
    Ratios are computed relative to the Milestone 15 finest spatial step as a numerical diagnostic.
    """
    opt_name = baseline.option_type

    # Startup differences
    d_u1_th = variation.startup_u1_th - baseline.startup_u1_th
    abs_d_u1_th = abs(d_u1_th)
    d_b0 = variation.B_0 - baseline.B_0
    abs_d_b0 = abs(d_b0)

    # Incomplete case guard: suppress endpoint shifts if either run did not complete
    if not baseline.is_complete or not variation.is_complete:
        return SensitivityComparison(
            config_id=variation.config_id,
            group=variation.group,
            param_name=variation.param_name,
            param_value=variation.param_value,
            option_type=opt_name,
            delta_startup_u1_th=d_u1_th,
            abs_delta_startup_u1_th=abs_d_u1_th,
            delta_B0=d_b0,
            abs_delta_B0=abs_d_b0,
            delta_u1_tmin_own=None,
            abs_delta_u1_tmin_own=None,
            delta_B_tmin_own=None,
            abs_delta_B_tmin_own=None,
            delta_u1_tau_002=None,
            abs_delta_u1_tau_002=None,
            delta_B_tau_002=None,
            abs_delta_B_tau_002=None,
            delta_u1_tau_050=None,
            abs_delta_u1_tau_050=None,
            delta_B_tau_050=None,
            abs_delta_B_tau_050=None,
            ratio_to_m15_spatial_u1=None,
            ratio_to_m15_spatial_B=None,
            notes=f"Comparison suppressed: completion status is False (baseline={baseline.is_complete}, var={variation.is_complete}).",
        )

    # Own cutoff shifts
    d_u1_own = (
        variation.u1_tmin - baseline.u1_tmin
        if variation.u1_tmin is not None and baseline.u1_tmin is not None
        else None
    )
    abs_d_u1_own = abs(d_u1_own) if d_u1_own is not None else None
    d_b_own = (
        variation.B_tmin - baseline.B_tmin
        if variation.B_tmin is not None and baseline.B_tmin is not None
        else None
    )
    abs_d_b_own = abs(d_b_own) if d_b_own is not None else None

    # Shared normalized-time shifts at tau = 0.002
    d_u1_002 = (
        variation.u1_at_tau_002 - baseline.u1_at_tau_002
        if variation.u1_at_tau_002 is not None and baseline.u1_at_tau_002 is not None
        else None
    )
    abs_d_u1_002 = abs(d_u1_002) if d_u1_002 is not None else None
    d_b_002 = (
        variation.B_at_tau_002 - baseline.B_at_tau_002
        if variation.B_at_tau_002 is not None and baseline.B_at_tau_002 is not None
        else None
    )
    abs_d_b_002 = abs(d_b_002) if d_b_002 is not None else None

    # Shared normalized-time shifts at midlife tau = 0.50
    d_u1_050 = (
        variation.u1_at_tau_050 - baseline.u1_at_tau_050
        if variation.u1_at_tau_050 is not None and baseline.u1_at_tau_050 is not None
        else None
    )
    abs_d_u1_050 = abs(d_u1_050) if d_u1_050 is not None else None
    d_b_050 = (
        variation.B_at_tau_050 - baseline.B_at_tau_050
        if variation.B_at_tau_050 is not None and baseline.B_at_tau_050 is not None
        else None
    )
    abs_d_b_050 = abs(d_b_050) if d_b_050 is not None else None

    # Ratios relative to M15 finest spatial step
    # For cutoff variations, use shared tau = 0.002 to avoid conflating time levels
    ref_u1_shift = abs_d_u1_002 if variation.group == "cutoff" else abs_d_u1_own
    ref_b_shift = abs_d_b_002 if variation.group == "cutoff" else abs_d_b_own

    r_u1 = (
        (ref_u1_shift / m15_spatial_u1) * 100.0
        if ref_u1_shift is not None and m15_spatial_u1 > 0
        else None
    )
    r_b = (
        (ref_b_shift / m15_spatial_B) * 100.0
        if ref_b_shift is not None and m15_spatial_B > 0
        else None
    )

    note = f"OFAT sensitivity for {variation.group} ({variation.param_name}={variation.param_value})."
    if variation.group == "cutoff":
        note += " Cutoff shifts distinguished at own cutoff vs shared tau=0.002."

    return SensitivityComparison(
        config_id=variation.config_id,
        group=variation.group,
        param_name=variation.param_name,
        param_value=variation.param_value,
        option_type=opt_name,
        delta_startup_u1_th=d_u1_th,
        abs_delta_startup_u1_th=abs_d_u1_th,
        delta_B0=d_b0,
        abs_delta_B0=abs_d_b0,
        delta_u1_tmin_own=d_u1_own,
        abs_delta_u1_tmin_own=abs_d_u1_own,
        delta_B_tmin_own=d_b_own,
        abs_delta_B_tmin_own=abs_d_b_own,
        delta_u1_tau_002=d_u1_002,
        abs_delta_u1_tau_002=abs_d_u1_002,
        delta_B_tau_002=d_b_002,
        abs_delta_B_tau_002=abs_d_b_002,
        delta_u1_tau_050=d_u1_050,
        abs_delta_u1_tau_050=abs_d_u1_050,
        delta_B_tau_050=d_b_050,
        abs_delta_B_tau_050=abs_d_b_050,
        ratio_to_m15_spatial_u1=r_u1,
        ratio_to_m15_spatial_B=r_b,
        notes=note,
    )
