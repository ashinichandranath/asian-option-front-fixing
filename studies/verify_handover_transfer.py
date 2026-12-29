"""
Reproducible verification runner for penalty-to-front-fixing profile transfer (Milestone 11).

Reproduces:
  1. Put and Call profile transfers with candidate fine settings:
     dxi = 0.0025, rho = 1e9, M_p = 800, T = 1.0, t_h = 0.9, r = 0.05, sigma = 0.30, L = 6.0.
  2. Front-fixing grid resolutions: N_front = 200 and N_front = 400.
  3. Call domain truncation study: L in {6.0, 9.0, 12.0} at fixed candidate settings.

Saves machine-readable JSON records and CSV profile files to:
  results/handover_transfer/

All boundary estimates are computed dynamically using the verified Milestone 10 estimator.
Numbers are reported in scientific notation where appropriate to avoid false zero assumptions.
"""

import json
import math
import os
import sys
from typing import Any, Dict, List

# Ensure src is on python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np

from asian_ff.boundary_estimation import (
    BoundaryEstimationResult,
    compute_theoretical_curvature,
    estimate_exercise_boundary,
)
from asian_ff.options import CallSpec, OptionSpec, PutSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import PenaltyStageResult, run_penalty_startup_stage
from asian_ff.transfer import (
    ProfileDiagnostics,
    TransferResult,
    transfer_penalty_to_front_fixing,
)


def format_val(val: float, precision: int = 8) -> str:
    """Format float for display, using scientific notation for small non-zero values."""
    if not math.isfinite(val):
        return str(val)
    if val == 0.0:
        return "0.0"
    if abs(val) < 1e-4 or abs(val) >= 1e4:
        return f"{val:.{precision}e}"
    return f"{val:.{precision}f}"


def run_handover_verification() -> None:
    output_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "results", "handover_transfer")
    )
    os.makedirs(output_dir, exist_ok=True)

    model = ModelParams(T=1.0, r=0.05, sigma=0.30)
    dxi_cand = 0.0025
    rho_cand = 1e9
    Mp_cand = 800
    t_h = 0.9
    L_default = 6.0

    print("=" * 110)
    print("PENALTY-TO-FRONT-FIXING HANDOVER TRANSFER VERIFICATION RUNNER")
    print(f"Candidate Settings: dxi={dxi_cand}, rho={rho_cand:.0e}, Mp={Mp_cand}, t_h={t_h}, r={model.r}, sigma={model.sigma}")
    print(f"Output Directory:   {output_dir}")
    print("=" * 110)

    summary_records: Dict[str, Any] = {
        "candidate_settings": {
            "T": model.T,
            "t_h": t_h,
            "r": model.r,
            "sigma": model.sigma,
            "dxi": dxi_cand,
            "rho": rho_cand,
            "M_p": Mp_cand,
            "L_default": L_default,
        },
        "transfers": {},
        "call_domain_study": {},
    }

    # ==========================================================================
    # Part 1: Put & Call Profile Transfers (N = 200 and N = 400)
    # ==========================================================================
    for opt_name, spec in [("Put", PutSpec()), ("Call", CallSpec())]:
        print(f"\n--- {opt_name} Option Transfer Assessment ---")
        grid = GridParams(t_h=t_h, dxi=dxi_cand, xi_max=L_default, M_p=Mp_cand)
        stage_res = run_penalty_startup_stage(spec, model, grid, rho=rho_cand)
        b_res = estimate_exercise_boundary(spec, stage_res, r=model.r, sigma=model.sigma, t_h=t_h)

        print(f"Estimator Results: E1={format_val(b_res.e1.estimate)}, E2={format_val(b_res.e2.estimate)}, E3={format_val(b_res.e3.estimate)}")
        print(f"  epsilon = {format_val(b_res.epsilon)}, resolution_ratio = {b_res.resolution_ratio:.2f} (passes >= 100: {b_res.passes_resolution_threshold})")
        print(f"  estimator is_usable = {b_res.is_usable}, fitted_kappa = {format_val(b_res.e3_details.fitted_curvature if b_res.e3_details else float('nan'))}")

        opt_records: Dict[str, Any] = {
            "boundary_estimation": {
                "E1": b_res.e1.estimate,
                "E2": b_res.e2.estimate,
                "E3": b_res.e3.estimate,
                "epsilon": b_res.epsilon,
                "resolution_ratio": b_res.resolution_ratio,
                "passes_resolution_threshold": b_res.passes_resolution_threshold,
                "is_usable": b_res.is_usable,
                "fitted_curvature": b_res.e3_details.fitted_curvature if b_res.e3_details else None,
                "theoretical_curvature": b_res.theoretical_curvature,
                "selected_nodes": b_res.e3_details.selected_indices if b_res.e3_details else None,
                "selected_xi": b_res.e3_details.selected_xi if b_res.e3_details else None,
            },
            "resolutions": {},
        }

        transfers_by_N: Dict[int, TransferResult] = {}

        for N in [200, 400]:
            t_res = transfer_penalty_to_front_fixing(
                spec=spec,
                stage_result=stage_res,
                r=model.r,
                sigma=model.sigma,
                N_front=N,
                boundary_result=b_res,
            )
            transfers_by_N[N] = t_res

            print(f"\n  N_front = {N} (dx = {t_res.dx:.4f}):")
            print(f"    Accepted: {t_res.is_valid}, Method: {t_res.interpolation_method}")
            print(f"    Exact Endpoint Value Residual:      {format_val(t_res.endpoint_residuals.exact_endpoint_value_residual)}")
            print(f"    Analytic Mapped SP Residual:        {format_val(t_res.endpoint_residuals.analytic_smooth_pasting_residual)}")
            print(f"    3-Point FD SP Residual:             {format_val(t_res.endpoint_residuals.finite_difference_smooth_pasting_residual)}")
            print(f"    FD Derivative at x=1:               {format_val(t_res.endpoint_residuals.finite_difference_derivative)} (target: {format_val(t_res.endpoint_residuals.target_derivative)})")
            print(f"    Spline Curvature at B0:             {format_val(t_res.endpoint_residuals.boundary_curvature_interpolant)} (theo: {format_val(t_res.endpoint_residuals.boundary_curvature_theoretical)})")
            print(f"    Boundary Curvature Residual:        {format_val(t_res.endpoint_residuals.boundary_curvature_residual)}")
            print(f"    Max Obstacle Violation:             {format_val(t_res.node_diagnostics.max_obstacle_violation)} (dense: {format_val(t_res.dense_diagnostics.max_obstacle_violation)})")
            print(f"    Max Non-negativity Violation:       {format_val(t_res.node_diagnostics.max_nonnegativity_violation)} (dense: {format_val(t_res.dense_diagnostics.max_nonnegativity_violation)})")
            print(f"    Slope Violations (lower/upper):     {format_val(t_res.node_diagnostics.slope_lower_violation)} / {format_val(t_res.node_diagnostics.slope_upper_violation)}")
            print(f"    Convexity Violation:                {format_val(t_res.node_diagnostics.convexity_violation)} (dense: {format_val(t_res.dense_diagnostics.convexity_violation)})")
            print(f"    Tail Truncated Queries (x < B0/L):  {t_res.num_truncated_tail_queries}")

            # Save CSV profile
            csv_path = os.path.join(output_dir, f"{opt_name.lower()}_profile_N{N}.csv")
            np.savetxt(
                csv_path,
                np.column_stack([t_res.x_grid, t_res.mapped_profile]),
                delimiter=",",
                header="x,mapped_profile",
                comments="",
                fmt="%.16e",
            )

            opt_records["resolutions"][f"N_{N}"] = {
                "N": N,
                "dx": t_res.dx,
                "is_valid": t_res.is_valid,
                "interpolation_method": t_res.interpolation_method,
                "exact_endpoint_value_residual": t_res.endpoint_residuals.exact_endpoint_value_residual,
                "analytic_smooth_pasting_residual": t_res.endpoint_residuals.analytic_smooth_pasting_residual,
                "finite_difference_smooth_pasting_residual": t_res.endpoint_residuals.finite_difference_smooth_pasting_residual,
                "finite_difference_derivative": t_res.endpoint_residuals.finite_difference_derivative,
                "target_derivative": t_res.endpoint_residuals.target_derivative,
                "boundary_curvature_interpolant": t_res.endpoint_residuals.boundary_curvature_interpolant,
                "boundary_curvature_theoretical": t_res.endpoint_residuals.boundary_curvature_theoretical,
                "boundary_curvature_residual": t_res.endpoint_residuals.boundary_curvature_residual,
                "node_obstacle_violation": t_res.node_diagnostics.max_obstacle_violation,
                "dense_obstacle_violation": t_res.dense_diagnostics.max_obstacle_violation,
                "node_nonnegativity_violation": t_res.node_diagnostics.max_nonnegativity_violation,
                "dense_nonnegativity_violation": t_res.dense_diagnostics.max_nonnegativity_violation,
                "node_slope_lower_violation": t_res.node_diagnostics.slope_lower_violation,
                "node_slope_upper_violation": t_res.node_diagnostics.slope_upper_violation,
                "node_convexity_violation": t_res.node_diagnostics.convexity_violation,
                "dense_convexity_violation": t_res.dense_diagnostics.convexity_violation,
                "num_truncated_tail_queries": t_res.num_truncated_tail_queries,
            }

        # Compare mapped profiles on common nodes (x_2j of N=400 matches x_j of N=200)
        prof_200 = transfers_by_N[200].mapped_profile
        prof_400_common = transfers_by_N[400].mapped_profile[::2]
        max_prof_diff = float(np.max(np.abs(prof_400_common - prof_200)))
        fd_ratio = (
            transfers_by_N[200].endpoint_residuals.finite_difference_smooth_pasting_residual /
            transfers_by_N[400].endpoint_residuals.finite_difference_smooth_pasting_residual
        )
        print(f"\n  Refinement Comparison (N=200 -> 400):")
        print(f"    Max profile difference on common nodes: {format_val(max_prof_diff)}")
        print(f"    3-Point FD SP Residual Ratio (N200 / N400): {fd_ratio:.4f}")

        opt_records["refinement_comparison"] = {
            "max_profile_difference": max_prof_diff,
            "fd_residual_ratio_N200_over_N400": fd_ratio,
        }
        summary_records["transfers"][opt_name] = opt_records

    # ==========================================================================
    # Part 2: Call Domain Truncation Comparison (L = 6.0, 9.0, 12.0)
    # ==========================================================================
    print("\n" + "=" * 110)
    print("CALL DOMAIN TRUNCATION STUDY (L in {6.0, 9.0, 12.0}, N=200)")
    print("=" * 110)

    common_physical_xi = [1.0, 2.0, 3.0, 4.0, 5.0]
    domain_stages: Dict[float, PenaltyStageResult] = {}
    domain_transfers: Dict[float, TransferResult] = {}
    common_xi_values: Dict[float, Dict[float, float]] = {}

    for L_val in [6.0, 9.0, 12.0]:
        grid_L = GridParams(t_h=t_h, dxi=dxi_cand, xi_max=L_val, M_p=Mp_cand)
        stage_L = run_penalty_startup_stage(CallSpec(), model, grid_L, rho=rho_cand)
        b_L = estimate_exercise_boundary(CallSpec(), stage_L, r=model.r, sigma=model.sigma, t_h=t_h)
        t_L = transfer_penalty_to_front_fixing(CallSpec(), stage_L, r=model.r, sigma=model.sigma, N_front=200, boundary_result=b_L)

        domain_stages[L_val] = stage_L
        domain_transfers[L_val] = t_L

        # Extract values at common physical coordinates
        vals: Dict[float, float] = {}
        for c_xi in common_physical_xi:
            idx = int(np.argmin(np.abs(stage_L.spatial_grid - c_xi)))
            vals[c_xi] = float(stage_L.handover_profile[idx])
        common_xi_values[L_val] = vals

        print(f"\n  Domain L = {L_val:.1f}:")
        print(f"    Estimated B0 = {format_val(b_L.e3.estimate, 10)}")
        print(f"    Truncated Tail Queries (x < B0/L): {t_L.num_truncated_tail_queries} (threshold x = {b_L.e3.estimate / L_val:.4f})")
        print("    Physical coordinate values:")
        for c_xi in common_physical_xi:
            print(f"      u(xi={c_xi:.1f}, t_h=0.9) = {format_val(vals[c_xi], 10)}")

        summary_records["call_domain_study"][f"L_{L_val:.1f}"] = {
            "L": L_val,
            "B_0": b_L.e3.estimate,
            "num_truncated_tail_queries": t_L.num_truncated_tail_queries,
            "truncation_x_threshold": b_L.e3.estimate / L_val,
            "common_xi_values": {str(k): v for k, v in vals.items()},
        }

    # Pairwise differences
    diff_6_9_xi = {c_xi: abs(common_xi_values[9.0][c_xi] - common_xi_values[6.0][c_xi]) for c_xi in common_physical_xi}
    diff_9_12_xi = {c_xi: abs(common_xi_values[12.0][c_xi] - common_xi_values[9.0][c_xi]) for c_xi in common_physical_xi}

    prof_diff_6_9 = float(np.max(np.abs(domain_transfers[9.0].mapped_profile - domain_transfers[6.0].mapped_profile)))
    prof_diff_9_12 = float(np.max(np.abs(domain_transfers[12.0].mapped_profile - domain_transfers[9.0].mapped_profile)))

    print(f"\n  Measured Common-Domain Differences:")
    print(f"    Max profile difference |v_L9(x) - v_L6(x)|:   {format_val(prof_diff_6_9)}")
    print(f"    Max profile difference |v_L12(x) - v_L9(x)|:  {format_val(prof_diff_9_12)}")
    print("    Physical coordinate pairwise differences:")
    for c_xi in common_physical_xi:
        print(f"      xi={c_xi:.1f}: |u_L9 - u_L6| = {format_val(diff_6_9_xi[c_xi])}, |u_L12 - u_L9| = {format_val(diff_9_12_xi[c_xi])}")

    summary_records["call_domain_study"]["pairwise_differences"] = {
        "max_mapped_profile_diff_L6_to_L9": prof_diff_6_9,
        "max_mapped_profile_diff_L9_to_L12": prof_diff_9_12,
        "diff_6_9_at_common_xi": {str(k): v for k, v in diff_6_9_xi.items()},
        "diff_9_12_at_common_xi": {str(k): v for k, v in diff_9_12_xi.items()},
    }

    # Save complete JSON summary
    summary_json_path = os.path.join(output_dir, "handover_transfer_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_records, f, indent=2)

    print("\n" + "=" * 110)
    print(f"Verification complete. Artifacts successfully written to: {output_dir}")
    print(f"Summary JSON: {summary_json_path}")
    print("=" * 110)


if __name__ == "__main__":
    run_handover_verification()
