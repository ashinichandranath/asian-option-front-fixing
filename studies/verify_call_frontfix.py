"""
Reproducible verification runner for American Call front-fixing solver (Milestone 13).

Executes:
  1. Provisional pipeline: penalty startup -> boundary estimation -> profile transfer
     with dxi = 0.0025, rho = 1e9, M_p = 800, r = 0.05, sigma = 0.3, T = 1.0, L = 6.0.
  2. Short gate verification from t_h = 0.9 down to 0.88 with CN stepping and
     overlap comparison against continued penalty solutions.
  3. Full call front-fixing march to t_min = 0.001 using quadratic calendar-time grid:
       - Run 1: N = M = 200 (spatial & temporal baseline)
       - Run 2: N = M = 400 (full refinement)
       - Run 3: N = 400, M = 800 (temporal convergence check)
  4. Diagnostic and refinement assessment:
       - Continuous positive-coefficient spatial scheme.
       - Matching calendar-time comparisons between refinements.
       - Max residuals (smooth-pasting <= 1e-10, value-scaled linear solve <= 1e-10).
       - Obstacle, non-negativity, slope, and convexity verification (tol <= 1e-8).
       - Discrete boundary curvature consistency reporting.
  5. Serializes summary JSON and CSV artifacts to results/call_frontfix/.
"""

import json
import math
import os
import sys
from typing import Any, Dict, List, Optional
import numpy as np

# Ensure src is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from asian_ff.boundary_estimation import estimate_exercise_boundary
from asian_ff.call_frontfix import (
    march_call_frontfix,
    assemble_call_frontfix_operator,
    compute_call_discrete_diagnostics,
)
from asian_ff.grids import build_front_fixing_spatial_grid, build_front_fixing_time_grid
from asian_ff.options import CallSpec
from asian_ff.params import GridParams, ModelParams
from asian_ff.penalty import run_penalty_startup_stage, solve_penalty_step
from asian_ff.transfer import transfer_penalty_to_front_fixing


def main():
    print("=" * 110)
    print("AMERICAN CALL FRONT-FIXING PDE SOLVER VERIFICATION RUNNER (MILESTONE 13)")
    print("Settings: T=1.0, t_h=0.9, t_min=0.001, r=0.05, sigma=0.3, L=6.0")
    print("Provisional Handover: dxi=0.0025, rho=1e+09, M_p=800")
    print("=" * 110)

    results_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "results", "call_frontfix")
    )
    os.makedirs(results_dir, exist_ok=True)
    print(f"Artifacts output directory: {results_dir}\n")

    # -------------------------------------------------------------------------
    # STAGE 1: Penalty Startup, Boundary Estimation, and Production Transfer
    # -------------------------------------------------------------------------
    print("--- Stage 1: Penalty Startup and Profile Transfer ---")
    model = ModelParams(T=1.0, sigma=0.3, r=0.05)
    grid_pen = GridParams(
        t_h=0.9,
        t_min=0.001,
        dxi=0.0025,
        xi_max=6.0,
        M_p=800,
    )
    spec = CallSpec()

    print("Running penalty startup stage (M_p = 800, dxi = 0.0025, rho = 1e9)...")
    pen_res = run_penalty_startup_stage(spec=spec, model=model, grid=grid_pen, rho=1e9)
    print(f"  Penalty stage complete: max violation = {pen_res.max_violation:.3e}")

    print("Estimating early-exercise boundary at handover time t_h = 0.9...")
    b_res = estimate_exercise_boundary(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        t_h=grid_pen.t_h,
    )
    print(f"  E1 = {b_res.e1.estimate:.8f}, E2 = {b_res.e2.estimate:.8f}, E3 = {b_res.e3.estimate:.8f}")
    print(f"  Resolution ratio = {b_res.resolution_ratio:.2f} (passes >= 100: {b_res.passes_resolution_threshold})")
    print(f"  Estimator usable = {b_res.is_usable}")
    if not b_res.is_usable:
        raise RuntimeError(f"Handover boundary estimator failed usability screen: {b_res.unusable_reason}")

    B_0 = b_res.e3.estimate
    print(f"  Accepted handover boundary B_0 = {B_0:.8f}")

    print("Transferring profile to front-fixing grids (N = 200 and N = 400)...")
    transfer_200 = transfer_penalty_to_front_fixing(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        boundary_result=b_res,
        t_h=grid_pen.t_h,
        N_front=200,
    )
    transfer_400 = transfer_penalty_to_front_fixing(
        spec=spec,
        stage_result=pen_res,
        r=model.r,
        sigma=model.sigma,
        boundary_result=b_res,
        t_h=grid_pen.t_h,
        N_front=400,
    )
    assert transfer_200.is_valid, f"N=200 transfer invalid: {transfer_200.failure_reason}"
    assert transfer_400.is_valid, f"N=400 transfer invalid: {transfer_400.failure_reason}"
    print(f"  N=200 transfer valid: method={transfer_200.interpolation_method}, FD SP residual={transfer_200.endpoint_residuals.finite_difference_smooth_pasting_residual:.3e}")
    print(f"  N=400 transfer valid: method={transfer_400.interpolation_method}, FD SP residual={transfer_400.endpoint_residuals.finite_difference_smooth_pasting_residual:.3e}\n")

    # -------------------------------------------------------------------------
    # STAGE 2: Short Gate Verification (t_h = 0.9 -> 0.88) and Penalty Overlap
    # -------------------------------------------------------------------------
    print("--- Stage 2: Short Gate Verification (t_h = 0.90 -> 0.88) ---")
    M_gate = 20
    t_gate = np.linspace(0.9, 0.88, M_gate + 1, dtype=np.float64)
    x_grid_200 = build_front_fixing_spatial_grid(200)

    print(f"Marching call front-fixing over short gate ({M_gate} CN steps, dt = {0.02 / M_gate:.4f})...")
    gate_res = march_call_frontfix(
        v_initial=transfer_200.mapped_profile,
        B_initial=B_0,
        t_grid=t_gate,
        x_grid=x_grid_200,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-14,
        max_subdivision_levels=5,
        scheme="continuous",
    )
    print("  Call front-fixing gate march complete.")
    max_gate_sp_res = max(abs(r.residual) for r in gate_res.root_results)
    max_gate_lin_res = max(d.linear_residual for d in gate_res.diagnostics[1:])
    print(f"  Max smooth-pasting residual: {max_gate_sp_res:.3e} (<= 1e-10: {max_gate_sp_res <= 1e-10})")
    print(f"  Max linear-system residual:  {max_gate_lin_res:.3e}")
    print(f"  Retries: {gate_res.num_retries}, Subdivisions: {gate_res.num_subdivisions}")
    print(f"  Boundary at t = 0.88: B_ff(0.88) = {gate_res.boundary_history[-1]:.8f}")

    print("Continuing existing penalty solution from t_h = 0.90 to 0.88 using CN (no Euler restart)...")
    payoff_pen = spec.payoff(pen_res.spatial_grid)
    u_pen_curr = pen_res.handover_profile.copy()

    def advance_penalty_interval(u_start: np.ndarray, t_s: float, t_e: float, level: int = 0) -> np.ndarray:
        try:
            u_out, _, _, _, _, _ = solve_penalty_step(
                u_old=u_start,
                t_old=t_s,
                t_new=t_e,
                xi_grid=pen_res.spatial_grid,
                payoff_grid=payoff_pen,
                theta=0.5,
                t_eval=0.5 * (t_s + t_e),
                rho=1e9,
                sigma=model.sigma,
                r=model.r,
                upper_dirichlet_new=0.0,
                upper_dirichlet_old=0.0,
            )
            return u_out
        except RuntimeError as err:
            if level >= 3:
                raise RuntimeError(f"Penalty overlap step failed on [{t_e:.6f}, {t_s:.6f}]: {err}")
            t_mid_step = 0.5 * (t_s + t_e)
            u_half = advance_penalty_interval(u_start, t_s, t_mid_step, level + 1)
            return advance_penalty_interval(u_half, t_mid_step, t_e, level + 1)

    t_pen_gate_steps = np.linspace(0.9, 0.88, 41, dtype=np.float64)  # dt = 0.0005
    for i in range(len(t_pen_gate_steps) - 1):
        u_pen_curr = advance_penalty_interval(u_pen_curr, t_pen_gate_steps[i], t_pen_gate_steps[i + 1])
    u_pen_088 = u_pen_curr

    # Compare at matching physical coordinates xi in [B_c(0.88) * 1.02, 3.0]
    B_ff_088 = gate_res.boundary_history[-1]
    v_ff_088 = gate_res.profile_history[-1]
    xi_sample = np.linspace(B_ff_088 * 1.02, 3.0, 25)
    u_pen_sample = np.interp(xi_sample, pen_res.spatial_grid, u_pen_088)
    # Physical u(xi, t) = v(B_c(t) / xi, t)
    x_eval = B_ff_088 / xi_sample
    u_ff_sample = np.interp(x_eval, x_grid_200, v_ff_088)
    diff_gate = np.abs(u_pen_sample - u_ff_sample)
    max_gate_diff = float(np.max(diff_gate))
    mean_gate_diff = float(np.mean(diff_gate))
    print(f"  Physical coordinate comparison on [{xi_sample[0]:.4f}, {xi_sample[-1]:.4f}]:")
    print(f"    Max profile difference |u_ff - u_pen|:  {max_gate_diff:.3e}")
    print(f"    Mean profile difference |u_ff - u_pen|: {mean_gate_diff:.3e}")

    # Save short gate overlap comparison CSV
    gate_csv_path = os.path.join(results_dir, "short_gate_overlap.csv")
    with open(gate_csv_path, "w", encoding="utf-8") as f:
        f.write("xi,u_frontfix,u_penalty,absolute_difference\n")
        for xi_v, u_f, u_p, diff_v in zip(xi_sample, u_ff_sample, u_pen_sample, diff_gate):
            f.write(f"{xi_v:.6f},{u_f:.10e},{u_p:.10e},{diff_v:.10e}\n")
    print(f"  Short gate overlap CSV saved to: {gate_csv_path}\n")

    # -------------------------------------------------------------------------
    # STAGE 3: Full Call Stage Marching (t_h = 0.9 -> t_min = 0.001)
    # -------------------------------------------------------------------------
    print("--- Stage 3: Full American Call Front-Fixing March ---")
    print("Time grid: quadratic t_k = t_min + (t_h - t_min) * (1 - k/M)^2 from t_h = 0.9 down to t_min = 0.001")

    # 1. Full march: N = M = 200
    print("\nExecuting Run 1: N = M = 200...")
    t_grid_200 = build_front_fixing_time_grid(t_h=0.9, t_min=0.001, M=200)
    res_200 = march_call_frontfix(
        v_initial=transfer_200.mapped_profile,
        B_initial=B_0,
        t_grid=t_grid_200,
        x_grid=x_grid_200,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-14,
        max_subdivision_levels=5,
        scheme="continuous",
        catch_failure=True,
    )
    if res_200.is_complete:
        print(f"  Run 1 (N = 200) completed full march to t_min = {res_200.target_time} successfully.")
        print(f"  Final boundary B(t_min):             {res_200.boundary_history[-1]:.10f}")
    else:
        print(f"  Run 1 (N = 200) stopped at t = {res_200.last_accepted_time:.6f} ({len(res_200.time_nodes)} steps accepted).")
        print(f"  Failure: {res_200.failure_message}")
        print(f"  Boundary at last accepted time B(t={res_200.last_accepted_time:.6f}): {res_200.boundary_history[-1]:.10f}")
    print(f"  Accepted steps: {len(res_200.time_nodes)}, Retries: {res_200.num_retries}, Subdivisions: {res_200.num_subdivisions}")
    val_inc_200_str = f"{res_200.target_inception_value:.10f}" if res_200.target_inception_value is not None else "None"
    print(f"  Near-inception value u(xi=1, t_min): {val_inc_200_str}")

    # 2. Full march: N = M = 400
    print("\nExecuting Run 2: N = M = 400...")
    t_grid_400 = build_front_fixing_time_grid(t_h=0.9, t_min=0.001, M=400)
    x_grid_400 = build_front_fixing_spatial_grid(400)
    res_400 = march_call_frontfix(
        v_initial=transfer_400.mapped_profile,
        B_initial=B_0,
        t_grid=t_grid_400,
        x_grid=x_grid_400,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-14,
        max_subdivision_levels=5,
        scheme="continuous",
        catch_failure=True,
    )
    if res_400.is_complete:
        print(f"  Run 2 (N = 400) completed full march to t_min = {res_400.target_time} successfully.")
        print(f"  Final boundary B(t_min):             {res_400.boundary_history[-1]:.10f}")
    else:
        print(f"  Run 2 (N = 400) stopped at t = {res_400.last_accepted_time:.6f} ({len(res_400.time_nodes)} steps accepted).")
        print(f"  Failure: {res_400.failure_message}")
        print(f"  Boundary at last accepted time B(t={res_400.last_accepted_time:.6f}): {res_400.boundary_history[-1]:.10f}")
    print(f"  Accepted steps: {len(res_400.time_nodes)}, Retries: {res_400.num_retries}, Subdivisions: {res_400.num_subdivisions}")
    val_inc_400_str = f"{res_400.target_inception_value:.10f}" if res_400.target_inception_value is not None else "None"
    print(f"  Near-inception value u(xi=1, t_min): {val_inc_400_str}")

    # 3. Temporal convergence check: N = 400, M = 800
    print("\nExecuting Run 3: N = 400, M = 800 (temporal check)...")
    t_grid_800 = build_front_fixing_time_grid(t_h=0.9, t_min=0.001, M=800)
    res_800 = march_call_frontfix(
        v_initial=transfer_400.mapped_profile,
        B_initial=B_0,
        t_grid=t_grid_800,
        x_grid=x_grid_400,
        sigma=model.sigma,
        r=model.r,
        tol_res=1e-10,
        tol_b=1e-14,
        max_subdivision_levels=5,
        scheme="continuous",
        catch_failure=True,
    )
    if res_800.is_complete:
        print(f"  Run 3 (N = 400, M = 800) completed full march to t_min = {res_800.target_time} successfully.")
        print(f"  Final boundary B(t_min):             {res_800.boundary_history[-1]:.10f}")
    else:
        print(f"  Run 3 (N = 400, M = 800) stopped at t = {res_800.last_accepted_time:.6f} ({len(res_800.time_nodes)} steps accepted).")
        print(f"  Failure: {res_800.failure_message}")
        print(f"  Boundary at last accepted time B(t={res_800.last_accepted_time:.6f}): {res_800.boundary_history[-1]:.10f}")
    print(f"  Accepted steps: {len(res_800.time_nodes)}, Retries: {res_800.num_retries}, Subdivisions: {res_800.num_subdivisions}")
    val_inc_800_str = f"{res_800.target_inception_value:.10f}" if res_800.target_inception_value is not None else "None"
    print(f"  Near-inception value u(xi=1, t_min): {val_inc_800_str}")

    # -------------------------------------------------------------------------
    # STAGE 4: Diagnostics and Resolution Comparison
    # -------------------------------------------------------------------------
    print("\n--- Stage 4: Diagnostics and Resolution Comparison ---")

    def summarize_diagnostics(res: Any, name: str) -> Dict[str, Any]:
        sp_residuals = [abs(r.residual) for r in res.root_results]
        lin_residuals = [d.linear_residual for d in res.diagnostics[1:]]
        obst_violations = [d.obstacle_violation for d in res.diagnostics]
        nonneg_violations = [d.nonnegativity_violation for d in res.diagnostics]
        slope_lower_viols = [d.slope_lower_violation for d in res.diagnostics]
        slope_upper_viols = [d.slope_upper_violation for d in res.diagnostics]
        convex_viols = [d.convexity_violation for d in res.diagnostics]
        curv_residuals = [d.curvature_residual for d in res.diagnostics]
        upwind_fractions = [d.upwind_fraction for d in res.diagnostics[1:]]
        added_diffs = [d.max_added_diffusion for d in res.diagnostics[1:]]

        max_sp = max(sp_residuals) if sp_residuals else 0.0
        max_lin = max(lin_residuals) if lin_residuals else 0.0
        max_obst = max(obst_violations) if obst_violations else 0.0
        max_nonneg = max(nonneg_violations) if nonneg_violations else 0.0
        max_slope_l = max(slope_lower_viols) if slope_lower_viols else 0.0
        max_slope_u = max(slope_upper_viols) if slope_upper_viols else 0.0
        max_convex = max(convex_viols) if convex_viols else 0.0
        max_curv = max(curv_residuals) if curv_residuals else 0.0
        mean_upwind = float(np.mean(upwind_fractions)) if upwind_fractions else 0.0
        max_diff = max(added_diffs) if added_diffs else 0.0

        print(f"\nDiagnostics for {name}:")
        print(f"  Status:                         {'Complete' if res.is_complete else f'Stopped at t={res.last_accepted_time:.6f}'}")
        print(f"  Max smooth-pasting residual:    {max_sp:.3e} (<= 1e-10: {max_sp <= 1e-10})")
        print(f"  Max linear-solve residual:      {max_lin:.3e} (<= 1e-10: {max_lin <= 1e-10})")
        print(f"  Max obstacle violation:         {max_obst:.3e} (<= 1e-8: {max_obst <= 1e-8})")
        print(f"  Max non-negativity violation:   {max_nonneg:.3e} (<= 1e-8: {max_nonneg <= 1e-8})")
        print(f"  Max slope violation (lower/up): {max_slope_l:.3e} / {max_slope_u:.3e} (<= 1e-8: {max(max_slope_l, max_slope_u) <= 1e-8})")
        print(f"  Max convexity violation:        {max_convex:.3e} (<= 1e-8: {max_convex <= 1e-8})")
        print(f"  Max boundary curvature residual:{max_curv:.3e}")
        print(f"  Mean active diffusion fraction: {mean_upwind:.2%}")
        print(f"  Max added numerical diffusion:  {max_diff:.3e}")

        return {
            "is_complete": bool(res.is_complete),
            "target_time": float(res.target_time),
            "target_inception_value": float(res.target_inception_value) if res.target_inception_value is not None else None,
            "last_accepted_time": float(res.last_accepted_time),
            "last_accepted_value": float(res.last_accepted_value),
            "failed_subinterval": [float(v) for v in res.failed_subinterval] if res.failed_subinterval is not None else None,
            "failure_message": str(res.failure_message) if res.failure_message is not None else None,
            "max_smooth_pasting_residual": max_sp,
            "max_linear_residual": max_lin,
            "max_obstacle_violation": max_obst,
            "max_nonnegativity_violation": max_nonneg,
            "max_slope_lower_violation": max_slope_l,
            "max_slope_upper_violation": max_slope_u,
            "max_convexity_violation": max_convex,
            "max_curvature_residual": max_curv,
            "mean_upwind_fraction": mean_upwind,
            "max_added_diffusion": max_diff,
            "final_boundary_B": float(res.boundary_history[-1]),
            "num_retries": int(res.num_retries),
            "num_subdivisions": int(res.num_subdivisions),
        }

    summary_200 = summarize_diagnostics(res_200, "N = M = 200")
    summary_400 = summarize_diagnostics(res_400, "N = M = 400")
    summary_800 = summarize_diagnostics(res_800, "N = 400, M = 800")

    # Compare boundaries at matching actual calendar times within tol = 1e-10
    def compare_matching_times(res_a: Any, res_b: Any, name_a: str, name_b: str):
        b_diffs = []
        v_diffs = []
        matching_times = []
        for t_a, b_a, v_a in zip(res_a.time_nodes, res_a.boundary_history, res_a.value_at_xi_1_history):
            closest_idx = int(np.argmin(np.abs(res_b.time_nodes - t_a)))
            t_b = res_b.time_nodes[closest_idx]
            if abs(t_a - t_b) <= 1e-10:
                matching_times.append(t_a)
                b_diffs.append(abs(b_a - res_b.boundary_history[closest_idx]))
                v_diffs.append(abs(v_a - res_b.value_at_xi_1_history[closest_idx]))

        max_b = float(max(b_diffs)) if b_diffs else 0.0
        mean_b = float(np.mean(b_diffs)) if b_diffs else 0.0
        max_v = float(max(v_diffs)) if v_diffs else 0.0
        diff_inc = (
            float(abs(res_a.target_inception_value - res_b.target_inception_value))
            if (res_a.target_inception_value is not None and res_b.target_inception_value is not None)
            else None
        )
        print(f"\nRefinement Differences ({name_a} vs {name_b}, {len(matching_times)} matching calendar times):")
        print(f"  Max boundary difference |B_b - B_a|:                {max_b:.6e}")
        print(f"  Mean boundary difference |B_b - B_a|:               {mean_b:.6e}")
        print(f"  Max value difference at xi = 1:                     {max_v:.6e}")
        if diff_inc is not None:
            print(f"  Near-inception value difference at t_min:           {diff_inc:.6e}")
        return {
            "num_matching_times": len(matching_times),
            "max_boundary_difference": max_b,
            "mean_boundary_difference": mean_b,
            "max_value_at_xi_1_difference": max_v,
            "near_inception_value_difference": diff_inc,
        }

    comp_200_400 = compare_matching_times(res_200, res_400, "N=M=200", "N=M=400")
    comp_400_800 = compare_matching_times(res_400, res_800, "N=400,M=400", "N=400,M=800")

    # -------------------------------------------------------------------------
    # STAGE 5: Save CSV Profiles and Summary JSON
    # -------------------------------------------------------------------------
    print("\n--- Stage 5: Serializing Reproducible Output Files ---")

    def save_boundary_csv(res: Any, transfer_init: Any, filename: str):
        filepath = os.path.join(results_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("step,time,B,value_at_xi_1,smooth_pasting_residual,linear_residual,upwind_fraction\n")
            for idx in range(len(res.time_nodes)):
                sp = res.root_results[idx - 1].residual if idx > 0 else transfer_init.endpoint_residuals.finite_difference_smooth_pasting_residual
                lin = res.diagnostics[idx].linear_residual
                upw = res.diagnostics[idx].upwind_fraction
                f.write(f"{idx},{res.time_nodes[idx]:.10f},{res.boundary_history[idx]:.10f},"
                        f"{res.value_at_xi_1_history[idx]:.10e},{sp:.10e},{lin:.10e},{upw:.4f}\n")
        print(f"  Saved boundary history to: {filepath}")

    save_boundary_csv(res_200, transfer_200, "call_boundary_N200.csv")
    save_boundary_csv(res_400, transfer_400, "call_boundary_N400.csv")
    save_boundary_csv(res_800, transfer_400, "call_boundary_N400_M800.csv")

    # Solution snapshots at selected times
    snapshot_targets = [0.9, 0.75, 0.5, 0.25, 0.1, 0.01, 0.001]

    def save_snapshots(res: Any, x_grid: np.ndarray, filename: str):
        filepath = os.path.join(results_dir, filename)
        t_min_reached = float(np.min(res.time_nodes))
        t_max_reached = float(np.max(res.time_nodes))
        indices = []
        actual_times = []
        valid_cols = []
        for target in snapshot_targets:
            # First check that requested time lies strictly inside the computed interval
            if target < t_min_reached - 1e-12 or target > t_max_reached + 1e-12:
                indices.append(None)
                actual_times.append(None)
                valid_cols.append(f"v_t_{target:.4f}_unavailable")
                continue

            closest_idx = int(np.argmin(np.abs(res.time_nodes - target)))
            closest_time = res.time_nodes[closest_idx]
            if abs(closest_time - target) <= 0.01:
                indices.append(closest_idx)
                actual_times.append(closest_time)
                valid_cols.append(f"v_t_{closest_time:.4f}")
            else:
                indices.append(None)
                actual_times.append(None)
                valid_cols.append(f"v_t_{target:.4f}_unavailable")

        with open(filepath, "w", encoding="utf-8") as f:
            header = "x," + ",".join(valid_cols) + "\n"
            f.write(header)
            for j in range(len(x_grid)):
                row_vals = [f"{x_grid[j]:.6f}"]
                for idx in indices:
                    if idx is not None:
                        row_vals.append(f"{res.profile_history[idx][j]:.10e}")
                    else:
                        row_vals.append("nan")
                f.write(",".join(row_vals) + "\n")
        print(f"  Saved snapshot profiles to: {filepath}")

    save_snapshots(res_200, x_grid_200, "call_snapshot_profiles_N200.csv")
    save_snapshots(res_400, x_grid_400, "call_snapshot_profiles_N400.csv")

    # Complete summary JSON
    prov_ok = bool(res_400.is_complete and res_800.is_complete)
    coarse_ok = bool(res_200.is_complete)

    summary_data = {
        "overall_status": {
            "provisional_configurations_completed": prov_ok,
            "provisional_configurations_status": "completed_full_horizon" if prov_ok else "incomplete",
            "coarse_grid_completed": coarse_ok,
            "coarse_grid_limitation": None if coarse_ok else f"N=200, M=200 stopped at t={res_200.last_accepted_time:.6f} due to discrete convexity check",
            "accuracy_limitation": "Large boundary curvature residual remains an unresolved accuracy diagnostic across all grids",
        },
        "candidate_settings": {
            "T": model.T,
            "t_h": grid_pen.t_h,
            "t_min": grid_pen.t_min,
            "time_grid_formula": "t_k = t_min + (t_h - t_min) * (1 - k/M)^2",
            "r": model.r,
            "sigma": model.sigma,
            "L": grid_pen.xi_max,
            "dxi": grid_pen.dxi,
            "rho": 1e9,
            "M_p": grid_pen.M_p,
            "tol_res": 1e-10,
            "tol_b": 1e-14,
            "tol_lin": 1e-10,
            "tol_obs": 1e-8,
            "tol_nonneg": 1e-8,
            "tol_slope": 1e-8,
            "tol_conv": 1e-8,
            "max_subdivision_levels": 5,
            "spatial_scheme": "continuous",
        },
        "handover_transfer": {
            "B_0": float(B_0),
            "passes_resolution_threshold": bool(b_res.passes_resolution_threshold),
            "resolution_ratio": float(b_res.resolution_ratio),
            "initial_fd_smooth_pasting_residual_N200": float(transfer_200.endpoint_residuals.finite_difference_smooth_pasting_residual),
            "initial_fd_smooth_pasting_residual_N400": float(transfer_400.endpoint_residuals.finite_difference_smooth_pasting_residual),
        },
        "short_gate_overlap": {
            "t_start": 0.9,
            "t_end": 0.88,
            "M_gate": M_gate,
            "max_gate_smooth_pasting_residual": float(max_gate_sp_res),
            "max_gate_linear_residual": float(max_gate_lin_res),
            "B_ff_at_088": float(B_ff_088),
            "max_profile_difference_vs_penalty": float(max_gate_diff),
            "mean_profile_difference_vs_penalty": float(mean_gate_diff),
        },
        "full_march_N200": summary_200,
        "full_march_N400": summary_400,
        "temporal_check_N400_M800": summary_800,
        "refinement_comparison_N200_vs_N400": {
            **comp_200_400,
            "convergence_order_inferred": False,
            "note": "Refinement comparison performed across matching calendar times up to last accepted coarse-grid time. Two full-march resolutions do not infer an asymptotic convergence order, and large curvature residual remains an unresolved accuracy diagnostic.",
        },
        "temporal_comparison_M400_vs_M800": {
            **comp_400_800,
            "convergence_order_inferred": False,
        },
    }

    summary_json_path = os.path.join(results_dir, "call_frontfix_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"  Summary JSON saved to: {summary_json_path}")

    print("\n" + "=" * 110)
    print("VERIFICATION STUDY EXECUTION SUMMARY:")
    print(f"  Provisional full-horizon configurations (N=400, M=400 and N=400, M=800): {'SUCCESS' if prov_ok else 'INCOMPLETE'}")
    print(f"  Coarse-grid configuration (N=200, M=200): {'COMPLETED' if coarse_ok else f'STOPPED AT t={res_200.last_accepted_time:.6f} AS DOCUMENTED'}")
    print("=" * 110)


if __name__ == "__main__":
    main()
