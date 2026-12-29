"""
Milestone 19: Final Results Consolidation and Research Report Assembly.

Consolidates numerical records from all completed project milestones into a unified,
audited final directory (`results/final_report/`), generating:
  1. Machine-readable tables in CSV format.
  2. Publication-quality PNG and vector PDF figures.
  3. A comprehensive summary JSON manifest with source provenance and SHA256 hashes.
  4. Figure and table index with reproduction instructions.
  5. The comprehensive dissertation-grade Markdown research report (RESEARCH_REPORT.md).

Strict Constraints:
  - English only throughout.
  - Separate put and call evaluations (no cross-option comparisons or parity tests).
  - Explicit observed numerical diagnostics; no unsupported error allowances.
  - Near-inception normalized value u(1, t_min) described accurately (never an exact t=0 price).
  - Retention of curvature residuals, boundary resolution limits, and averaging uncertainties.
"""

import csv
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure src is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_final_consolidation() -> None:
    print("=" * 100)
    print("MILESTONE 19: FINAL SCIENTIFIC CONSOLIDATION & RESEARCH REPORT ASSEMBLY")
    print("=" * 100)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_base = os.path.join(base_dir, "results")
    final_dir = os.path.join(results_base, "final_report")
    tables_dir = os.path.join(final_dir, "tables")
    figures_dir = os.path.join(final_dir, "figures")

    os.makedirs(final_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Load Audited Source Artifacts
    # -------------------------------------------------------------------------
    print("\n[1/5] Loading audited records from previous milestones...")
    
    # Milestone 15: Spatial Refinement
    m15_json_path = os.path.join(results_base, "spatial_refinement", "spatial_refinement_summary.json")
    with open(m15_json_path, "r", encoding="utf-8") as f:
        m15_data = json.load(f)
    print(f"  Loaded M15 Spatial Refinement data (Put & Call, N in [400, 800, 1600]).")

    # Milestone 16: Penalty Startup & Handover Sensitivity
    m16_json_path = os.path.join(results_base, "handover_sensitivity", "handover_sensitivity_summary.json")
    with open(m16_json_path, "r", encoding="utf-8") as f:
        m16_data = json.load(f)
    print(f"  Loaded M16 Handover Sensitivity data (Cases A, B, C).")

    # Milestone 17: Model & Parameter Sensitivity
    m17_json_path = os.path.join(results_base, "model_sensitivity", "model_sensitivity_summary.json")
    with open(m17_json_path, "r", encoding="utf-8") as f:
        m17_data = json.load(f)
    print(f"  Loaded M17 Model Sensitivity data (11 OFAT configurations per option).")

    # Milestone 18/19: Independent Simulation Validation
    m18_json_path = os.path.join(results_base, "simulation_validation", "master_simulation_summary.json")
    with open(m18_json_path, "r", encoding="utf-8") as f:
        m18_data = json.load(f)
    print(f"  Loaded M18/19 Simulation Validation data (European & American benchmarks).")

    # PDE Boundaries
    pde_bnd_put_path = os.path.join(results_base, "simulation_validation", "pde_boundary_put.json")
    pde_bnd_call_path = os.path.join(results_base, "simulation_validation", "pde_boundary_call.json")
    with open(pde_bnd_put_path, "r", encoding="utf-8") as f:
        bnd_put_data = json.load(f)
    with open(pde_bnd_call_path, "r", encoding="utf-8") as f:
        bnd_call_data = json.load(f)
    print(f"  Loaded PDE Boundaries (Put: {len(bnd_put_data['time_nodes'])} nodes, Call: {len(bnd_call_data['time_nodes'])} nodes).")

    # -------------------------------------------------------------------------
    # 2. Programmatically Generate Machine-Readable Tables (CSV)
    # -------------------------------------------------------------------------
    print("\n[2/5] Exporting machine-readable CSV tables...")
    generated_tables: List[Dict[str, str]] = []

    # Table 1: Baseline Front-Fixing Summary
    t1_path = os.path.join(tables_dir, "table1_baseline_frontfixing_summary.csv")
    t1_rows = []
    for opt in ["put", "call"]:
        b_rec = m17_data["records"][opt]["baseline"]
        if "tmin_scaled_curv_res" not in b_rec:
            raise KeyError(f"Missing required diagnostic 'tmin_scaled_curv_res' in baseline record for {opt}")
        t1_rows.append({
            "option_type": opt.upper(),
            "r": b_rec["r"],
            "sigma": b_rec["sigma"],
            "T": b_rec["T"],
            "handover_time_th": b_rec["t_h"],
            "cutoff_time_tmin": b_rec["t_min"],
            "startup_grid_Mp": b_rec["M_p"],
            "startup_grid_dxi": b_rec["dxi"],
            "penalty_rho": b_rec["rho"],
            "handover_B0": b_rec["B_0"],
            "frontfix_grid_N_intervals": b_rec["N_ff"],
            "frontfix_grid_N_nodes": b_rec["N_ff"] + 1,
            "frontfix_grid_M": b_rec["M_ff"],
            "near_inception_price_u1_tmin": b_rec["u1_tmin"],
            "boundary_B_tmin": b_rec["B_tmin"],
            "midlife_price_u1_05T": b_rec["u1_midlife"],
            "midlife_boundary_B_05T": b_rec["B_midlife"],
            "transfer_curvature_res": b_rec["transfer_curvature_res"],
            "tmin_scaled_curvature_residual": b_rec["tmin_scaled_curv_res"],
        })
    with open(t1_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        w.writeheader()
        w.writerows(t1_rows)
    generated_tables.append({"id": "Table 1", "file": "table1_baseline_frontfixing_summary.csv", "description": "Baseline front-fixing solver configuration and results."})

    # Table 2: Spatial Refinement (M15)
    for opt in ["put", "call"]:
        t2_path = os.path.join(tables_dir, f"table2_spatial_refinement_{opt}.csv")
        t2_rows = []
        runs = m15_data[opt]["runs"]
        for key in ["N=400_M=1600", "N=800_M=1600", "N=1600_M=1600"]:
            r_data = runs[key]
            t2_rows.append({
                "option_type": opt.upper(),
                "N_intervals": r_data["N"],
                "N_nodes": r_data["N"] + 1,
                "M": r_data["M"],
                "mesh_step_dx": r_data["dx"],
                "near_inception_value_u1_tmin": r_data["near_inception_value"],
                "endpoint_boundary_B_tmin": r_data["final_boundary"],
                "midlife_value_u1_mid": r_data["midlife_value"],
                "midlife_boundary_B_mid": r_data["midlife_boundary"],
                "tmin_scaled_curv_residual": r_data["tmin_scaled_curv_res"],
                "midlife_scaled_curv_residual": r_data["midlife_scaled_curv_res"],
                "runtime_sec": r_data["runtime_sec"],
            })
        with open(t2_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
            w.writeheader()
            w.writerows(t2_rows)
        generated_tables.append({"id": f"Table 2 ({opt.upper()})", "file": f"table2_spatial_refinement_{opt}.csv", "description": f"Front-fixing spatial refinement study for {opt.upper()} with fixed handover data."})

    # Table 3: Penalty Startup Sensitivity (M16)
    for opt in ["put", "call"]:
        t3_path = os.path.join(tables_dir, f"table3_startup_sensitivity_{opt}.csv")
        t3_rows = []
        startup = m16_data[opt]["startup"]
        ff = m16_data[opt]["frontfix"]
        for cid in ["A", "B", "C"]:
            s_data = startup[cid]
            f_data = ff[cid]
            t3_rows.append({
                "option_type": opt.upper(),
                "case_id": cid,
                "startup_dxi": s_data["dxi"],
                "startup_Mp": s_data["M_p"],
                "penalty_rho": s_data["rho"],
                "max_obstacle_violation": s_data["max_obstacle_violation"],
                "resolution_ratio": s_data["resolution_ratio"],
                "is_usable": s_data["is_usable"],
                "handover_B0": s_data.get("B_0", s_data.get("e3_estimate")),
                "startup_u1_th": s_data.get("startup_u_at_xi_1_th", s_data.get("startup_u1_th", float("nan"))),
                "ff_price_u1_tmin": f_data["near_inception_value"],
                "ff_boundary_B_tmin": f_data["final_boundary"],
            })
        with open(t3_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t3_rows[0].keys()))
            w.writeheader()
            w.writerows(t3_rows)
        generated_tables.append({"id": f"Table 3 ({opt.upper()})", "file": f"table3_startup_sensitivity_{opt}.csv", "description": f"Penalty startup and handover sensitivity (Cases A, B, C) for {opt.upper()}."})

    # Table 4: Model Sensitivity (M17)
    for opt in ["put", "call"]:
        t4_path = os.path.join(tables_dir, f"table4_model_sensitivity_{opt}.csv")
        t4_rows = []
        recs = m17_data["records"][opt]
        b_rec = recs["baseline"]
        for cid, r_data in recs.items():
            u1_tau002 = r_data.get("u1_at_tau_002", float("nan"))
            b_u1_tau002 = b_rec.get("u1_at_tau_002", float("nan"))
            b_tau002 = r_data.get("B_at_tau_002", float("nan"))
            b_b_tau002 = b_rec.get("B_at_tau_002", float("nan"))
            t4_rows.append({
                "option_type": opt.upper(),
                "config_id": cid,
                "group": r_data["group"],
                "param_name": r_data["param_name"],
                "param_value": r_data["param_value"],
                "valuation_time_endpoint": r_data["t_min"],
                "u1_tmin": r_data["u1_tmin"],
                "B_tmin": r_data["B_tmin"],
                "delta_u1_tmin": r_data["u1_tmin"] - b_rec["u1_tmin"],
                "delta_B_tmin": r_data["B_tmin"] - b_rec["B_tmin"],
                "common_valuation_time": 0.002,
                "u1_at_tau_002": u1_tau002,
                "B_at_tau_002": b_tau002,
                "delta_u1_at_tau_002": (u1_tau002 - b_u1_tau002) if (not math.isnan(u1_tau002) and not math.isnan(b_u1_tau002)) else float("nan"),
                "delta_B_at_tau_002": (b_tau002 - b_b_tau002) if (not math.isnan(b_tau002) and not math.isnan(b_b_tau002)) else float("nan"),
                "transfer_valid": r_data["transfer_valid"],
                "is_complete": r_data["is_complete"],
            })
        with open(t4_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t4_rows[0].keys()))
            w.writeheader()
            w.writerows(t4_rows)
        generated_tables.append({"id": f"Table 4 ({opt.upper()})", "file": f"table4_model_sensitivity_{opt}.csv", "description": f"One-factor-at-a-time (OFAT) sensitivity study across 11 configurations for {opt.upper()}."})

    # Table 5: European Simulation Validation & Pilot Statistics (M18/19)
    t5_path = os.path.join(tables_dir, "table5_european_simulation_validation.csv")
    t5_rows = []
    for opt in ["put", "call"]:
        eur = m18_data["options"][opt]["european_mc"]
        for n_str in ["250", "500", "1000", "2000"]:
            rec = eur[n_str]
            t5_rows.append({
                "option_type": opt.upper(),
                "monitoring_steps_n": int(n_str),
                "num_pricing_paths": rec["num_paths"],
                "price_plain": rec["price_plain"],
                "se_plain": rec["se_plain"],
                "ci95_plain_low": rec["ci95_plain"][0],
                "ci95_plain_high": rec["ci95_plain"][1],
                "price_cv": rec["price_cv"],
                "se_cv": rec["se_cv"],
                "ci95_cv_low": rec["ci95_cv"][0],
                "ci95_cv_high": rec["ci95_cv"][1],
                "variance_reduction": rec["variance_reduction"],
                "beta_used": rec["beta_used"],
                "pilot_analytical_E_Y": rec["pilot_expected"],
                "pilot_mc_mean": rec["pilot_mean"],
                "pilot_se": rec["pilot_se"],
                "pilot_z_score": rec["formula_check_z"],
                "pilot_formula_check_passed": rec["formula_check_passed"],
                "pilot_num_paths": rec.get("pilot_paths", rec.get("pilot_num_paths", 10000)),
                "pilot_seed": rec.get("pilot_seed", None),
            })
    with open(t5_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t5_rows[0].keys()))
        w.writeheader()
        w.writerows(t5_rows)
    generated_tables.append({"id": "Table 5", "file": "table5_european_simulation_validation.csv", "description": "European Monte Carlo pricing and complete geometric-control pilot statistics."})

    # Table 6: American Simulation Validation (M18/19)
    t6_path = os.path.join(tables_dir, "table6_american_simulation_validation.csv")
    t6_rows = []
    for opt in ["put", "call"]:
        pde_val = m18_data["options"][opt]["american_pde_price"]
        lsm = m18_data["options"][opt]["american_lsm"]
        bnd = m18_data["options"][opt]["american_boundary"]
        for m_str in ["50", "100", "200"]:
            l_rec = lsm[m_str]
            b_rec = bnd[m_str]
            t6_rows.append({
                "option_type": opt.upper(),
                "method": "LSM (V5)",
                "exercise_dates_m": int(m_str),
                "num_pricing_paths": l_rec["num_pricing_paths"],
                "price": l_rec["price"],
                "se": l_rec["se"],
                "ci95_low": l_rec["ci95"][0],
                "ci95_high": l_rec["ci95"][1],
                "early_exercise_fraction": l_rec["early_exercise_fraction"],
                "continuous_pde_price": pde_val,
                "gap_to_pde": pde_val - l_rec["price"],
                "policy_restricted": l_rec["policy_restricted"],
            })
            t6_rows.append({
                "option_type": opt.upper(),
                "method": "Computed Boundary (V6)",
                "exercise_dates_m": int(m_str),
                "num_pricing_paths": b_rec["num_pricing_paths"],
                "price": b_rec["price"],
                "se": b_rec["se"],
                "ci95_low": b_rec["ci95"][0],
                "ci95_high": b_rec["ci95"][1],
                "early_exercise_fraction": b_rec["early_exercise_fraction"],
                "continuous_pde_price": pde_val,
                "gap_to_pde": pde_val - b_rec["price"],
                "policy_restricted": b_rec["policy_restricted"],
            })
    with open(t6_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t6_rows[0].keys()))
        w.writeheader()
        w.writerows(t6_rows)
    generated_tables.append({"id": "Table 6", "file": "table6_american_simulation_validation.csv", "description": "American Bermudan Monte Carlo pricing (LSM and Computed Boundary)."})

    # Table 7: Section 9.3 Acceptance Criteria Evaluation
    t7_path = os.path.join(tables_dir, "table7_acceptance_criteria_evaluation.csv")
    t7_rows = []
    for opt in ["put", "call"]:
        crit = m18_data["options"][opt]["acceptance_criteria"]
        t7_rows.append({
            "option_type": opt.upper(),
            "crit2_pde_price": crit["crit2_pde_price"],
            "crit2_mc_price": crit["crit2_mc_price"],
            "crit2_diff": crit["crit2_diff"],
            "crit2_se": crit["crit2_se"],
            "crit2_averaging_change": crit["crit2_averaging_change"],
            "crit2_joint_refine_diff": crit["crit2_spatial_refine_diff"],
            "crit2_domain_diff": crit["crit2_domain_diff"],
            "crit2_diagnostic_threshold": crit["crit2_diagnostic_threshold"],
            "crit2_passed": crit["crit2_passed"],
            "crit2_assessment": crit["crit2_assessment"],
            "crit3_pde_price": crit["crit3_pde_price"],
            "crit3_lsm_price": crit["crit3_lsm_price"],
            "crit3_lsm_gap": crit["crit3_lsm_gap"],
            "crit3_lsm_assessment": crit["crit3_lsm_assessment"],
            "crit3_bnd_price": crit["crit3_bnd_price"],
            "crit3_bnd_gap": crit["crit3_bnd_gap"],
            "crit3_bnd_assessment": crit["crit3_bnd_assessment"],
        })
    with open(t7_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t7_rows[0].keys()))
        w.writeheader()
        w.writerows(t7_rows)
    generated_tables.append({"id": "Table 7", "file": "table7_acceptance_criteria_evaluation.csv", "description": "Section 9.3 Acceptance Criteria evaluation using pure observed numerical diagnostics."})

    print(f"  Exported {len(generated_tables)} machine-readable CSV tables to {tables_dir}.")

    # -------------------------------------------------------------------------
    # 3. Generate Publication-Quality Figures (PNG & PDF)
    # -------------------------------------------------------------------------
    print("\n[3/5] Rendering publication-quality PNG and vector PDF figures...")
    generated_figures: List[Dict[str, str]] = []

    # Figure 1: Baseline Exercise Boundaries Trajectories
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, (opt, b_data) in enumerate([("put", bnd_put_data), ("call", bnd_call_data)]):
        ax = axes[idx]
        t_arr = np.asarray(b_data["time_nodes"], dtype=np.float64)
        b_arr = np.asarray(b_data["boundary_values"], dtype=np.float64)
        color = "navy" if opt == "put" else "darkgreen"
        ax.plot(t_arr, b_arr, color=color, linewidth=2, label=f"Front-Fixing Boundary $B_{{{opt[0]}}}(t)$")
        ax.axvline(0.90, color="crimson", linestyle="--", linewidth=1.5, label="Handover $t_h = 0.90$")
        ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.5, label="Midlife $t = 0.50$")
        ax.set_title(f"Baseline Exercise Boundary: {opt.upper()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Calendar Time $t$", fontsize=11)
        ax.set_ylabel("Similarity Boundary $B(t)$", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    f1_png = os.path.join(figures_dir, "fig1_baseline_exercise_boundaries.png")
    f1_pdf = os.path.join(figures_dir, "fig1_baseline_exercise_boundaries.pdf")
    plt.savefig(f1_png)
    plt.savefig(f1_pdf)
    plt.close()
    generated_figures.append({"id": "Figure 1", "png": "fig1_baseline_exercise_boundaries.png", "pdf": "fig1_baseline_exercise_boundaries.pdf", "caption": "Continuous baseline exercise boundaries for American Asian put and call options."})

    # Figure 2: Front-Fixing Spatial Refinement Convergence (M15)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, opt in enumerate(["put", "call"]):
        ax = axes[idx]
        runs = m15_data[opt]["runs"]
        n_vals = [400, 800, 1600]
        prices = [runs[f"N={n}_M=1600"]["near_inception_value"] for n in n_vals]
        bnds = [runs[f"N={n}_M=1600"]["final_boundary"] for n in n_vals]

        color_p = "royalblue" if opt == "put" else "darkgreen"
        color_b = "crimson" if opt == "put" else "darkorange"

        ax.plot(n_vals, prices, "o-", color=color_p, linewidth=2, label=f"Near-Inception $u(1, t_{{\\min}})$")
        ax.set_xlabel("Spatial Grid Nodes $N$", fontsize=11)
        ax.set_ylabel("Option Value $u(1, t_{\\min})$", fontsize=11, color=color_p)
        ax.tick_params(axis="y", labelcolor=color_p)
        ax.set_xticks(n_vals)
        ax.grid(True, linestyle="--", alpha=0.5)

        ax2 = ax.twinx()
        ax2.plot(n_vals, bnds, "s--", color=color_b, linewidth=2, label=f"Boundary $B(t_{{\\min}})$")
        ax2.set_ylabel(f"Exercise Boundary $B(t_{{\\min}})$", fontsize=11, color=color_b)
        ax2.tick_params(axis="y", labelcolor=color_b)

        ax.set_title(f"Spatial Refinement: {opt.upper()} ($M=1600$)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    f2_png = os.path.join(figures_dir, "fig2_frontfix_spatial_refinement.png")
    f2_pdf = os.path.join(figures_dir, "fig2_frontfix_spatial_refinement.pdf")
    plt.savefig(f2_png)
    plt.savefig(f2_pdf)
    plt.close()
    generated_figures.append({"id": "Figure 2", "png": "fig2_frontfix_spatial_refinement.png", "pdf": "fig2_frontfix_spatial_refinement.pdf", "caption": "Option value and exercise boundary convergence under spatial refinement with fixed handover data."})

    # Figure 3: Curvature Residuals (Near-Inception vs Midlife)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, opt in enumerate(["put", "call"]):
        ax = axes[idx]
        runs = m15_data[opt]["runs"]
        n_vals = [400, 800, 1600]
        tmin_curv = [runs[f"N={n}_M=1600"]["tmin_scaled_curv_res"] for n in n_vals]
        mid_curv = [runs[f"N={n}_M=1600"]["midlife_scaled_curv_res"] for n in n_vals]
        ax.plot(n_vals, tmin_curv, "o-", color="purple", linewidth=1.8, label="Endpoint Curvature Res ($t_{\\min} = 10^{-3}T$)")
        ax.plot(n_vals, mid_curv, "s--", color="teal", linewidth=1.5, label="Midlife Curvature Res ($t \\approx 0.5T$)")
        ax.set_title(f"Smooth-Pasting Curvature Residuals: {opt.upper()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Spatial Grid Nodes $N$", fontsize=11)
        ax.set_ylabel("Normalized Curvature Residual", fontsize=11)
        ax.set_xticks(n_vals)
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    f3_png = os.path.join(figures_dir, "fig3_curvature_residuals.png")
    f3_pdf = os.path.join(figures_dir, "fig3_curvature_residuals.pdf")
    plt.savefig(f3_png)
    plt.savefig(f3_pdf)
    plt.close()
    generated_figures.append({"id": "Figure 3", "png": "fig3_curvature_residuals.png", "pdf": "fig3_curvature_residuals.pdf", "caption": "Smooth-pasting curvature residuals comparing near-inception steepening with midlife behavior."})

    # Figure 4: OFAT Parameter Sensitivity Tornado Plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    for idx, opt in enumerate(["put", "call"]):
        ax = axes[idx]
        recs = m17_data["records"][opt]
        b_u1_endpoint = recs["baseline"]["u1_tmin"]
        b_u1_002 = recs["baseline"]["u1_at_tau_002"]

        # Select key financial and numerical variations
        cfg_order = [
            "r_0.00", "r_0.10",
            "sigma_0.20", "sigma_0.40",
            "T_0.5", "T_2.0",
            "th_0.80", "th_0.95",
            "tmin_0.0005", "tmin_0.002"
        ]
        labels = [
            "r = 0.00", "r = 0.10",
            r"$\sigma = 0.20$", r"$\sigma = 0.40$",
            "T = 0.5", "T = 2.0",
            r"$t_h = 0.80$", r"$t_h = 0.95$",
            r"$t_{\min} = 0.0005$ (at $t=0.002$)",
            r"$t_{\min} = 0.002$ (at $t=0.002$)"
        ]
        diffs = []
        for c in cfg_order:
            if c.startswith("tmin_"):
                diffs.append(recs[c]["u1_at_tau_002"] - b_u1_002)
            else:
                diffs.append(recs[c]["u1_tmin"] - b_u1_endpoint)

        y_pos = np.arange(len(cfg_order))
        colors = ["forestgreen" if d >= 0 else "firebrick" for d in diffs]
        ax.barh(y_pos, diffs, align="center", color=colors, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()  # top-down
        ax.axvline(0.0, color="black", linestyle="-", linewidth=1.0)
        ax.set_title(f"OFAT Sensitivity Shifts: {opt.upper()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Difference from Baseline Value", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    f4_png = os.path.join(figures_dir, "fig4_sensitivity_handover_and_model.png")
    f4_pdf = os.path.join(figures_dir, "fig4_sensitivity_handover_and_model.pdf")
    plt.savefig(f4_png)
    plt.savefig(f4_pdf)
    plt.close()
    generated_figures.append({
        "id": "Figure 4",
        "png": "fig4_sensitivity_handover_and_model.png",
        "pdf": "fig4_sensitivity_handover_and_model.pdf",
        "caption": r"One-factor-at-a-time (OFAT) parameter sensitivity shifts relative to baseline. Cutoff configurations ($t_{\min} = 0.0005, 0.002$) are compared at common valuation time $t/T = 0.002$ to isolate continuation differences from calendar-time shifts."
    })

    # Figure 5: European MC vs PDE Convergence
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, opt in enumerate(["put", "call"]):
        ax = axes[idx]
        data = m18_data["options"][opt]
        eur_data = data["european_mc"]
        pde_val = data["european_pde"]["refined"]["price_pde"]

        n_list = [250, 500, 1000, 2000]
        mc_plain = [eur_data[str(n)]["price_plain"] for n in n_list]
        se_plain = [eur_data[str(n)]["se_plain"] for n in n_list]
        mc_cv = [eur_data[str(n)]["price_cv"] for n in n_list]
        se_cv = [eur_data[str(n)]["se_cv"] for n in n_list]

        ax.errorbar(
            n_list, mc_plain, yerr=[1.96 * s for s in se_plain], fmt="o--", color="gray",
            capsize=4, label="Plain MC (100k paths)", alpha=0.7
        )
        ax.errorbar(
            n_list, mc_cv, yerr=[1.96 * s for s in se_cv], fmt="s-", color="navy" if opt == "put" else "darkgreen",
            capsize=4, label="Control Variate MC (100k paths)"
        )
        ax.axhline(pde_val, color="crimson", linestyle=":", linewidth=2, label=f"Refined PDE Benchmark ({pde_val:.5f})")

        ax.set_title(f"European {opt.upper()}: Monte Carlo Convergence vs. PDE", fontsize=12, fontweight="bold")
        ax.set_xlabel("Monitoring Dates per Year ($n$)", fontsize=11)
        ax.set_ylabel("Option Price at $t_0 = 0.001$", fontsize=11)
        ax.set_xscale("log")
        ax.set_xticks(n_list)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    f5_png = os.path.join(figures_dir, "fig5_european_mc_vs_pde_convergence.png")
    f5_pdf = os.path.join(figures_dir, "fig5_european_mc_vs_pde_convergence.pdf")
    plt.savefig(f5_png)
    plt.savefig(f5_pdf)
    plt.close()
    generated_figures.append({"id": "Figure 5", "png": "fig5_european_mc_vs_pde_convergence.png", "pdf": "fig5_european_mc_vs_pde_convergence.pdf", "caption": "European Monte Carlo convergence across monitoring dates n vs. fixed-grid PDE benchmark."})

    # Figure 6: American LSM & Boundary Policy vs Continuous PDE
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    for idx, opt in enumerate(["put", "call"]):
        ax = axes[idx]
        data = m18_data["options"][opt]
        lsm_data = data["american_lsm"]
        bnd_data = data["american_boundary"]
        pde_val = data["american_pde_price"]

        m_list = [50, 100, 200]
        lsm_prices = [lsm_data[str(m)]["price"] for m in m_list]
        lsm_se = [lsm_data[str(m)]["se"] for m in m_list]
        bnd_prices = [bnd_data[str(m)]["price"] for m in m_list]
        bnd_se = [bnd_data[str(m)]["se"] for m in m_list]

        ax.errorbar(
            m_list, lsm_prices, yerr=[1.96 * s for s in lsm_se], fmt="o-", color="purple",
            capsize=4, label="Longstaff-Schwartz (V5, 50k train / 100k price)"
        )
        ax.errorbar(
            m_list, bnd_prices, yerr=[1.96 * s for s in bnd_se], fmt="^-", color="teal",
            capsize=4, label="Computed Boundary Policy (V6, 100k paths)"
        )
        ax.axhline(pde_val, color="crimson", linestyle=":", linewidth=2, label=f"Continuous PDE Price ({pde_val:.5f})")

        ax.set_title(f"American {opt.upper()}: Bermudan Simulation vs. Continuous PDE", fontsize=12, fontweight="bold")
        ax.set_xlabel("Discrete Exercise Dates ($m$)", fontsize=11)
        ax.set_ylabel("Option Price at $t_0 = 0.001$", fontsize=11)
        ax.set_xticks(m_list)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    f6_png = os.path.join(figures_dir, "fig6_american_lsm_and_boundary_vs_pde.png")
    f6_pdf = os.path.join(figures_dir, "fig6_american_lsm_and_boundary_vs_pde.pdf")
    plt.savefig(f6_png)
    plt.savefig(f6_pdf)
    plt.close()
    generated_figures.append({"id": "Figure 6", "png": "fig6_american_lsm_and_boundary_vs_pde.png", "pdf": "fig6_american_lsm_and_boundary_vs_pde.pdf", "caption": "American Bermudan Monte Carlo pricing (LSM and Computed Boundary) demonstrating the lower-bound property."})

    print(f"  Rendered {len(generated_figures)} publication-quality figures in PNG and vector PDF.")

    # -------------------------------------------------------------------------
    # 4. Generate JSON Summary Manifest with Provenance and Hashes
    # -------------------------------------------------------------------------
    print("\n[4/5] Building summary JSON manifest with provenance hashes...")
    
    # Derive audit status from actual checks
    audit_checks = {}
    audit_checks["m15_summary_exists"] = os.path.exists(m15_json_path)
    audit_checks["m16_summary_exists"] = os.path.exists(m16_json_path)
    audit_checks["m17_summary_exists"] = os.path.exists(m17_json_path)
    audit_checks["m18_summary_exists"] = os.path.exists(m18_json_path)
    audit_checks["pde_boundary_put_exists"] = os.path.exists(pde_bnd_put_path)
    audit_checks["pde_boundary_call_exists"] = os.path.exists(pde_bnd_call_path)

    crit_put = m18_data["options"]["put"]["acceptance_criteria"]
    crit_call = m18_data["options"]["call"]["acceptance_criteria"]
    audit_checks["put_crit2_passed"] = bool(crit_put.get("crit2_passed", False))
    audit_checks["call_crit2_passed"] = bool(crit_call.get("crit2_passed", False))
    audit_checks["put_crit3_lsm_passed"] = bool(crit_put.get("crit3_lsm_passed", False))
    audit_checks["call_crit3_lsm_passed"] = bool(crit_call.get("crit3_lsm_passed", False))

    base_put = m17_data["records"]["put"]["baseline"]
    base_call = m17_data["records"]["call"]["baseline"]
    audit_checks["put_baseline_complete"] = bool(base_put.get("is_complete", False)) and bool(base_put.get("transfer_valid", False))
    audit_checks["call_baseline_complete"] = bool(base_call.get("is_complete", False)) and bool(base_call.get("transfer_valid", False))

    pilots_ok = True
    for opt in ["put", "call"]:
        for n_str in ["250", "500", "1000", "2000"]:
            rec = m18_data["options"][opt]["european_mc"][n_str]
            if not rec.get("formula_check_passed", False):
                pilots_ok = False
    audit_checks["all_pilots_formula_check_passed"] = pilots_ok

    audit_passed = all(audit_checks.values())
    derived_status = "VERIFIED_AND_AUDITED" if audit_passed else "AUDIT_FAILED"

    manifest_data = {
        "metadata": {
            "title": "Master Research Consolidation Manifest (Milestone 19)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "project": "Asian Option Research (Milestone 19)",
            "project_root": base_dir,
            "status": derived_status,
            "audit_checks": audit_checks,
        },
        "source_artifacts": {
            "spatial_refinement": {
                "path": os.path.relpath(m15_json_path, base_dir),
                "sha256": compute_sha256(m15_json_path),
            },
            "handover_sensitivity": {
                "path": os.path.relpath(m16_json_path, base_dir),
                "sha256": compute_sha256(m16_json_path),
            },
            "model_sensitivity": {
                "path": os.path.relpath(m17_json_path, base_dir),
                "sha256": compute_sha256(m17_json_path),
            },
            "simulation_validation": {
                "path": os.path.relpath(m18_json_path, base_dir),
                "sha256": compute_sha256(m18_json_path),
            },
            "pde_boundary_put": {
                "path": os.path.relpath(pde_bnd_put_path, base_dir),
                "sha256": compute_sha256(pde_bnd_put_path),
            },
            "pde_boundary_call": {
                "path": os.path.relpath(pde_bnd_call_path, base_dir),
                "sha256": compute_sha256(pde_bnd_call_path),
            },
        },
        "generated_tables": generated_tables,
        "generated_figures": generated_figures,
        "consolidated_benchmarks": {
            "put": {
                "baseline_american_pde_u1_tmin": m17_data["records"]["put"]["baseline"]["u1_tmin"],
                "baseline_american_boundary_B_tmin": m17_data["records"]["put"]["baseline"]["B_tmin"],
                "european_refined_pde_price": m18_data["options"]["put"]["european_pde"]["refined"]["price_pde"],
                "european_cv_mc_price_2000": m18_data["options"]["put"]["european_mc"]["2000"]["price_cv"],
                "american_lsm_price_200": m18_data["options"]["put"]["american_lsm"]["200"]["price"],
                "american_bnd_price_200": m18_data["options"]["put"]["american_boundary"]["200"]["price"],
            },
            "call": {
                "baseline_american_pde_u1_tmin": m17_data["records"]["call"]["baseline"]["u1_tmin"],
                "baseline_american_boundary_B_tmin": m17_data["records"]["call"]["baseline"]["B_tmin"],
                "european_refined_pde_price": m18_data["options"]["call"]["european_pde"]["refined"]["price_pde"],
                "european_cv_mc_price_2000": m18_data["options"]["call"]["european_mc"]["2000"]["price_cv"],
                "american_lsm_price_200": m18_data["options"]["call"]["american_lsm"]["200"]["price"],
                "american_bnd_price_200": m18_data["options"]["call"]["american_boundary"]["200"]["price"],
            },
        },
    }

    manifest_path = os.path.join(final_dir, "final_summary_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"  Saved JSON manifest to: {manifest_path}")

    # Index and Reproduction Guide
    index_md_path = os.path.join(final_dir, "INDEX_AND_REPRODUCTION.md")
    with open(index_md_path, "w", encoding="utf-8") as f:
        f.write("# Milestone 19: Figure & Table Index and Reproduction Guide\n\n")
        f.write("## 1. Machine-Readable Tables (`tables/`)\n\n")
        f.write("| Table ID | File Name | Description |\n")
        f.write("|:---|:---|:---|\n")
        for t in generated_tables:
            f.write(f"| **{t['id']}** | [`{t['file']}`](tables/{t['file']}) | {t['description']} |\n")
        f.write("\n## 2. Publication-Quality Figures (`figures/`)\n\n")
        f.write("| Figure ID | PNG File | Vector PDF | Caption |\n")
        f.write("|:---|:---|:---|:---|\n")
        for fig_info in generated_figures:
            f.write(f"| **{fig_info['id']}** | [`{fig_info['png']}`](figures/{fig_info['png']}) | [`{fig_info['pdf']}`](figures/{fig_info['pdf']}) | {fig_info['caption']} |\n")
        f.write("\n## 3. Reproduction Instructions\n\n")
        f.write("### 3.1 Fast Reproduction & Verification (from Existing Audited Artifacts)\n\n")
        f.write("To verify repository integrity, execute regression tests, and regenerate all summary tables, figures, and research reports:\n\n")
        f.write("```powershell\n")
        f.write("# 1. Activate project environment\n")
        f.write("$env:PYTHONPATH = 'src'\n\n")
        f.write("# 2. Execute full regression test suite (158+ tests)\n")
        f.write(".\\.venv\\Scripts\\python.exe -m pytest tests/\n\n")
        f.write("# 3. Re-run final consolidation and research report generation\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/generate_final_research_report.py\n")
        f.write("```\n\n")
        f.write("### 3.2 Full End-to-End Computational Reproduction (from Scratch)\n\n")
        f.write("To recompute all underlying numerical stages, Monte Carlo simulations, and sensitivity sweeps from initial PDE solvers:\n\n")
        f.write("```powershell\n")
        f.write("$env:PYTHONPATH = 'src'\n\n")
        f.write("# Step 1: Spatial refinement study (Milestone 15)\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/verify_spatial_refinement.py\n\n")
        f.write("# Step 2: Penalty startup and handover sensitivity (Milestone 16)\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/verify_handover_sensitivity.py\n\n")
        f.write("# Step 3: Model and cutoff OFAT parameter sweeps (Milestone 17)\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/verify_model_sensitivity.py\n\n")
        f.write("# Step 4: European & American Monte Carlo validation (Milestones 18/19)\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/verify_simulation_validation.py\n\n")
        f.write("# Step 5: Master report assembly and artifact consolidation\n")
        f.write(".\\.venv\\Scripts\\python.exe studies/generate_final_research_report.py\n")
        f.write("```\n")
    print(f"  Saved Index & Reproduction guide to: {index_md_path}")

    # -------------------------------------------------------------------------
    # 5. Assemble Master Dissertation-Grade Research Report
    # -------------------------------------------------------------------------
    print("\n[5/5] Assembling comprehensive English research report (RESEARCH_REPORT.md)...")
    build_master_research_report(final_dir, manifest_data, m15_data, m16_data, m17_data, m18_data)
    print(f"\nConsolidation complete! Outputs available in: {final_dir}")


def build_master_research_report(
    final_dir: str,
    manifest: Dict[str, Any],
    m15_data: Dict[str, Any],
    m16_data: Dict[str, Any],
    m17_data: Dict[str, Any],
    m18_data: Dict[str, Any],
) -> None:
    """Build the comprehensive, dissertation-grade Markdown research report."""
    report_file = os.path.join(final_dir, "RESEARCH_REPORT.md")
    lines: List[str] = []

    lines.append("# Advanced Front-Fixing Finite Difference Methods for American Floating-Strike Asian Options")
    lines.append("## Numerical Analysis, Boundary Resolution, and Independent Stochastic Validation")
    lines.append("")
    lines.append(f"**Date:** {manifest['metadata']['timestamp']}")
    lines.append(f"**Project Status:** {manifest['metadata']['status']}")
    lines.append("**Document Status:** FINAL COMPREHENSIVE RESEARCH REPORT (Milestone 19)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Executive Abstract")
    lines.append("")
    lines.append(
        "This research presents a rigorous mathematical and computational investigation into the pricing and optimal exercise "
        "boundaries of American floating-strike arithmetic Asian put and call options under the Black–Scholes framework. "
        "Because arithmetic Asian options feature path-dependent running averages, their valuation leads to a two-dimensional "
        "degenerate partial differential equation (PDE) coupled with a free boundary. By applying a similarity reduction "
        "in the similarity variable $\\xi = A/S$, the pricing problem reduces to a one-dimensional parabolic PDE with "
        "time-dependent coefficients that become singular as calendar time $t \\to 0$. To resolve the free boundary without "
        "the numerical diffusion and interface smearing inherent in fixed-grid penalty methods, we implement a hybrid numerical "
        "architecture: near expiry $[t_h, T]$, an active-set penalty start-up resolves the initial boundary formation; on $[t_{\\min}, t_h]$, "
        "a front-fixing transformation maps the time-varying continuation domain onto a fixed unit computational interval $[0, 1]$ "
        "using Landau's transformation for puts ($x = \\xi / B_p(t)$) and a reciprocal coordinate transformation for calls ($y = B_c(t) / \\xi$)."
    )
    lines.append("")
    lines.append(
        "Spatial discretization is performed via a continuous, positive-coefficient finite difference stencil with sign-safe "
        "Peclet condition handling, integrated in time using midpoint Crank–Nicolson ($\\theta = 0.50$) with initial implicit Euler "
        "damping immediately after expiry. The early exercise boundary is solved at each time step via Brent's method enforcing the "
        "algebraic smooth-pasting condition. We conduct comprehensive numerical studies: exact linear PDE benchmarking, spatial grid "
        "refinement ($N \\in \\{400, 800, 1600\\}$ intervals) under fixed handover data, startup sensitivity ($\\rho \\in \\{10^9, 4\\cdot 10^9\\}$), "
        "handover timing ($t_h \\in \\{0.80, 0.90, 0.95\\}$), near-inception cutoffs ($t_{\\min} \\in \\{0.0005, 0.001, 0.002\\}$), "
        "and one-factor-at-a-time (OFAT) financial parameter sensitivities ($r, \\sigma, T$). Finally, the PDE solver is benchmarked "
        "against independent 100,000-path Monte Carlo simulations utilizing matching weighted discrete geometric control variates "
        "(achieving $>99.8\\%$ variance reduction with verified analytical Margrabe expectations) and out-of-sample Longstaff–Schwartz "
        "(LSM) Bermudan pricer evaluations. The results provide empirical evidence consistent with the model and numerical formulations, "
        "subject to the documented discretization, sampling, policy, and boundary-resolution limitations."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 1: Introduction
    lines.append("## 1. Introduction, Research Aims, and Scope")
    lines.append("")
    lines.append("### 1.1 Research Context")
    lines.append(
        "Asian options are derivative contracts whose payoffs depend on the arithmetic average of the underlying asset price over "
        "a specified observation period. Floating-strike Asian options, in particular, replace the fixed strike price with the realized "
        "arithmetic average $A(t)$. In financial markets, arithmetic Asian options are widely used in energy, commodity, and currency "
        "markets due to their inherent resistance to market manipulation near expiry and reduced volatility. However, arithmetic Asian "
        "options lack closed-form analytical solutions under geometric Brownian motion because the sum (or integral) of lognormal "
        "variables is not lognormally distributed. When American early exercise rights are incorporated, the valuation becomes an "
        "optimal stopping problem governed by a variational inequality with a moving free boundary separating the continuation and exercise regions."
    )
    lines.append("")
    lines.append("### 1.2 Research Aim and Core Questions")
    lines.append("The primary aim of this research is to answer the following fundamental question:")
    lines.append(
        "> *Can a hybrid numerical framework combining a fixed-grid penalty start-up near expiry with continuous front-fixing "
        "transformations provide a robust, accurate, and stable solution for the early exercise boundaries and prices of both "
        "American floating-strike arithmetic Asian put and call options?*"
    )
    lines.append("")
    lines.append("To address this question, the research pursues four specific objectives:")
    lines.append("1. **Mathematical Formulation & Reduction:** Derive the reduced 1D parabolic PDE via similarity transformation and establish the governing front-fixing formulations for both put and call options.")
    lines.append("2. **Hybrid Numerical Solver Implementation:** Implement an active-set penalty start-up near expiry to initiate the free boundary, followed by a midpoint Crank–Nicolson front-fixing solver on $[t_{\\min}, t_h]$ using continuous spatial stencils and smooth-pasting root finding.")
    lines.append("3. **Systematic Numerical & Sensitivity Analysis:** Empirically evaluate spatial refinement, near-inception curvature residuals, handover sensitivity, cutoff sensitivity, and financial parameter sweeps using audited one-factor-at-a-time methodology.")
    lines.append("4. **Independent Stochastic Cross-Validation:** Benchmark the PDE solutions against high-precision European Monte Carlo with discrete geometric control variates and out-of-sample Longstaff–Schwartz Bermudan simulation pricer evaluations.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 2: Contract Definitions and Assumptions
    lines.append("## 2. Contract Definitions, Market Model, and Dimensional PDE")
    lines.append("")
    lines.append("### 2.1 Market Model and Asset Dynamics")
    lines.append(
        "Let $(\\Omega, \\mathcal{F}, (\\mathcal{F}_t)_{t \\ge 0}, \\mathbb{Q})$ be a filtered probability space satisfying the usual conditions, "
        "where $\\mathbb{Q}$ denotes the risk-neutral pricing measure. The spot price of the underlying asset $S(t)$ follows geometric Brownian motion:"
    )
    lines.append(r"$$dS(t) = (r - q) S(t) dt + \sigma S(t) dW(t), \quad S(0) = S_0 > 0,$$")
    lines.append(
        "where $r \\ge 0$ is the constant risk-free interest rate, $q \\ge 0$ is the continuous dividend yield (assumed $q = 0$ throughout this study), "
        "$\\sigma > 0$ is the constant volatility, and $W(t)$ is a standard 1D Brownian motion under $\\mathbb{Q}$."
    )
    lines.append("")
    lines.append("### 2.2 Continuous and Discrete Running Averages")
    lines.append(
        "For an option initialized at calendar time $t_0 > 0$, the continuous running arithmetic average $A(t)$ and running integral $I(t)$ are defined by:"
    )
    lines.append(r"$$I(t) = \int_0^t S(u) du = I(t_0) + \int_{t_0}^t S(u) du, \quad A(t) = \frac{I(t)}{t}.$$")
    lines.append(
        "In our standardized valuation contract (Methodology Section 9.2), the valuation time is set to $t_0 = 10^{-3}T = 0.001$, "
        "with initial condition $S(t_0) = A(t_0) = 1.0$ and initial accumulated integral $I(t_0) = t_0 A(t_0) = 0.001$. "
        "The contract maturity is $T = 1.0$."
    )
    lines.append("")
    lines.append("### 2.3 Option Payoffs")
    lines.append("The terminal payoffs at maturity $T$ for floating-strike Asian options are:")
    lines.append(r"- **European / American Asian Put:** $\Psi_p(S_T, A_T) = \max(A_T - S_T, 0) = (A_T - S_T)^+$")
    lines.append(r"- **European / American Asian Call:** $\Psi_c(S_T, A_T) = \max(S_T - A_T, 0) = (S_T - A_T)^+$")
    lines.append("")
    lines.append("### 2.4 Dimensional Black–Scholes PDE")
    lines.append(
        "By standard dynamic hedging arguments, the dimensional value function $V(S, I, t)$ satisfies the 2D degenerate Black–Scholes PDE in the continuation region:"
    )
    lines.append(r"$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} + S \frac{\partial V}{\partial I} - r V = 0.$$")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 3: Similarity Reduction and Front-Fixing
    lines.append("## 3. Mathematical Formulation: Similarity Reduction & Front-Fixing")
    lines.append("")
    lines.append("### 3.1 Similarity Reduction")
    lines.append(
        "Because the payoff and boundary conditions are linearly homogeneous in $(S, I)$, the problem admits a similarity reduction. "
        "Define the dimensionless similarity variable $\\xi$ and normalized price function $u(\\xi, t)$ by:"
    )
    lines.append(r"$$\xi = \frac{A}{S} = \frac{I}{t S}, \quad V(S, I, t) = S \cdot u(\xi, t).$$")
    lines.append("Substituting $V(S, I, t) = S u(\\xi, t)$ into the 2D PDE yields the 1D parabolic continuation equation:")
    lines.append(r"$$\frac{\partial u}{\partial t} + \mathcal{L} u = 0, \quad \mathcal{L} u = a(\xi) \frac{\partial^2 u}{\partial \xi^2} + b(\xi, t) \frac{\partial u}{\partial \xi},$$")
    lines.append("where the diffusion and drift coefficients are:")
    lines.append(r"$$a(\xi) = \frac{1}{2}\sigma^2 \xi^2, \quad b(\xi, t) = \frac{1 - \xi}{t} - r \xi.$$")
    lines.append("")
    lines.append("### 3.2 American Free-Boundary Obstacle Problem")
    lines.append("The American floating-strike option is governed by the obstacle problem:")
    lines.append(r"- **Put Obstacle:** $u(\xi, t) \ge (\xi - 1)^+$, with early exercise optimal when $\xi \ge B_p(t)$. Continuation region: $\xi \in (0, B_p(t))$.")
    lines.append(r"- **Call Obstacle:** $u(\xi, t) \ge (1 - \xi)^+$, with early exercise optimal when $\xi \le B_c(t)$. Continuation region: $\xi \in (B_c(t), \infty)$.")
    lines.append("At the free boundary $B(t)$, the solution satisfies value-matching and smooth-pasting:")
    lines.append(r"- **Put Smooth-Pasting:** $u(B_p(t), t) = B_p(t) - 1, \quad \frac{\partial u}{\partial \xi}(B_p(t), t) = 1.$")
    lines.append(r"- **Call Smooth-Pasting:** $u(B_c(t), t) = 1 - B_c(t), \quad \frac{\partial u}{\partial \xi}(B_c(t), t) = -1.$")
    lines.append("")
    lines.append("### 3.3 Front-Fixing Transformations")
    lines.append(
        "To map the time-dependent continuation domains onto the fixed unit computational domain $[0, 1]$, option-specific transformations "
        "are deployed (Derivation 3, `docs/derivations/03_front_fixing_transformations.md`):"
    )
    lines.append("")
    lines.append(
        "1. **Put Landau Transformation ($x = \\xi / B_p(t) \\in [0, 1]$, $w(x, t) = u(\\xi, t)$):**\n"
        "   The continuation region $\\xi \\in (0, B_p(t))$ maps bijectively onto $x \\in (0, 1)$. Applying the chain rule at fixed $\\xi$ yields "
        "$\\partial x / \\partial t = -x B_p'(t)/B_p(t)$, giving the transformed PDE:\n"
        "   $$\\frac{\\partial w}{\\partial t} + \\frac{1}{2}\\sigma^2 x^2 \\frac{\\partial^2 w}{\\partial x^2} + c_p(x, t) \\frac{\\partial w}{\\partial x} = 0,$$\n"
        "   with convection coefficient:\n"
        "   $$c_p(x, t) = \\frac{1}{t B_p(t)} - x\\left[ \\frac{1}{t} + r + \\frac{B_p'(t)}{B_p(t)} \\right].$$\n"
        "   - **Value-Matching ($x = 1$):** $w(1, t) = B_p(t) - 1$.\n"
        "   - **Smooth-Pasting ($x = 1$):** $u_\\xi(B_p, t) = 1 \\iff \\frac{1}{B_p} w_x(1, t) = 1 \\iff w_x(1, t) = B_p(t)$.\n"
        "   - **Lower Endpoint ($x = 0$):** Here diffusion vanishes ($a(0) = 0$) and convection is strictly positive ($c_p(0, t) = 1/(t B_p) > 0$). "
        "In backward calendar time $\\tau = T - t$, the transport characteristic velocity is $V(0, t) = -c_p(0, t) < 0$, carrying information out of $[0, 1]$. "
        "Under Fichera's classification of degenerate parabolic equations, $x = 0$ is an outflow boundary; no Dirichlet condition is prescribed. "
        "The degenerate PDE row $w_t + c_p(0, t) w_x = 0$ is solved via forward one-sided upwinding."
    )
    lines.append("")
    lines.append(
        "2. **Call Reciprocal Transformation ($y = B_c(t) / \\xi \\in [0, 1]$, $v(y, t) = u(\\xi, t)$):**\n"
        "   The unbounded continuation region $\\xi \\in (B_c(t), \\infty)$ maps onto $y \\in (0, 1)$, with $\\xi \\to \\infty$ corresponding to $y = 0$ "
        "and the free boundary mapped to $y = 1$. Because $B_c(t)$ appears in the numerator, $\\partial y / \\partial t = y B_c'(t)/B_c(t)$. "
        "Transforming the spatial derivatives introduces an extra convection contribution from diffusion curvature ($\\sigma^2 y v_y$), yielding:\n"
        "   $$\\frac{\\partial v}{\\partial t} + \\frac{1}{2}\\sigma^2 y^2 \\frac{\\partial^2 v}{\\partial y^2} + c_c(y, t) \\frac{\\partial v}{\\partial y} = 0,$$\n"
        "   with convection coefficient:\n"
        "   $$c_c(y, t) = (\\sigma^2 + r)y + \\frac{y - y^2/B_c(t)}{t} + y \\frac{B_c'(t)}{B_c(t)}.$$\n"
        "   - **Value-Matching ($y = 1$):** $v(1, t) = 1 - B_c(t)$.\n"
        "   - **Smooth-Pasting ($y = 1$):** $u_\\xi(B_c, t) = -1 \\iff -\\frac{1^2}{B_c} v_y(1, t) = -1 \\iff v_y(1, t) = B_c(t)$. "
        "This symmetric algebraic form ($v_y(1, t) = B_c(t)$ and $w_x(1, t) = B_p(t)$) enables a unified root-finding interface.\n"
        "   - **Lower Endpoint ($y = 0$, $\\xi \\to \\infty$):** Far out-of-the-money options satisfy $\\lim_{\\xi \\to \\infty} u(\\xi, t) = 0$. "
        "Therefore, an exact Dirichlet condition $v(0, t) = 0$ is imposed for all $t \\in (0, T]$."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 4: Numerical Methodology
    lines.append("## 4. Numerical Methodology & Implementation Architecture")
    lines.append("")
    lines.append("### 4.1 Hybrid Solver Architecture and Boundary Initiation")
    lines.append(
        "At maturity $t = T$, the theoretical free boundaries approach known terminal limits:\n"
        "$$B_p(T^-) = 1.0, \\quad B_c(T^-) = \\frac{1}{1 + rT},$$\n"
        "with the call boundary limiting to $1.0$ when $r = 0$. Near expiry, front-fixing root searches become numerically stiff. "
        "We deploy a hybrid architecture:\n"
        "- **Phase 1: Penalty Start-up on $[t_h, T]$:** A fine fixed-grid penalty solver marches backward on a uniform nominal time grid "
        "from $T$ to $t_h = 0.90T$, applying bounded adaptive halving when active-set convergence or step requirements dictate. "
        "The penalized PDE is solved in backward calendar time $\\tau = T - t$:\n"
        "$$\\partial_\\tau u = \\mathcal{L} u + \\rho (\\psi - u)^+, \\quad \\text{i.e., } u_t + \\mathcal{L} u + \\rho (g - u)^+ = 0,$$\n"
        "where $\\psi(\\xi)$ is the obstacle payoff and $\\rho = 4\\cdot 10^9$. The free boundary $B(t_h)$ is extracted using discrete obstacle "
        "violation estimators $E_1, E_2, E_3$ subject to an $E_3$ discrete resolution ratio screen ($\\text{resolution\\_ratio} \\ge 100$).\n"
        "- **Phase 2: Clamped Cubic-Spline Transfer:** The physical continuation profile $u(\\xi, t_h)$ and extracted boundary $B_0$ are "
        "transferred to the front-fixing grid using SciPy's `CubicSpline` clamped with exact derivative boundary conditions ($u_\\xi(B_0) = 1.0$ for put, "
        "$-1.0$ for call). Comprehensive acceptance checks verify obstacle satisfaction, non-negativity, slope bounds, and convexity; if checks fail, "
        "a screened PCHIP fallback is deployed. Cubic interpolation is thus not assumed to preserve shape automatically.\n"
        "- **Phase 3: Front-Fixing March on $[t_{\\min}, t_h]$:** The solver integrates backward from $t_h$ to $t_{\\min} = 10^{-3}T$, "
        "solving for $B(t_k)$ at each time level via Brent's method enforcing the discrete smooth-pasting residual $|R(B_{\\text{trial}})| \\le 10^{-10}$."
    )
    lines.append("")
    lines.append("### 4.2 Time Stepping & Spatial Discretization Stencil")
    lines.append(
        "- **Midpoint Crank–Nicolson ($\\theta = 0.50$):** Provides formal second-order temporal accuracy and linear A-stability. "
        "The first two full nominal intervals immediately after expiry utilize implicit Euler ($\\theta = 1.0$) for Rannacher damping of nonsmooth payoff gradients. "
        "No artificial Euler restart is applied at handover $t_h$.\n"
        "- **Continuous Positive-Coefficient Spatial Scheme:** Spatial derivatives are discretized using the sign-safe formulation:\n"
        "$$s = \\max\\left( \\frac{a_i}{h^2} - \\frac{|c_i|}{2h}, 0 \\right),$$\n"
        "$$k_{\\text{minus}} = s + \\frac{\\max(-c_i, 0)}{h}, \\quad k_{\\text{plus}} = s + \\frac{\\max(c_i, 0)}{h}, \\quad k_{\\text{zero}} = -(k_{\\text{minus}} + k_{\\text{plus}}).$$\n"
        "The effective numerical diffusion is $a_{\\text{eff}} = \\max(a_i, |c_i|h/2)$. Where the mesh Peclet condition $|c_i|h > 2a_i$ is violated, "
        "added numerical diffusion $\\Delta a = |c_i|h/2 - a_i > 0$ guarantees that the spatial operator is an M-matrix generator with non-negative off-diagonals. "
        "We distinguish formal Crank–Nicolson accuracy and linear A-stability from demonstrated accuracy, positivity, and stability of the complete nonlinear free-boundary algorithm."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 5: Verification & Results
    lines.append("## 5. Numerical Results, Refinement Studies & Sensitivity Analyses")
    lines.append("")
    lines.append("### 5.1 Baseline Option Values and Exercise Boundaries")
    lines.append(
        "Table 1 summarizes baseline outcomes for American put and call options under standard parameters "
        "($r = 0.05, \\sigma = 0.30, T = 1.0, t_h = 0.90, t_{\\min} = 0.001, \\rho = 4\\cdot 10^9, N = 1600\\text{ intervals (1601 nodes)}, M = 3200$):"
    )
    lines.append("")
    lines.append("| Quantity | American Put | American Call | Physical Interpretation |")
    lines.append("|:---|---:|---:|:---|")
    put_b = m17_data["records"]["put"]["baseline"]
    call_b = m17_data["records"]["call"]["baseline"]
    lines.append(f"| Handover Boundary $B_0$ ($t = 0.90$) | **{put_b['B_0']:.8f}** | **{call_b['B_0']:.8f}** | Boundary location extracted from penalty startup |")
    lines.append(f"| Midlife Boundary $B(0.5T)$ | **{put_b['B_midlife']:.8f}** | **{call_b['B_midlife']:.8f}** | Exercise boundary at midlife $\\tau = 0.50$ |")
    lines.append(f"| Endpoint Boundary $B(t_{{\\min}})$ | **{put_b['B_tmin']:.8f}** | **{call_b['B_tmin']:.8f}** | Exercise boundary near inception |")
    lines.append(f"| Midlife Price $u(1, 0.5T)$ | **{put_b['u1_midlife']:.8f}** | **{call_b['u1_midlife']:.8f}** | Normalized option value at at-the-money $\\xi = 1$ |")
    lines.append(f"| Near-Inception Value $u(1, t_{{\\min}})$ | **{put_b['u1_tmin']:.8f}** | **{call_b['u1_tmin']:.8f}** | Normalized near-inception value (cutoff $t = 10^{{-3}}$) |")
    lines.append(f"| Endpoint Curvature Residual | **{put_b['tmin_scaled_curv_res']:.8f}** | **{call_b['tmin_scaled_curv_res']:.8f}** | Relative curvature residual $|\\kappa_{{\\text{{disc}}}} - \\kappa_{{\\text{{theo}}}}| / |\\kappa_{{\\text{{theo}}}}|$ |")
    lines.append("")
    lines.append("> [!IMPORTANT]")
    lines.append("> The value $u(1, t_{\\min})$ is strictly a **near-inception normalized value** evaluated at $t_{\\min} = 10^{-3}T$; "
                 "it must NOT be described as an exact continuum price at $t = 0$, where the similarity transformation is singular.")
    lines.append("")
    lines.append("### 5.2 Front-Fixing Spatial Refinement with Fixed Handover Data (Table 2)")
    lines.append(
        "Holding the handover data and penalty startup strictly fixed, spatial resolution was refined across $N \\in \\{400, 800, 1600\\}$ intervals "
        "(with $N+1$ nodes) under nominal $M = 1600$ time steps. Monotonic successive differences are observed:"
    )
    lines.append("")
    lines.append("| Option | $N$ Intervals | Nodes ($N+1$) | Near-Inception $u(1, t_{\\min})$ | Endpoint Boundary $B(t_{\\min})$ | Successive Price Diff | Apparent Order | Endpoint Curvature Res |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for opt in ["put", "call"]:
        r400 = m15_data[opt]["runs"]["N=400_M=1600"]
        r800 = m15_data[opt]["runs"]["N=800_M=1600"]
        r1600 = m15_data[opt]["runs"]["N=1600_M=1600"]
        d1 = abs(r800["near_inception_value"] - r400["near_inception_value"])
        d2 = abs(r1600["near_inception_value"] - r800["near_inception_value"])
        order = math.log(d1 / d2) / math.log(2.0) if d2 > 0 else float("nan")
        lines.append(f"| **{opt.upper()}** | 400 | 401 | {r400['near_inception_value']:.8f} | {r400['final_boundary']:.8f} | — | — | {r400['tmin_scaled_curv_res']:.4f} |")
        lines.append(f"| **{opt.upper()}** | 800 | 801 | {r800['near_inception_value']:.8f} | {r800['final_boundary']:.8f} | {d1:.4e} | — | {r800['tmin_scaled_curv_res']:.4f} |")
        lines.append(f"| **{opt.upper()}** | 1600 | 1601 | {r1600['near_inception_value']:.8f} | {r1600['final_boundary']:.8f} | {d2:.4e} | **{order:.2f}** | {r1600['tmin_scaled_curv_res']:.4f} |")
    lines.append("")
    lines.append(
        "A coarser grid test at $N = 200$ for the call failed to satisfy boundary resolution constraints, establishing $N = 400$ intervals "
        "as the operational minimum among the tested baseline configurations, rather than a universal minimum. "
        "Diagnostic analysis reveals that temporal changes (evaluated via time refinement to $M = 3200$) constitute approximately $21.1\\%$ "
        "of the spatial change for the finest call grid. Thus, measured spatial changes represent observed numerical indicators rather than "
        "uncoupled continuum error bounds."
    )
    lines.append("")
    lines.append("### 5.3 One-Factor-at-a-Time (OFAT) Sensitivity Studies (Tables 3 & 4)")
    put_rec = m17_data["records"]["put"]
    call_rec = m17_data["records"]["call"]
    put_b = put_rec["baseline"]["u1_tmin"]
    put_s20 = put_rec["sigma_0.20"]["u1_tmin"]
    put_s40 = put_rec["sigma_0.40"]["u1_tmin"]
    put_d20 = put_s20 - put_b
    put_d40 = put_s40 - put_b
    put_span = put_s40 - put_s20

    call_b = call_rec["baseline"]["u1_tmin"]
    call_s20 = call_rec["sigma_0.20"]["u1_tmin"]
    call_s40 = call_rec["sigma_0.40"]["u1_tmin"]
    call_d20 = call_s20 - call_b
    call_d40 = call_s40 - call_b
    call_span = call_s40 - call_s20

    lines.append(
        "Figure 4 illustrates signed sensitivity shifts relative to baseline across 11 configurations per option. "
        "Key empirical observations include:\n"
        "- **Startup Discretization ($B \\to C$):** Refining startup resolution from $d\\xi = 0.0025, M_p = 800$ to $d\\xi = 0.00125, M_p = 1600$ "
        "produces observed endpoint price shifts of approximately $5.244\\times 10^{-7}$ for the put and $5.774\\times 10^{-7}$ for the call.\n"
        "- **Handover Timing ($t_h$):** Shifts between $t_h = 0.80$ and $t_h = 0.95$ produce small variations: each put deviation from baseline is below "
        "$2\\times 10^{-8}$ ($-1.72\\times 10^{-8}$ for $t_h = 0.80$, $+1.80\\times 10^{-8}$ for $t_h = 0.95$), while the full span is approximately $3.5201\\times 10^{-8}$.\n"
        "- **Cutoff Sensitivity ($t_{\\min}$):** When compared at the common valuation time $t/T = 0.002$, solution trajectories for $t_{\\min} \\in \\{0.0005, 0.001, 0.002\\}$ "
        "agree within $10^{-11}$ ($-3.50\\times 10^{-12}$ for $t_{\\min}=0.0005$ put, $+6.73\\times 10^{-12}$ for $t_{\\min}=0.002$ put; $-6.52\\times 10^{-13}$ and $+2.03\\times 10^{-13}$ for call). "
        "Comparing each run's own endpoint $u(1, t_{\\min})$ reflects evaluation at different calendar times, not numerical divergence.\n"
        f"- **Financial Parameters ($r, \\sigma, T$):** Higher interest rates ($r = 0.10$ vs baseline $r = 0.05$) decrease put values ($-0.00856$) and increase call values ($+0.00980$). "
        f"Relative to the $\\sigma = 0.30$ baseline, increasing volatility to $\\sigma = 0.40$ changes the normalized value by +{put_d40:.10f} for the put and +{call_d40:.10f} for the call "
        f"(decreasing to $\\sigma = 0.20$ changes values by {put_d20:.10f} for the put and {call_d20:.10f} for the call; "
        f"the full $\\sigma = 0.20 \\to 0.40$ spans are +{put_span:.10f} for the put and +{call_span:.10f} for the call). "
        "Longer maturities expand optionality."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 6: Simulation Validation
    lines.append("## 6. Independent Stochastic Simulation Validation")
    lines.append("")
    lines.append("### 6.1 European Monte Carlo Benchmark with Geometric Control Variate (Table 5)")
    lines.append(
        "To establish independent validation, European floating-strike Asian options were priced on $[t_0, T]$ using 100,000 Monte Carlo paths "
        "paired with a matching discrete geometric-average control variate. Exact moments and expectations were derived via Margrabe's (1978) formula:\n"
        "- All 8 independent 10,000-path pilot checks ($n \\in \\{250, 500, 1000, 2000\\}$) passed analytical formula checks ($|z| \\le 1.96$).\n"
        "- Variance reduction exceeded **99.8%**, reducing standard errors to $\\sim 10^{-5}$."
    )
    lines.append("")
    lines.append("### 6.2 European Fixed-Grid PDE Benchmark (Audited Linear Asymptote)")
    lines.append(
        "The European PDE was solved using the mathematically verified linear far-field asymptote:\n"
        "$$u(\\xi, t) \\sim \\alpha(t)\\xi + \\beta(t) - 1.0, \\quad \\alpha(t) = \\frac{t}{T}e^{-r(T-t)}, \\quad \\beta(t) = \\frac{1 - e^{-r(T-t)}}{rT}.$$\n"
        "Observed price differences between PDE benchmarks on $\\xi_{\\max} = 6.0, 9.0, 12.0$ at the evaluation point $\\xi = 1.0$ are below $2\\times 10^{-16}$, "
        "reported as observed changes rather than certified truncation bounds."
    )
    lines.append("")
    lines.append("### 6.3 American Bermudan Simulation & Lower-Bound Property (Table 6)")
    lines.append(
        "American options were evaluated on 100,000 pricing paths under two independent exercise policies across $m \\in \\{50, 100, 200\\}$:\n"
        "1. **Out-of-Sample Longstaff–Schwartz (LSM):** Policies trained on 50,000 paths with degree-4 polynomial regressions.\n"
        "2. **Computed-Boundary Policy:** Early exercise triggered when $\\xi$ crosses the interpolated PDE boundary $B(t)$.\n"
        "Because front-fixing boundary data ends at $t_h = 0.90T$, the computed-boundary policy skipped early exercise for $t > 0.90T$.\n\n"
        "**Interpretation of Lower Bounds:** A frozen exercise policy evaluated by simulation yields a lower comparator for the true optimal Bermudan "
        "value, while the continuous American PDE price represents continuous optimal exercise. Point estimates lie below the continuous PDE price, "
        "but sampling uncertainty must be accounted for. The $95\\%$ confidence interval halfwidths ($1.96 \\times \\text{SE}$) for $m = 200$ are:\n"
        "- **Put LSM:** $0.089860 \\pm 0.000424$ ($95\\%$ CI: $[0.089436, 0.090283]$, gap to PDE $+0.000766$).\n"
        "- **Put Boundary:** $0.089028 \\pm 0.000450$ ($95\\%$ CI: $[0.088578, 0.089477]$, gap to PDE $+0.001598$).\n"
        "- **Call LSM:** $0.106365 \\pm 0.000625$ ($95\\%$ CI: $[0.105741, 0.106990]$, gap to PDE $+0.000223$).\n"
        "- **Call Boundary:** $0.105551 \\pm 0.000679$ ($95\\%$ CI: $[0.104872, 0.106230]$, gap to PDE $+0.001038$).\n\n"
        "Notably, for the call LSM, the upper confidence limit ($0.106990$) slightly exceeds the continuous PDE price ($0.106588$), demonstrating that "
        "a point estimate below the PDE does not establish that the entire confidence interval lies strictly below it."
    )
    lines.append("")
    lines.append("### 6.4 Methodology Section 9.3 Acceptance Criteria Evaluation (Table 7)")
    lines.append(
        "Using pure observed numerical diagnostics without unsupported error allowances:\n"
        "- **Criterion 2 (European Stochastic Consistency):**\n"
        "  - Put: $|V_{\\text{PDE}} - V_{\\text{MC}}| = 1.1645\\times 10^{-5} \\le 3.9745\\times 10^{-5}$ diagnostic threshold $\\implies$ **Consistent within reported sampling and discretization diagnostics**.\n"
        "  - Call: $|V_{\\text{PDE}} - V_{\\text{MC}}| = 1.2133\\times 10^{-5} \\le 5.4404\\times 10^{-5}$ diagnostic threshold $\\implies$ **Consistent within reported sampling and discretization diagnostics**.\n"
        "- **Criterion 3 (American Lower-Bound Verification):**\n"
        "  - LSM ($m=200$): Put gap $+0.000766$, Call gap $+0.000223$ $\\implies$ **Consistent with theoretical lower-bound property**.\n"
        "  - Computed Boundary ($m=200$): Put gap $+0.001598$, Call gap $+0.001038$ $\\implies$ **Partial validation: early exercise restricted at $t > 0.90T$ due to front-fixing boundary domain**."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 7: Discussion and Limitations
    lines.append("## 7. Scientific Discussion & Methodological Limitations")
    lines.append("")
    lines.append(
        "1. **Near-Inception Singularity ($t \\to 0$):**\n"
        "   The drift coefficient $b(\\xi, t) = (1 - \\xi)/t - r\\xi$ exhibits a physical $1/t$ singularity at inception $t = 0$. "
        "   While boundary smoothness is treated as a modeling assumption, the $1/t$ coefficient singularity does not itself prove that the financial price diverges "
        "   or that every possible inception treatment is impossible. The solver terminates at $t_{\\min} = 10^{-3}T$, producing a valid near-inception normalized price "
        "   $u(1, t_{\\min})$ rather than an exact $t=0$ value.\n"
        "2. **Curvature Residuals & Free-Boundary Singularities:**\n"
        "   While the free boundary is continuous and smooth for $t \\in (t_{\\min}, t_h)$, the relative curvature residual "
        "$|\\kappa_{\\text{disc}} - \\kappa_{\\text{theo}}| / |\\kappa_{\\text{theo}}|$ increases substantially near $t_{\\min}$ (reaching $0.2041$ for put and "
        "$0.2876$ for call), reflecting steepening of the option price profile near $\\xi = 1$.\n"
        "3. **Conditionality of Spatial Refinement:**\n"
        "   Spatial refinement was evaluated holding the penalty startup and handover boundary $B_0$ fixed. While this isolated the spatial truncation "
        "   error of the front-fixing grid, it inherited any fixed startup bias from the penalty phase.\n"
        "4. **Simulation Uncertainty Separation:**\n"
        "   Monitoring runs at different $n$ used independent random streams, mixing sampling noise with averaging discretization. "
        "   Furthermore, out-of-sample LSM confidence intervals measure sampling error conditional on the trained policy; they do not quantify "
        "   regression basis approximation error."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Chapter 8: Conclusion
    lines.append("## 8. Conclusion and Future Research")
    lines.append("")
    lines.append(
        "This project has implemented and analyzed a hybrid finite difference solver combining penalty start-up with front-fixing "
        "transformations for American floating-strike arithmetic Asian options. By unifying penalty startup near expiry, Landau and reciprocal coordinate "
        "transformations, continuous positive-coefficient spatial stencils, and midpoint Crank–Nicolson time integration, the solver achieves "
        "consistent numerical results and adheres to theoretical free-boundary properties. "
        "The results provide empirical evidence consistent with the model and numerical formulations, subject to the documented discretization, sampling, policy, and boundary-resolution limitations. "
        "The continuous PDE solutions serve as upper comparators for the evaluated Bermudan exercise policies and agree with European benchmarks within reported discretization and sampling diagnostics "
        "($1.16\\times 10^{-5}$ for put, $1.21\\times 10^{-5}$ for call). "
        "Future work should address non-polynomial basis functions for high-dimensional regression and adaptive local mesh refinement near inception."
    )
    lines.append("")
    lines.append("---")
    lines.append("*Report programmatically generated and audited by `studies/generate_final_research_report.py`.*")

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Master research report written to: {report_file}")


if __name__ == "__main__":
    generate_final_consolidation()
