# Milestone 19: Figure & Table Index and Reproduction Guide

## 1. Machine-Readable Tables (`tables/`)

| Table ID | File Name | Description |
|:---|:---|:---|
| **Table 1** | [`table1_baseline_frontfixing_summary.csv`](tables/table1_baseline_frontfixing_summary.csv) | Baseline front-fixing solver configuration and results. |
| **Table 2 (PUT)** | [`table2_spatial_refinement_put.csv`](tables/table2_spatial_refinement_put.csv) | Front-fixing spatial refinement study for PUT with fixed handover data. |
| **Table 2 (CALL)** | [`table2_spatial_refinement_call.csv`](tables/table2_spatial_refinement_call.csv) | Front-fixing spatial refinement study for CALL with fixed handover data. |
| **Table 3 (PUT)** | [`table3_startup_sensitivity_put.csv`](tables/table3_startup_sensitivity_put.csv) | Penalty startup and handover sensitivity (Cases A, B, C) for PUT. |
| **Table 3 (CALL)** | [`table3_startup_sensitivity_call.csv`](tables/table3_startup_sensitivity_call.csv) | Penalty startup and handover sensitivity (Cases A, B, C) for CALL. |
| **Table 4 (PUT)** | [`table4_model_sensitivity_put.csv`](tables/table4_model_sensitivity_put.csv) | One-factor-at-a-time (OFAT) sensitivity study across 11 configurations for PUT. |
| **Table 4 (CALL)** | [`table4_model_sensitivity_call.csv`](tables/table4_model_sensitivity_call.csv) | One-factor-at-a-time (OFAT) sensitivity study across 11 configurations for CALL. |
| **Table 5** | [`table5_european_simulation_validation.csv`](tables/table5_european_simulation_validation.csv) | European Monte Carlo pricing and complete geometric-control pilot statistics. |
| **Table 6** | [`table6_american_simulation_validation.csv`](tables/table6_american_simulation_validation.csv) | American Bermudan Monte Carlo pricing (LSM and Computed Boundary). |
| **Table 7** | [`table7_acceptance_criteria_evaluation.csv`](tables/table7_acceptance_criteria_evaluation.csv) | Section 9.3 Acceptance Criteria evaluation using pure observed numerical diagnostics. |

## 2. Publication-Quality Figures (`figures/`)

| Figure ID | PNG File | Vector PDF | Caption |
|:---|:---|:---|:---|
| **Figure 1** | [`fig1_baseline_exercise_boundaries.png`](figures/fig1_baseline_exercise_boundaries.png) | [`fig1_baseline_exercise_boundaries.pdf`](figures/fig1_baseline_exercise_boundaries.pdf) | Continuous baseline exercise boundaries for American Asian put and call options. |
| **Figure 2** | [`fig2_frontfix_spatial_refinement.png`](figures/fig2_frontfix_spatial_refinement.png) | [`fig2_frontfix_spatial_refinement.pdf`](figures/fig2_frontfix_spatial_refinement.pdf) | Option value and exercise boundary convergence under spatial refinement with fixed handover data. |
| **Figure 3** | [`fig3_curvature_residuals.png`](figures/fig3_curvature_residuals.png) | [`fig3_curvature_residuals.pdf`](figures/fig3_curvature_residuals.pdf) | Smooth-pasting curvature residuals comparing near-inception steepening with midlife behavior. |
| **Figure 4** | [`fig4_sensitivity_handover_and_model.png`](figures/fig4_sensitivity_handover_and_model.png) | [`fig4_sensitivity_handover_and_model.pdf`](figures/fig4_sensitivity_handover_and_model.pdf) | One-factor-at-a-time (OFAT) parameter sensitivity shifts relative to baseline. Cutoff configurations ($t_{\min} = 0.0005, 0.002$) are compared at common valuation time $t/T = 0.002$ to isolate continuation differences from calendar-time shifts. |
| **Figure 5** | [`fig5_european_mc_vs_pde_convergence.png`](figures/fig5_european_mc_vs_pde_convergence.png) | [`fig5_european_mc_vs_pde_convergence.pdf`](figures/fig5_european_mc_vs_pde_convergence.pdf) | European Monte Carlo convergence across monitoring dates n vs. fixed-grid PDE benchmark. |
| **Figure 6** | [`fig6_american_lsm_and_boundary_vs_pde.png`](figures/fig6_american_lsm_and_boundary_vs_pde.png) | [`fig6_american_lsm_and_boundary_vs_pde.pdf`](figures/fig6_american_lsm_and_boundary_vs_pde.pdf) | American Bermudan Monte Carlo pricing (LSM and Computed Boundary) demonstrating the lower-bound property. |

## 3. Reproduction Instructions

### 3.1 Fast Reproduction & Verification (from Existing Audited Artifacts)

To verify repository integrity, execute regression tests, and regenerate all summary tables, figures, and research reports:

```powershell
# 1. Activate project environment
$env:PYTHONPATH = 'src'

# 2. Execute full regression test suite (158+ tests)
.\.venv\Scripts\python.exe -m pytest tests/

# 3. Re-run final consolidation and research report generation
.\.venv\Scripts\python.exe studies/generate_final_research_report.py
```

### 3.2 Full End-to-End Computational Reproduction (from Scratch)

To recompute all underlying numerical stages, Monte Carlo simulations, and sensitivity sweeps from initial PDE solvers:

```powershell
$env:PYTHONPATH = 'src'

# Step 1: Spatial refinement study (Milestone 15)
.\.venv\Scripts\python.exe studies/verify_spatial_refinement.py

# Step 2: Penalty startup and handover sensitivity (Milestone 16)
.\.venv\Scripts\python.exe studies/verify_handover_sensitivity.py

# Step 3: Model and cutoff OFAT parameter sweeps (Milestone 17)
.\.venv\Scripts\python.exe studies/verify_model_sensitivity.py

# Step 4: European & American Monte Carlo validation (Milestones 18/19)
.\.venv\Scripts\python.exe studies/verify_simulation_validation.py

# Step 5: Master report assembly and artifact consolidation
.\.venv\Scripts\python.exe studies/generate_final_research_report.py
```
