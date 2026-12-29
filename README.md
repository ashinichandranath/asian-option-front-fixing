# Advanced Front-Fixing Finite Difference Methods for American Floating-Strike Asian Options

Python numerical framework for pricing **American floating-strike arithmetic Asian put and call options** and tracking their moving early-exercise boundaries using a **hybrid penalty start-up + front-fixing finite difference method**, verified with symbolic derivations, automated tests, and independent Monte Carlo / Longstaff–Schwartz benchmarks.

![Baseline Early-Exercise Boundaries](results/final_report/figures/fig1_baseline_exercise_boundaries.png)

## Method Overview

```mermaid
flowchart LR
    A["2D Black-Scholes PDE<br/>(S, A, t)"] --> B["Similarity Reduction<br/>xi = A / S"]
    B --> C["Penalty Start-Up<br/>[0.90T, T]"]
    C --> D["Front-Fixing Transformation<br/>x = xi / B_p(t), y = B_c(t) / xi"]
    D --> E["Midpoint Crank-Nicolson<br/>+ Brent Smooth-Pasting"]
    E --> F["Validation<br/>MC (CV) & LSM"]
```

- **Similarity reduction (`xi = A/S`)**: Reduces the path-dependent 2D degenerate PDE to a 1D parabolic free-boundary PDE.
- **Hybrid boundary resolution**: Uses an active-set penalty start-up near expiry (`[0.90T, T]`) to form the initial boundary, then hands over to a continuous positive-coefficient finite difference front-fixing solver on `[0.001T, 0.90T]`.
- **Root-finding**: Solves the discrete smooth-pasting residual at each time step using Brent's method (with bisection fallback).
- **Independent validation**: Cross-checks European prices against **100,000-path Monte Carlo** with discrete geometric control variates (>99.8% variance reduction) and benchmarks American values against out-of-sample **Longstaff–Schwartz (LSM)** Bermudan simulations.

## Headline Verified Results

Baseline parameters: `r = 0.05`, `sigma = 0.30`, `T = 1.0`, `q = 0`, handover `t_h = 0.90`, cutoff `t_min = 0.001`, penalty `rho = 4e9`, front-fixing grid `N = 1600`, `M = 3200`.

| Metric | American Put | American Call |
|---|---:|---:|
| Near-inception American PDE price (`t = 0.001`) | `0.090625` | `0.106588` |
| Boundary `B(0.001)` | `1.0915` | `0.8928` |
| Mid-life boundary `B(0.5T)` | `1.1829` | `0.8160` |
| LSM lower-bound benchmark | `0.089860` | `0.106365` |
| European PDE price | `0.056260` | `0.080848` |
| European MC + control variate (100k paths) | `0.056271` (SE `1.02e-5`) | `0.080860` (SE `1.47e-5`) |
| European |PDE − MC| difference | `1.16e-5` | `1.21e-5` |

Full report and figures:
- [Final Research Report (PDF)](docs/Final_Research_Report_Asian_Options.pdf)
- [Final Research Report (Markdown)](results/final_report/RESEARCH_REPORT.md)
- [Continuous Positive-Coefficient Scheme Note](docs/numerical_method_note.md)
- [Index & Reproduction Guide](results/final_report/INDEX_AND_REPRODUCTION.md)

<details>
<summary>Validation figures</summary>

![Spatial Refinement](results/final_report/figures/fig2_frontfix_spatial_refinement.png)
![European MC vs PDE Convergence](results/final_report/figures/fig5_european_mc_vs_pde_convergence.png)
![American LSM and Boundary vs PDE](results/final_report/figures/fig6_american_lsm_and_boundary_vs_pde.png)

</details>

## Repository Structure

```text
src/asian_ff/         Core numerical package (grids, operators, penalty, frontfix, call_frontfix, rootfind, simulation, sensitivity)
derivations/          SymPy symbolic verification scripts
studies/              Reproducible verification, refinement, sensitivity & report-generation scripts
tests/                17 pytest unit & integration test modules
docs/                 Final report PDF, numerical method note, and mathematical derivation notes
results/final_report/ Verified summary tables (CSV), publication figures (PNG/PDF), and report markdown
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/ -v
```

## Scope & Limitations

- Raw high-resolution grid archives (`.npz` / `.csv.gz`) are excluded from version control to keep the repository lightweight; all figures and tables are reproducible from `studies/`.
- Early-exercise boundaries near inception exhibit steep theoretical curvature residuals as `t -> 0`, documented in `results/final_report/RESEARCH_REPORT.md` and `docs/numerical_method_note.md`.
- Final-year B.Sc. (Honours) research project, Department of Mathematics, Faculty of Science, University of Ruhuna.
