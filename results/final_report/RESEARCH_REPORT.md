# Advanced Front-Fixing Finite Difference Methods for American Floating-Strike Asian Options
## Numerical Analysis, Boundary Resolution, and Independent Stochastic Validation

**Date:** 2026-11-02 16:00:32
**Project Status:** VERIFIED_AND_AUDITED
**Document Status:** FINAL COMPREHENSIVE RESEARCH REPORT (Milestone 19)

---

## Executive Abstract

This research presents a rigorous mathematical and computational investigation into the pricing and optimal exercise boundaries of American floating-strike arithmetic Asian put and call options under the Black–Scholes framework. Because arithmetic Asian options feature path-dependent running averages, their valuation leads to a two-dimensional degenerate partial differential equation (PDE) coupled with a free boundary. By applying a similarity reduction in the similarity variable $\xi = A/S$, the pricing problem reduces to a one-dimensional parabolic PDE with time-dependent coefficients that become singular as calendar time $t \to 0$. To resolve the free boundary without the numerical diffusion and interface smearing inherent in fixed-grid penalty methods, we implement a hybrid numerical architecture: near expiry $[t_h, T]$, an active-set penalty start-up resolves the initial boundary formation; on $[t_{\min}, t_h]$, a front-fixing transformation maps the time-varying continuation domain onto a fixed unit computational interval $[0, 1]$ using Landau's transformation for puts ($x = \xi / B_p(t)$) and a reciprocal coordinate transformation for calls ($y = B_c(t) / \xi$).

Spatial discretization is performed via a continuous, positive-coefficient finite difference stencil with sign-safe Peclet condition handling, integrated in time using midpoint Crank–Nicolson ($\theta = 0.50$) with initial implicit Euler damping immediately after expiry. The early exercise boundary is solved at each time step via Brent's method enforcing the algebraic smooth-pasting condition. We conduct comprehensive numerical studies: exact linear PDE benchmarking, spatial grid refinement ($N \in \{400, 800, 1600\}$ intervals) under fixed handover data, startup sensitivity ($\rho \in \{10^9, 4\cdot 10^9\}$), handover timing ($t_h \in \{0.80, 0.90, 0.95\}$), near-inception cutoffs ($t_{\min} \in \{0.0005, 0.001, 0.002\}$), and one-factor-at-a-time (OFAT) financial parameter sensitivities ($r, \sigma, T$). Finally, the PDE solver is benchmarked against independent 100,000-path Monte Carlo simulations utilizing matching weighted discrete geometric control variates (achieving $>99.8\%$ variance reduction with verified analytical Margrabe expectations) and out-of-sample Longstaff–Schwartz (LSM) Bermudan pricer evaluations. The results provide empirical evidence consistent with the model and numerical formulations, subject to the documented discretization, sampling, policy, and boundary-resolution limitations.

---

## 1. Introduction, Research Aims, and Scope

### 1.1 Research Context
Asian options are derivative contracts whose payoffs depend on the arithmetic average of the underlying asset price over a specified observation period. Floating-strike Asian options, in particular, replace the fixed strike price with the realized arithmetic average $A(t)$. In financial markets, arithmetic Asian options are widely used in energy, commodity, and currency markets due to their inherent resistance to market manipulation near expiry and reduced volatility. However, arithmetic Asian options lack closed-form analytical solutions under geometric Brownian motion because the sum (or integral) of lognormal variables is not lognormally distributed. When American early exercise rights are incorporated, the valuation becomes an optimal stopping problem governed by a variational inequality with a moving free boundary separating the continuation and exercise regions.

### 1.2 Research Aim and Core Questions
The primary aim of this research is to answer the following fundamental question:
> *Can a hybrid numerical framework combining a fixed-grid penalty start-up near expiry with continuous front-fixing transformations provide a robust, accurate, and stable solution for the early exercise boundaries and prices of both American floating-strike arithmetic Asian put and call options?*

To address this question, the research pursues four specific objectives:
1. **Mathematical Formulation & Reduction:** Derive the reduced 1D parabolic PDE via similarity transformation and establish the governing front-fixing formulations for both put and call options.
2. **Hybrid Numerical Solver Implementation:** Implement an active-set penalty start-up near expiry to initiate the free boundary, followed by a midpoint Crank–Nicolson front-fixing solver on $[t_{\min}, t_h]$ using continuous spatial stencils and smooth-pasting root finding.
3. **Systematic Numerical & Sensitivity Analysis:** Empirically evaluate spatial refinement, near-inception curvature residuals, handover sensitivity, cutoff sensitivity, and financial parameter sweeps using audited one-factor-at-a-time methodology.
4. **Independent Stochastic Cross-Validation:** Benchmark the PDE solutions against high-precision European Monte Carlo with discrete geometric control variates and out-of-sample Longstaff–Schwartz Bermudan simulation pricer evaluations.

---

## 2. Contract Definitions, Market Model, and Dimensional PDE

### 2.1 Market Model and Asset Dynamics
Let $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \ge 0}, \mathbb{Q})$ be a filtered probability space satisfying the usual conditions, where $\mathbb{Q}$ denotes the risk-neutral pricing measure. The spot price of the underlying asset $S(t)$ follows geometric Brownian motion:
$$dS(t) = (r - q) S(t) dt + \sigma S(t) dW(t), \quad S(0) = S_0 > 0,$$
where $r \ge 0$ is the constant risk-free interest rate, $q \ge 0$ is the continuous dividend yield (assumed $q = 0$ throughout this study), $\sigma > 0$ is the constant volatility, and $W(t)$ is a standard 1D Brownian motion under $\mathbb{Q}$.

### 2.2 Continuous and Discrete Running Averages
For an option initialized at calendar time $t_0 > 0$, the continuous running arithmetic average $A(t)$ and running integral $I(t)$ are defined by:
$$I(t) = \int_0^t S(u) du = I(t_0) + \int_{t_0}^t S(u) du, \quad A(t) = \frac{I(t)}{t}.$$
In our standardized valuation contract (Methodology Section 9.2), the valuation time is set to $t_0 = 10^{-3}T = 0.001$, with initial condition $S(t_0) = A(t_0) = 1.0$ and initial accumulated integral $I(t_0) = t_0 A(t_0) = 0.001$. The contract maturity is $T = 1.0$.

### 2.3 Option Payoffs
The terminal payoffs at maturity $T$ for floating-strike Asian options are:
- **European / American Asian Put:** $\Psi_p(S_T, A_T) = \max(A_T - S_T, 0) = (A_T - S_T)^+$
- **European / American Asian Call:** $\Psi_c(S_T, A_T) = \max(S_T - A_T, 0) = (S_T - A_T)^+$

### 2.4 Dimensional Black–Scholes PDE
By standard dynamic hedging arguments, the dimensional value function $V(S, I, t)$ satisfies the 2D degenerate Black–Scholes PDE in the continuation region:
$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} + S \frac{\partial V}{\partial I} - r V = 0.$$

---

## 3. Mathematical Formulation: Similarity Reduction & Front-Fixing

### 3.1 Similarity Reduction
Because the payoff and boundary conditions are linearly homogeneous in $(S, I)$, the problem admits a similarity reduction. Define the dimensionless similarity variable $\xi$ and normalized price function $u(\xi, t)$ by:
$$\xi = \frac{A}{S} = \frac{I}{t S}, \quad V(S, I, t) = S \cdot u(\xi, t).$$
Substituting $V(S, I, t) = S u(\xi, t)$ into the 2D PDE yields the 1D parabolic continuation equation:
$$\frac{\partial u}{\partial t} + \mathcal{L} u = 0, \quad \mathcal{L} u = a(\xi) \frac{\partial^2 u}{\partial \xi^2} + b(\xi, t) \frac{\partial u}{\partial \xi},$$
where the diffusion and drift coefficients are:
$$a(\xi) = \frac{1}{2}\sigma^2 \xi^2, \quad b(\xi, t) = \frac{1 - \xi}{t} - r \xi.$$

### 3.2 American Free-Boundary Obstacle Problem
The American floating-strike option is governed by the obstacle problem:
- **Put Obstacle:** $u(\xi, t) \ge (\xi - 1)^+$, with early exercise optimal when $\xi \ge B_p(t)$. Continuation region: $\xi \in (0, B_p(t))$.
- **Call Obstacle:** $u(\xi, t) \ge (1 - \xi)^+$, with early exercise optimal when $\xi \le B_c(t)$. Continuation region: $\xi \in (B_c(t), \infty)$.
At the free boundary $B(t)$, the solution satisfies value-matching and smooth-pasting:
- **Put Smooth-Pasting:** $u(B_p(t), t) = B_p(t) - 1, \quad \frac{\partial u}{\partial \xi}(B_p(t), t) = 1.$
- **Call Smooth-Pasting:** $u(B_c(t), t) = 1 - B_c(t), \quad \frac{\partial u}{\partial \xi}(B_c(t), t) = -1.$

### 3.3 Front-Fixing Transformations
To map the time-dependent continuation domains onto the fixed unit computational domain $[0, 1]$, option-specific transformations are deployed (Derivation 3, `docs/derivations/03_front_fixing_transformations.md`):

1. **Put Landau Transformation ($x = \xi / B_p(t) \in [0, 1]$, $w(x, t) = u(\xi, t)$):**
   The continuation region $\xi \in (0, B_p(t))$ maps bijectively onto $x \in (0, 1)$. Applying the chain rule at fixed $\xi$ yields $\partial x / \partial t = -x B_p'(t)/B_p(t)$, giving the transformed PDE:
   $$\frac{\partial w}{\partial t} + \frac{1}{2}\sigma^2 x^2 \frac{\partial^2 w}{\partial x^2} + c_p(x, t) \frac{\partial w}{\partial x} = 0,$$
   with convection coefficient:
   $$c_p(x, t) = \frac{1}{t B_p(t)} - x\left[ \frac{1}{t} + r + \frac{B_p'(t)}{B_p(t)} \right].$$
   - **Value-Matching ($x = 1$):** $w(1, t) = B_p(t) - 1$.
   - **Smooth-Pasting ($x = 1$):** $u_\xi(B_p, t) = 1 \iff \frac{1}{B_p} w_x(1, t) = 1 \iff w_x(1, t) = B_p(t)$.
   - **Lower Endpoint ($x = 0$):** Here diffusion vanishes ($a(0) = 0$) and convection is strictly positive ($c_p(0, t) = 1/(t B_p) > 0$). In backward calendar time $\tau = T - t$, the transport characteristic velocity is $V(0, t) = -c_p(0, t) < 0$, carrying information out of $[0, 1]$. Under Fichera's classification of degenerate parabolic equations, $x = 0$ is an outflow boundary; no Dirichlet condition is prescribed. The degenerate PDE row $w_t + c_p(0, t) w_x = 0$ is solved via forward one-sided upwinding.

2. **Call Reciprocal Transformation ($y = B_c(t) / \xi \in [0, 1]$, $v(y, t) = u(\xi, t)$):**
   The unbounded continuation region $\xi \in (B_c(t), \infty)$ maps onto $y \in (0, 1)$, with $\xi \to \infty$ corresponding to $y = 0$ and the free boundary mapped to $y = 1$. Because $B_c(t)$ appears in the numerator, $\partial y / \partial t = y B_c'(t)/B_c(t)$. Transforming the spatial derivatives introduces an extra convection contribution from diffusion curvature ($\sigma^2 y v_y$), yielding:
   $$\frac{\partial v}{\partial t} + \frac{1}{2}\sigma^2 y^2 \frac{\partial^2 v}{\partial y^2} + c_c(y, t) \frac{\partial v}{\partial y} = 0,$$
   with convection coefficient:
   $$c_c(y, t) = (\sigma^2 + r)y + \frac{y - y^2/B_c(t)}{t} + y \frac{B_c'(t)}{B_c(t)}.$$
   - **Value-Matching ($y = 1$):** $v(1, t) = 1 - B_c(t)$.
   - **Smooth-Pasting ($y = 1$):** $u_\xi(B_c, t) = -1 \iff -\frac{1^2}{B_c} v_y(1, t) = -1 \iff v_y(1, t) = B_c(t)$. This symmetric algebraic form ($v_y(1, t) = B_c(t)$ and $w_x(1, t) = B_p(t)$) enables a unified root-finding interface.
   - **Lower Endpoint ($y = 0$, $\xi \to \infty$):** Far out-of-the-money options satisfy $\lim_{\xi \to \infty} u(\xi, t) = 0$. Therefore, an exact Dirichlet condition $v(0, t) = 0$ is imposed for all $t \in (0, T]$.

---

## 4. Numerical Methodology & Implementation Architecture

### 4.1 Hybrid Solver Architecture and Boundary Initiation
At maturity $t = T$, the theoretical free boundaries approach known terminal limits:
$$B_p(T^-) = 1.0, \quad B_c(T^-) = \frac{1}{1 + rT},$$
with the call boundary limiting to $1.0$ when $r = 0$. Near expiry, front-fixing root searches become numerically stiff. We deploy a hybrid architecture:
- **Phase 1: Penalty Start-up on $[t_h, T]$:** A fine fixed-grid penalty solver marches backward on a uniform nominal time grid from $T$ to $t_h = 0.90T$, applying bounded adaptive halving when active-set convergence or step requirements dictate. The penalized PDE is solved in backward calendar time $\tau = T - t$:
$$\partial_\tau u = \mathcal{L} u + \rho (\psi - u)^+, \quad \text{i.e., } u_t + \mathcal{L} u + \rho (g - u)^+ = 0,$$
where $\psi(\xi)$ is the obstacle payoff and $\rho = 4\cdot 10^9$. The free boundary $B(t_h)$ is extracted using discrete obstacle violation estimators $E_1, E_2, E_3$ subject to an $E_3$ discrete resolution ratio screen ($\text{resolution\_ratio} \ge 100$).
- **Phase 2: Clamped Cubic-Spline Transfer:** The physical continuation profile $u(\xi, t_h)$ and extracted boundary $B_0$ are transferred to the front-fixing grid using SciPy's `CubicSpline` clamped with exact derivative boundary conditions ($u_\xi(B_0) = 1.0$ for put, $-1.0$ for call). Comprehensive acceptance checks verify obstacle satisfaction, non-negativity, slope bounds, and convexity; if checks fail, a screened PCHIP fallback is deployed. Cubic interpolation is thus not assumed to preserve shape automatically.
- **Phase 3: Front-Fixing March on $[t_{\min}, t_h]$:** The solver integrates backward from $t_h$ to $t_{\min} = 10^{-3}T$, solving for $B(t_k)$ at each time level via Brent's method enforcing the discrete smooth-pasting residual $|R(B_{\text{trial}})| \le 10^{-10}$.

### 4.2 Time Stepping & Spatial Discretization Stencil
- **Midpoint Crank–Nicolson ($\theta = 0.50$):** Provides formal second-order temporal accuracy and linear A-stability. The first two full nominal intervals immediately after expiry utilize implicit Euler ($\theta = 1.0$) for Rannacher damping of nonsmooth payoff gradients. No artificial Euler restart is applied at handover $t_h$.
- **Continuous Positive-Coefficient Spatial Scheme:** Spatial derivatives are discretized using the sign-safe formulation:
$$s = \max\left( \frac{a_i}{h^2} - \frac{|c_i|}{2h}, 0 \right),$$
$$k_{\text{minus}} = s + \frac{\max(-c_i, 0)}{h}, \quad k_{\text{plus}} = s + \frac{\max(c_i, 0)}{h}, \quad k_{\text{zero}} = -(k_{\text{minus}} + k_{\text{plus}}).$$
The effective numerical diffusion is $a_{\text{eff}} = \max(a_i, |c_i|h/2)$. Where the mesh Peclet condition $|c_i|h > 2a_i$ is violated, added numerical diffusion $\Delta a = |c_i|h/2 - a_i > 0$ guarantees that the spatial operator is an M-matrix generator with non-negative off-diagonals. We distinguish formal Crank–Nicolson accuracy and linear A-stability from demonstrated accuracy, positivity, and stability of the complete nonlinear free-boundary algorithm.

---

## 5. Numerical Results, Refinement Studies & Sensitivity Analyses

### 5.1 Baseline Option Values and Exercise Boundaries
Table 1 summarizes baseline outcomes for American put and call options under standard parameters ($r = 0.05, \sigma = 0.30, T = 1.0, t_h = 0.90, t_{\min} = 0.001, \rho = 4\cdot 10^9, N = 1600\text{ intervals (1601 nodes)}, M = 3200$):

| Quantity | American Put | American Call | Physical Interpretation |
|:---|---:|---:|:---|
| Handover Boundary $B_0$ ($t = 0.90$) | **1.13699614** | **0.85267901** | Boundary location extracted from penalty startup |
| Midlife Boundary $B(0.5T)$ | **1.18293192** | **0.81600955** | Exercise boundary at midlife $\tau = 0.50$ |
| Endpoint Boundary $B(t_{\min})$ | **1.09153615** | **0.89283740** | Exercise boundary near inception |
| Midlife Price $u(1, 0.5T)$ | **0.07012591** | **0.08400008** | Normalized option value at at-the-money $\xi = 1$ |
| Near-Inception Value $u(1, t_{\min})$ | **0.09062530** | **0.10658822** | Normalized near-inception value (cutoff $t = 10^{-3}$) |
| Endpoint Curvature Residual | **0.20413558** | **0.28757166** | Relative curvature residual $|\kappa_{\text{disc}} - \kappa_{\text{theo}}| / |\kappa_{\text{theo}}|$ |

> [!IMPORTANT]
> The value $u(1, t_{\min})$ is strictly a **near-inception normalized value** evaluated at $t_{\min} = 10^{-3}T$; it must NOT be described as an exact continuum price at $t = 0$, where the similarity transformation is singular.

### 5.2 Front-Fixing Spatial Refinement with Fixed Handover Data (Table 2)
Holding the handover data and penalty startup strictly fixed, spatial resolution was refined across $N \in \{400, 800, 1600\}$ intervals (with $N+1$ nodes) under nominal $M = 1600$ time steps. Monotonic successive differences are observed:

| Option | $N$ Intervals | Nodes ($N+1$) | Near-Inception $u(1, t_{\min})$ | Endpoint Boundary $B(t_{\min})$ | Successive Price Diff | Apparent Order | Endpoint Curvature Res |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **PUT** | 400 | 401 | 0.09062437 | 1.09267186 | — | — | 0.7179 |
| **PUT** | 800 | 801 | 0.09062466 | 1.09176101 | 2.9386e-07 | — | 0.4307 |
| **PUT** | 1600 | 1601 | 0.09062473 | 1.09153558 | 7.1458e-08 | **2.04** | 0.2041 |
| **CALL** | 400 | 401 | 0.10658769 | 0.89177647 | — | — | 0.8017 |
| **CALL** | 800 | 801 | 0.10658765 | 0.89251890 | 3.5398e-08 | — | 0.6011 |
| **CALL** | 1600 | 1601 | 0.10658764 | 0.89283798 | 1.0422e-08 | **1.76** | 0.2876 |

A coarser grid test at $N = 200$ for the call failed to satisfy boundary resolution constraints, establishing $N = 400$ intervals as the operational minimum among the tested baseline configurations, rather than a universal minimum. Diagnostic analysis reveals that temporal changes (evaluated via time refinement to $M = 3200$) constitute approximately $21.1\%$ of the spatial change for the finest call grid. Thus, measured spatial changes represent observed numerical indicators rather than uncoupled continuum error bounds.

### 5.3 One-Factor-at-a-Time (OFAT) Sensitivity Studies (Tables 3 & 4)
Figure 4 illustrates signed sensitivity shifts relative to baseline across 11 configurations per option. Key empirical observations include:
- **Startup Discretization ($B \to C$):** Refining startup resolution from $d\xi = 0.0025, M_p = 800$ to $d\xi = 0.00125, M_p = 1600$ produces observed endpoint price shifts of approximately $5.244\times 10^{-7}$ for the put and $5.774\times 10^{-7}$ for the call.
- **Handover Timing ($t_h$):** Shifts between $t_h = 0.80$ and $t_h = 0.95$ produce small variations: each put deviation from baseline is below $2\times 10^{-8}$ ($-1.72\times 10^{-8}$ for $t_h = 0.80$, $+1.80\times 10^{-8}$ for $t_h = 0.95$), while the full span is approximately $3.5201\times 10^{-8}$.
- **Cutoff Sensitivity ($t_{\min}$):** When compared at the common valuation time $t/T = 0.002$, solution trajectories for $t_{\min} \in \{0.0005, 0.001, 0.002\}$ agree within $10^{-11}$ ($-3.50\times 10^{-12}$ for $t_{\min}=0.0005$ put, $+6.73\times 10^{-12}$ for $t_{\min}=0.002$ put; $-6.52\times 10^{-13}$ and $+2.03\times 10^{-13}$ for call). Comparing each run's own endpoint $u(1, t_{\min})$ reflects evaluation at different calendar times, not numerical divergence.
- **Financial Parameters ($r, \sigma, T$):** Higher interest rates ($r = 0.10$ vs baseline $r = 0.05$) decrease put values ($-0.00856$) and increase call values ($+0.00980$). Relative to the $\sigma = 0.30$ baseline, increasing volatility to $\sigma = 0.40$ changes the normalized value by +0.0335127754 for the put and +0.0313625868 for the call (decreasing to $\sigma = 0.20$ changes values by -0.0331978158 for the put and -0.0316323234 for the call; the full $\sigma = 0.20 \to 0.40$ spans are +0.0667105912 for the put and +0.0629949102 for the call). Longer maturities expand optionality.

---

## 6. Independent Stochastic Simulation Validation

### 6.1 European Monte Carlo Benchmark with Geometric Control Variate (Table 5)
To establish independent validation, European floating-strike Asian options were priced on $[t_0, T]$ using 100,000 Monte Carlo paths paired with a matching discrete geometric-average control variate. Exact moments and expectations were derived via Margrabe's (1978) formula:
- All 8 independent 10,000-path pilot checks ($n \in \{250, 500, 1000, 2000\}$) passed analytical formula checks ($|z| \le 1.96$).
- Variance reduction exceeded **99.8%**, reducing standard errors to $\sim 10^{-5}$.

### 6.2 European Fixed-Grid PDE Benchmark (Audited Linear Asymptote)
The European PDE was solved using the mathematically verified linear far-field asymptote:
$$u(\xi, t) \sim \alpha(t)\xi + \beta(t) - 1.0, \quad \alpha(t) = \frac{t}{T}e^{-r(T-t)}, \quad \beta(t) = \frac{1 - e^{-r(T-t)}}{rT}.$$
Observed price differences between PDE benchmarks on $\xi_{\max} = 6.0, 9.0, 12.0$ at the evaluation point $\xi = 1.0$ are below $2\times 10^{-16}$, reported as observed changes rather than certified truncation bounds.

### 6.3 American Bermudan Simulation & Lower-Bound Property (Table 6)
American options were evaluated on 100,000 pricing paths under two independent exercise policies across $m \in \{50, 100, 200\}$:
1. **Out-of-Sample Longstaff–Schwartz (LSM):** Policies trained on 50,000 paths with degree-4 polynomial regressions.
2. **Computed-Boundary Policy:** Early exercise triggered when $\xi$ crosses the interpolated PDE boundary $B(t)$.
Because front-fixing boundary data ends at $t_h = 0.90T$, the computed-boundary policy skipped early exercise for $t > 0.90T$.

**Interpretation of Lower Bounds:** A frozen exercise policy evaluated by simulation yields a lower comparator for the true optimal Bermudan value, while the continuous American PDE price represents continuous optimal exercise. Point estimates lie below the continuous PDE price, but sampling uncertainty must be accounted for. The $95\%$ confidence interval halfwidths ($1.96 \times \text{SE}$) for $m = 200$ are:
- **Put LSM:** $0.089860 \pm 0.000424$ ($95\%$ CI: $[0.089436, 0.090283]$, gap to PDE $+0.000766$).
- **Put Boundary:** $0.089028 \pm 0.000450$ ($95\%$ CI: $[0.088578, 0.089477]$, gap to PDE $+0.001598$).
- **Call LSM:** $0.106365 \pm 0.000625$ ($95\%$ CI: $[0.105741, 0.106990]$, gap to PDE $+0.000223$).
- **Call Boundary:** $0.105551 \pm 0.000679$ ($95\%$ CI: $[0.104872, 0.106230]$, gap to PDE $+0.001038$).

Notably, for the call LSM, the upper confidence limit ($0.106990$) slightly exceeds the continuous PDE price ($0.106588$), demonstrating that a point estimate below the PDE does not establish that the entire confidence interval lies strictly below it.

### 6.4 Methodology Section 9.3 Acceptance Criteria Evaluation (Table 7)
Using pure observed numerical diagnostics without unsupported error allowances:
- **Criterion 2 (European Stochastic Consistency):**
  - Put: $|V_{\text{PDE}} - V_{\text{MC}}| = 1.1645\times 10^{-5} \le 3.9745\times 10^{-5}$ diagnostic threshold $\implies$ **Consistent within reported sampling and discretization diagnostics**.
  - Call: $|V_{\text{PDE}} - V_{\text{MC}}| = 1.2133\times 10^{-5} \le 5.4404\times 10^{-5}$ diagnostic threshold $\implies$ **Consistent within reported sampling and discretization diagnostics**.
- **Criterion 3 (American Lower-Bound Verification):**
  - LSM ($m=200$): Put gap $+0.000766$, Call gap $+0.000223$ $\implies$ **Consistent with theoretical lower-bound property**.
  - Computed Boundary ($m=200$): Put gap $+0.001598$, Call gap $+0.001038$ $\implies$ **Partial validation: early exercise restricted at $t > 0.90T$ due to front-fixing boundary domain**.

---

## 7. Scientific Discussion & Methodological Limitations

1. **Near-Inception Singularity ($t \to 0$):**
   The drift coefficient $b(\xi, t) = (1 - \xi)/t - r\xi$ exhibits a physical $1/t$ singularity at inception $t = 0$.    While boundary smoothness is treated as a modeling assumption, the $1/t$ coefficient singularity does not itself prove that the financial price diverges    or that every possible inception treatment is impossible. The solver terminates at $t_{\min} = 10^{-3}T$, producing a valid near-inception normalized price    $u(1, t_{\min})$ rather than an exact $t=0$ value.
2. **Curvature Residuals & Free-Boundary Singularities:**
   While the free boundary is continuous and smooth for $t \in (t_{\min}, t_h)$, the relative curvature residual $|\kappa_{\text{disc}} - \kappa_{\text{theo}}| / |\kappa_{\text{theo}}|$ increases substantially near $t_{\min}$ (reaching $0.2041$ for put and $0.2876$ for call), reflecting steepening of the option price profile near $\xi = 1$.
3. **Conditionality of Spatial Refinement:**
   Spatial refinement was evaluated holding the penalty startup and handover boundary $B_0$ fixed. While this isolated the spatial truncation    error of the front-fixing grid, it inherited any fixed startup bias from the penalty phase.
4. **Simulation Uncertainty Separation:**
   Monitoring runs at different $n$ used independent random streams, mixing sampling noise with averaging discretization.    Furthermore, out-of-sample LSM confidence intervals measure sampling error conditional on the trained policy; they do not quantify    regression basis approximation error.

---

## 8. Conclusion and Future Research

This project has implemented and analyzed a hybrid finite difference solver combining penalty start-up with front-fixing transformations for American floating-strike arithmetic Asian options. By unifying penalty startup near expiry, Landau and reciprocal coordinate transformations, continuous positive-coefficient spatial stencils, and midpoint Crank–Nicolson time integration, the solver achieves consistent numerical results and adheres to theoretical free-boundary properties. The results provide empirical evidence consistent with the model and numerical formulations, subject to the documented discretization, sampling, policy, and boundary-resolution limitations. The continuous PDE solutions serve as upper comparators for the evaluated Bermudan exercise policies and agree with European benchmarks within reported discretization and sampling diagnostics ($1.16\times 10^{-5}$ for put, $1.21\times 10^{-5}$ for call). Future work should address non-polynomial basis functions for high-dimensional regression and adaptive local mesh refinement near inception.

---
*Report programmatically generated and audited by `studies/generate_final_research_report.py`.*
