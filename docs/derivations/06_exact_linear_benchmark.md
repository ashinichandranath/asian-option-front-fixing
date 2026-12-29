# Derivation 6 — Exact Linear Solution Benchmark

> **Scope.** This document derives and analyzes the exact time-dependent linear
> solution $u(\xi, t) = \alpha(t)\xi + \beta(t)$ to the unconstrained continuation
> PDE with terminal condition $u(\xi, T) = \xi$.  This closed-form solution serves
> as the primary analytic benchmark for verifying spatial discretization stencils,
> temporal integration schemes, and boundary condition handling in numerical PDE
> solvers prior to introducing the nonlinear free-boundary obstacle.
>
> **References.** Methodology §5; Blueprint milestone D8;
> Bokes & Ševčovič (2011).

---

## 1  Context and Purpose as a Numerical Benchmark

Before solving the fully coupled, nonlinear American obstacle problem with unknown
free boundaries, numerical solvers (such as Crank–Nicolson finite-difference schemes)
must be benchmarked against known analytical solutions on fixed domains $[0, L]$.

This milestone derives an exact classical solution to the unconstrained continuation PDE:
$$
\mathcal{L}u \equiv u_t + \frac{1}{2}\sigma^2\xi^2 u_{\xi\xi} + b(\xi, t) u_\xi = 0, \qquad (\xi, t) \in (0, L) \times (0, T),
$$
subject to the linear terminal condition:
$$
u(\xi, T) = \xi.
$$

### Critical Distinctions and Verification Scope [A] [D]
1. **Verification benchmark, not option pricing:** This problem does **not** include an early
   exercise obstacle ($u \ge g$), does **not** feature a variational inequality or complementarity
   condition ($\min(-\mathcal{L}u, u - g) = 0$), and has **no moving free boundary** ($B(t)$).
   It is purely a test of the linear parabolic/degenerate convection-diffusion operator $\mathcal{L}$.
2. **Specific capabilities and limitations of the benchmark:**
   - **What it verifies:** The linear benchmark checks linear-profile preservation, correct
     backward calendar-time integration direction, lower/upper endpoint handling, and
     temporal integration accuracy where measurable (for $r > 0$).
   - **Diffusion and spatial order limitations:** Because the second spatial derivative
     vanishes identically ($u_{\xi\xi} \equiv 0$), the diffusion term $\frac{1}{2}\sigma^2\xi^2 u_{\xi\xi}$
     is identically zero.  Consequently, this benchmark **cannot** establish spatial convergence
     order or diffusion stencil accuracy.  A separate manufactured solution with non-zero
     curvature ($u_{\xi\xi} \ne 0$) will be required later for complete spatial order verification.
   - **Vanishing temporal error for $r = 0$:** When $r = 0$, the exact solution
     $u(\xi, t) = \frac{t}{T}\xi + \frac{T - t}{T}$ is affine in time $t$ as well as in space $\xi$.
     Under linear multi-level time-stepping schemes (such as Crank–Nicolson or implicit Euler),
     the local temporal truncation error may vanish identically; therefore, an observed
     convergence order must not be required for the $r = 0$ case.
3. **Incompatibility with call far-field:** In the physical American call option problem,
   $u(\xi, t) \to 0$ as $\xi \to \infty$ because high average-to-spot ratio makes the call
   deeply out of the money.  The linear benchmark $u(\xi, t) = \alpha(t)\xi + \beta(t)$ grows
   linearly with $\xi$, so it is fundamentally incompatible with the physical call far-field
   decay condition.  It is designed strictly for bounded computational intervals $[0, L]$.

---

## 2  Derivation of Coefficient ODEs

We seek a solution via the linear separation ansatz:
$$
u(\xi, t) = \alpha(t)\,\xi + \beta(t),
$$
where $\alpha(t)$ and $\beta(t)$ are continuously differentiable functions of $t \in (0, T]$.

The partial derivatives of $u(\xi, t)$ are:
$$
u_t = \alpha'(t)\,\xi + \beta'(t), \qquad u_\xi = \alpha(t), \qquad u_{\xi\xi} = 0.
$$

Substituting these into the continuation PDE:
$$
\mathcal{L}u = \left[\alpha'(t)\,\xi + \beta'(t)\right] + \frac{1}{2}\sigma^2\xi^2 (0) + \left(\frac{1 - \xi}{t} - r\xi\right)\alpha(t) = 0.
$$

Expanding and regrouping terms by powers of $\xi$:
$$
\left[ \alpha'(t) - \left(\frac{1}{t} + r\right)\alpha(t) \right] \xi + \left[ \beta'(t) + \frac{\alpha(t)}{t} \right] = 0.
$$

For this equation to hold identically for all $\xi \in (0, L)$ and all $t \in (0, T)$, the
coefficients of $\xi^1$ and $\xi^0$ must vanish independently.  This yields a decoupled
system of two first-order linear ordinary differential equations:
$$
\boxed{\alpha'(t) = \left(\frac{1}{t} + r\right)\alpha(t)}
$$
$$
\boxed{\beta'(t) = -\frac{\alpha(t)}{t}}
$$

### Terminal Conditions
At expiry $t = T$, matching the terminal data $u(\xi, T) = \xi$:
$$
u(\xi, T) = \alpha(T)\,\xi + \beta(T) = \xi \quad \forall\,\xi
\quad \Longleftrightarrow \quad
\boxed{\alpha(T) = 1, \qquad \beta(T) = 0.}
$$

---

## 3  Independence of Volatility $\sigma$

Notice that the second spatial derivative vanishes identically:
$$
u_{\xi\xi}(\xi, t) \equiv 0 \quad \Longrightarrow \quad \frac{1}{2}\sigma^2\xi^2 u_{\xi\xi} \equiv 0.
$$
Consequently, the volatility $\sigma$ does not enter the coefficient ODEs or the solution.
The linear benchmark is **completely independent of $\sigma$**.
In a numerical solver test, varying $\sigma$ tests whether the diffusion discretization
scheme preserves linear profiles without introducing spurious numerical diffusion.

---

## 4  Exact Solution for $r > 0$

### 4.1  Solving for $\alpha(t)$
The ODE for $\alpha(t)$ is separable:
$$
\frac{d\alpha}{\alpha} = \left(\frac{1}{t} + r\right) dt.
$$
Integrating from $t$ to $T$:
$$
\int_t^T \frac{d\alpha}{\alpha} = \left[ \ln s + rs \right]_t^T
\implies \ln\left(\frac{\alpha(T)}{\alpha(t)}\right) = \ln\left(\frac{T}{t}\right) + r(T - t).
$$
Using the terminal condition $\alpha(T) = 1$:
$$
-\ln \alpha(t) = \ln\left(\frac{T}{t}\right) + r(T - t) = \ln\left(\frac{T}{t} e^{r(T-t)}\right).
$$
Inverting gives:
$$
\boxed{\alpha(t) = \frac{t}{T} e^{-r(T - t)}.}
$$

### 4.2  Solving for $\beta(t)$
Substitute $\alpha(t)$ into the ODE for $\beta(t)$:
$$
\beta'(t) = -\frac{\alpha(t)}{t} = -\frac{1}{t} \left(\frac{t}{T} e^{-r(T - t)}\right) = -\frac{1}{T} e^{-r(T - t)}.
$$
Integrating backwards from $T$ with $\beta(T) = 0$:
$$
\beta(t) = \beta(T) - \int_t^T \beta'(s)\,ds = \frac{1}{T} \int_t^T e^{-r(T - s)}\,ds.
$$
Evaluating the elementary exponential integral (with substitution $\tau = T - s$):
$$
\int_t^T e^{-r(T - s)}\,ds = \left[ \frac{1}{r} e^{-r(T - s)} \right]_t^T = \frac{1 - e^{-r(T - t)}}{r}.
$$
Therefore:
$$
\boxed{\beta(t) = \frac{1 - e^{-r(T - t)}}{rT}.}
$$

---

## 5  Zero-Interest Case $r = 0$ and Continuity Limit

### 5.1  Direct Solution for $r = 0$
When $r = 0$:
$$
\alpha'(t) = \frac{1}{t}\alpha(t) \implies \alpha(t) = C\,t.
$$
With $\alpha(T) = 1$, we obtain $C = 1/T$, so:
$$
\boxed{\alpha(t) = \frac{t}{T}.}
$$
Then:
$$
\beta'(t) = -\frac{\alpha(t)}{t} = -\frac{1}{T}.
$$
Integrating with $\beta(T) = 0$:
$$
\boxed{\beta(t) = \frac{T - t}{T} = 1 - \frac{t}{T}.}
$$

### 5.2  Limit as $r \to 0$
Taking the limit of the $r > 0$ expressions as $r \to 0^+$:
$$
\lim_{r \to 0} \alpha(t) = \lim_{r \to 0} \frac{t}{T} e^{-r(T - t)} = \frac{t}{T}.
$$
For $\beta(t)$, applying L'Hôpital's rule with respect to $r$:
$$
\lim_{r \to 0} \beta(t) = \lim_{r \to 0} \frac{1 - e^{-r(T - t)}}{rT}
= \lim_{r \to 0} \frac{(T - t)e^{-r(T - t)}}{T}
= \frac{T - t}{T}.
$$
The solution depends continuously on $r \ge 0$.

---

## 6  Numerically Stable Representation of $\beta(t)$

In floating-point arithmetic (e.g. standard IEEE 754 double precision), computing
$1 - e^{-z}$ for small $z = r(T - t) \ll 1$ causes catastrophic cancellation due to
subtractive loss of precision.

Using the standard special function $\text{expm1}(x) = e^x - 1$:
$$
1 - e^{-z} = -\left(e^{-z} - 1\right) = -\text{expm1}(-z).
$$
The practical representation across parameter ranges is:
$$
\boxed{
\beta(t) = \begin{cases}
-\dfrac{\text{expm1}(-r(T - t))}{rT}, & r > 0, \\[8pt]
\dfrac{T - t}{T}, & r = 0.
\end{cases}
}
$$
Evaluating $\beta(t)$ via $\text{expm1}$ substantially reduces catastrophic subtractive
cancellation when $r(T - t)$ is small, although it does not guarantee full floating-point
precision across every conceivable extreme parameter range.

---

## 7  Boundary Conditions for Bounded Solver Domains $[0, L]$

When implementing this benchmark on a finite computational domain $\xi \in [0, L]$:

### 7.1  Upper Boundary at $\xi = L$
Dirichlet boundary data is prescribed from the exact solution:
$$
u(L, t) = \alpha(t)\,L + \beta(t).
$$

### 7.2  Lower Endpoint at $\xi = 0$
At $\xi = 0$, the spatial diffusion vanishes because $\frac{1}{2}\sigma^2 (0)^2 = 0$.
The convection coefficient becomes:
$$
b(0, t) = \frac{1 - 0}{t} - r(0) = \frac{1}{t} > 0.
$$
The continuation PDE degenerates to the first-order transport equation:
$$
u_t(0, t) + \frac{1}{t} u_\xi(0, t) = 0.
$$

Evaluating the exact linear solution at $\xi = 0$:
$$
u(0, t) = \beta(t), \qquad u_t(0, t) = \beta'(t), \qquad u_\xi(0, t) = \alpha(t).
$$
Substituting these into the degenerate equation:
$$
\beta'(t) + \frac{1}{t}\alpha(t) = 0.
$$
This matches the governing ODE $\beta'(t) = -\alpha(t)/t$ identically.

> **Methodological Note [P]:**
> The boundary value $u(0, t) = \beta(t)$ serves as an exact reference trajectory
> to verify that numerical stencils at $\xi = 0$ (such as one-sided upwind differences
> or degenerate equation discretizations) correctly propagate information without
> imposing an artificial, non-physical Dirichlet condition.

---

## 8  Summary of Benchmark Specification

| Parameter / Feature | Formula / Specification |
|:---|:---|
| **PDE Operator** | $u_t + \frac{1}{2}\sigma^2\xi^2 u_{\xi\xi} + \left(\frac{1-\xi}{t} - r\xi\right)u_\xi = 0$ |
| **Terminal Condition** | $u(\xi, T) = \xi$ |
| **Domain** | $(\xi, t) \in [0, L] \times [t_{\min}, T]$ |
| **Exact Solution ($r > 0$)** | $u(\xi, t) = \frac{t}{T} e^{-r(T-t)}\,\xi + \frac{1 - e^{-r(T-t)}}{rT}$ |
| **Exact Solution ($r = 0$)** | $u(\xi, t) = \frac{t}{T}\,\xi + \frac{T - t}{T}$ |
| **Dependence on $\sigma$** | None ($\sigma$-independent because $u_{\xi\xi} \equiv 0$) |
| **Upper Boundary $\xi = L$** | Dirichlet: $u(L, t) = \alpha(t)L + \beta(t)$ |
| **Lower Boundary $\xi = 0$** | Degenerate transport: $u_t + \frac{1}{t}u_\xi = 0$, exact value $u(0, t) = \beta(t)$ |
| **Primary Numerical Use** | Verification of linear-profile preservation, time direction, endpoint handling, and temporal accuracy where measurable (spatial convergence and diffusion accuracy require a nonzero-curvature benchmark) |
