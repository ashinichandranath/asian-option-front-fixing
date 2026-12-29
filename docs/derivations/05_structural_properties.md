# Derivation 5 — Structural Properties: Monotonicity, Slope Bounds, and Convexity

> **Scope.** This document derives the fundamental qualitative and structural
> properties of the American floating-strike arithmetic Asian put and call
> options: monotonicity with respect to the running average, Lipschitz slope
> bounds, and convexity.  It translates these properties into both the similarity
> variable $\xi = A/S$ and the computational front-fixed coordinates $x \in (0, 1)$.
>
> **References.** Methodology §4, §7.2, §8.3; Blueprint milestone D7;
> Bokes & Ševčovič (2011, §2).

---

## 1  Optimal-Stopping Representation

Let $0 < t < T$, and consider the market model under the risk-neutral measure
$\mathbb{Q}$ with risk-free rate $r \ge 0$ and volatility $\sigma > 0$.
The spot price $S_s$ ($s \ge t$) follows geometric Brownian motion with zero
dividend yield:
$$
dS_s = r\,S_s\,ds + \sigma\,S_s\,dW_s, \qquad S_t = S > 0,
$$
where $W$ is a standard Brownian motion adapted to the filtration $\mathbb{F} = (\mathcal{F}_s)_{s \ge t}$.

The running arithmetic average starting from inception ($t_0 = 0$) satisfies:
$$
A_s = \frac{1}{s}\int_0^s S_u\,du, \qquad s > 0, \qquad A_t = A > 0.
$$

Let $\mathcal{T}_{[t, T]}$ denote the set of all stopping times with respect to $\mathbb{F}$
taking values in $[t, T]$.  The fair value of the American option is the optimal
stopping value:
$$
V(S, A, t) = \sup_{\vartheta \in \mathcal{T}_{[t, T]}} \mathbb{E}^{\mathbb{Q}}\!\left[ e^{-r(\vartheta - t)}\,\Phi(S_\vartheta, A_\vartheta) \;\middle|\; S_t = S, A_t = A \right],
$$
where the intrinsic exercise payoffs are:
- **Put option:** $\Phi_p(S, A) = (A - S)^+$.
- **Call option:** $\Phi_c(S, A) = (S - A)^+$.

Under the similarity reduction $V(S, A, t) = S\,u(\xi, t)$ with $\xi = A/S$, the
reduced option value is:
$$
u(\xi, t) = \frac{1}{S}\,V(S, \xi S, t).
$$

---

## 2  Path Coupling and Average Evolution

Fix the current calendar time $t \in (0, T)$ and spot price $S_t = S > 0$.
Consider two initial running averages $A_1$ and $A_2$ satisfying:
$$
0 < A_1 < A_2 \quad \Longleftrightarrow \quad 0 < \xi_1 < \xi_2, \qquad \xi_i = \frac{A_i}{S}.
$$

We **couple** the two states on the exact same probability space:
1. They share the identical Brownian path $\{W_s : s \in [t, T]\}$.
2. Under GBM, the future stock price $S_s$ for $s \ge t$ depends only on $S_t = S$
   and Brownian increments:
   $$
   S_s = S \exp\left( \left(r - \tfrac{1}{2}\sigma^2\right)(s - t) + \sigma (W_s - W_t) \right).
   $$
   Therefore, the stock price path $\{S_s : s \in [t, T]\}$ is **identical**
   for both initial configurations.
3. They share the identical class of admissible stopping times $\mathcal{T}_{[t, T]}$.

For any stopping time $\vartheta \in [t, T]$, the running average decomposes as:
$$
A_\vartheta = \frac{1}{\vartheta}\int_0^\vartheta S_u\,du
            = \frac{1}{\vartheta}\left( \int_0^t S_u\,du + \int_t^\vartheta S_s\,ds \right)
            = \frac{t}{\vartheta} A_t + \frac{1}{\vartheta}\int_t^\vartheta S_s\,ds.
$$
Evaluating this at the two initial values $A_1$ and $A_2$:
$$
A_{2, \vartheta} - A_{1, \vartheta} = \frac{t}{\vartheta}(A_2 - A_1).
$$
Because $t \le \vartheta \le T$, the coefficient satisfies:
$$
0 < \frac{t}{T} \le \frac{t}{\vartheta} \le 1.
$$
Thus, an initial difference $\Delta A = A_2 - A_1 > 0$ translates at stopping
time $\vartheta$ into a pathwise positive, bounded difference (since the
stopping time $\vartheta$ is generally random):
$$
\Delta A_\vartheta = \frac{t}{\vartheta}\,\Delta A \le \Delta A.
$$
The future stock history $\int_t^\vartheta S_s\,ds$ cancels out completely in
the difference.

---

## 3  Finite-Difference Bounds

For any fixed stopping time $\vartheta \in \mathcal{T}_{[t, T]}$, define the
expected discounted payoff functional:
$$
J(\vartheta; S, A, t) = \mathbb{E}^{\mathbb{Q}}\!\left[ e^{-r(\vartheta - t)}\,\Phi(S_\vartheta, A_\vartheta) \;\middle|\; S_t = S, A_t = A \right].
$$

### 3.1  Put Option Bounds

The put payoff function $f(a) = (a - s)^+$ is monotone non-decreasing and
Lipschitz continuous with constant 1.  For any $a_2 > a_1$ and any $s \in \mathbb{R}$:
$$
0 \le (a_2 - s)^+ - (a_1 - s)^+ \le a_2 - a_1.
$$
Applying this pathwise at stopping time $\vartheta$:
$$
0 \le \Phi_p(S_\vartheta, A_{2, \vartheta}) - \Phi_p(S_\vartheta, A_{1, \vartheta})
  \le A_{2, \vartheta} - A_{1, \vartheta}
  = \frac{t}{\vartheta}(A_2 - A_1)
  \le A_2 - A_1.
$$
Multiply by the non-negative discount factor $e^{-r(\vartheta - t)} \le 1$
(since $r \ge 0$ and $\vartheta \ge t$):
$$
0 \le e^{-r(\vartheta - t)}\Phi_p(S_\vartheta, A_{2, \vartheta}) - e^{-r(\vartheta - t)}\Phi_p(S_\vartheta, A_{1, \vartheta})
  \le A_2 - A_1.
$$
Taking expectations under $\mathbb{Q}$, this inequality holds for **every**
stopping time $\vartheta \in \mathcal{T}_{[t, T]}$:
$$
0 \le J_p(\vartheta; S, A_2, t) - J_p(\vartheta; S, A_1, t) \le A_2 - A_1.
$$

#### Transfer to the Supremum
To prove that $V_p = \sup_\vartheta J_p$ satisfies the same bounds, **we do not
assume that the optimal stopping times for $A_1$ and $A_2$ coincide**.

Let $\varepsilon > 0$ be arbitrary:
1. **Lower bound ($V_p(A_2) \ge V_p(A_1)$):**
   Choose an $\varepsilon$-optimal stopping time $\vartheta_1^\varepsilon \in \mathcal{T}_{[t, T]}$
   for the initial state $A_1$:
   $$
   V_p(S, A_1, t) \le J_p(\vartheta_1^\varepsilon; S, A_1, t) + \varepsilon.
   $$
   Since $\vartheta_1^\varepsilon$ is admissible (though possibly sub-optimal)
   for initial state $A_2$:
   $$
   V_p(S, A_2, t) \ge J_p(\vartheta_1^\varepsilon; S, A_2, t).
   $$
   Subtracting the two inequalities:
   $$
   V_p(S, A_2, t) - V_p(S, A_1, t)
   \ge J_p(\vartheta_1^\varepsilon; S, A_2, t) - J_p(\vartheta_1^\varepsilon; S, A_1, t) - \varepsilon
   \ge 0 - \varepsilon = -\varepsilon.
   $$
   Since $\varepsilon > 0$ is arbitrary, $V_p(S, A_2, t) - V_p(S, A_1, t) \ge 0$.

2. **Upper bound ($V_p(A_2) - V_p(A_1) \le A_2 - A_1$):**
   Choose an $\varepsilon$-optimal stopping time $\vartheta_2^\varepsilon \in \mathcal{T}_{[t, T]}$
   for the initial state $A_2$:
   $$
   V_p(S, A_2, t) \le J_p(\vartheta_2^\varepsilon; S, A_2, t) + \varepsilon.
   $$
   Using $\vartheta_2^\varepsilon$ as an admissible stopping time for $A_1$:
   $$
   V_p(S, A_1, t) \ge J_p(\vartheta_2^\varepsilon; S, A_1, t).
   $$
   Subtracting:
   $$
   V_p(S, A_2, t) - V_p(S, A_1, t)
   \le J_p(\vartheta_2^\varepsilon; S, A_2, t) - J_p(\vartheta_2^\varepsilon; S, A_1, t) + \varepsilon
   \le (A_2 - A_1) + \varepsilon.
   $$
   Since $\varepsilon > 0$ is arbitrary, $V_p(S, A_2, t) - V_p(S, A_1, t) \le A_2 - A_1$.

Combining both bounds:
$$
0 \le V_p(S, A_2, t) - V_p(S, A_1, t) \le A_2 - A_1.
$$
Dividing by $S > 0$, and using $\xi_i = A_i/S$ with $u_p(\xi, t) = V_p(S, A, t)/S$:
$$
\boxed{0 \le u_p(\xi_2, t) - u_p(\xi_1, t) \le \xi_2 - \xi_1 \qquad \text{for } \xi_2 > \xi_1.}
$$

### 3.2  Call Option Bounds

The call payoff function $g(a) = (s - a)^+$ is monotone non-increasing and
Lipschitz continuous with constant 1.  For any $a_2 > a_1$ and $s \in \mathbb{R}$:
$$
-(a_2 - a_1) \le (s - a_2)^+ - (s - a_1)^+ \le 0.
$$
Applying this pathwise at stopping time $\vartheta$:
$$
-(A_2 - A_1) \le -\frac{t}{\vartheta}(A_2 - A_1)
             \le \Phi_c(S_\vartheta, A_{2, \vartheta}) - \Phi_c(S_\vartheta, A_{1, \vartheta})
             \le 0.
$$
Discounting and taking expectations under $\mathbb{Q}$:
$$
-(A_2 - A_1) \le J_c(\vartheta; S, A_2, t) - J_c(\vartheta; S, A_1, t) \le 0
\quad \text{for every } \vartheta \in \mathcal{T}_{[t, T]}.
$$

Applying the identical $\varepsilon$-optimal stopping argument:
1. Using an $\varepsilon$-optimal stopping time $\vartheta_2^\varepsilon$ for $A_2$:
   $$
   V_c(S, A_2, t) - V_c(S, A_1, t) \le J_c(\vartheta_2^\varepsilon; A_2) - J_c(\vartheta_2^\varepsilon; A_1) + \varepsilon \le 0 + \varepsilon.
   $$
   Hence $V_c(S, A_2, t) \le V_c(S, A_1, t)$.
2. Using an $\varepsilon$-optimal stopping time $\vartheta_1^\varepsilon$ for $A_1$:
   $$
   V_c(S, A_2, t) - V_c(S, A_1, t) \ge J_c(\vartheta_1^\varepsilon; A_2) - J_c(\vartheta_1^\varepsilon; A_1) - \varepsilon \ge -(A_2 - A_1) - \varepsilon.
   $$
   Hence $V_c(S, A_2, t) - V_c(S, A_1, t) \ge -(A_2 - A_1)$.

Dividing by $S > 0$:
$$
\boxed{-(\xi_2 - \xi_1) \le u_c(\xi_2, t) - u_c(\xi_1, t) \le 0 \qquad \text{for } \xi_2 > \xi_1.}
$$

---

## 4  Proof of Convexity in $\xi$

Let $\lambda \in [0, 1]$, and consider a convex combination of two initial averages:
$$
A_\lambda = \lambda A_1 + (1 - \lambda) A_2.
$$
For any realization of the Brownian path and any stopping time $\vartheta \in [t, T]$:
$$
A_\vartheta(A_\lambda) = \frac{t}{\vartheta} A_\lambda + \frac{1}{\vartheta}\int_t^\vartheta S_s\,ds
                      = \lambda A_\vartheta(A_1) + (1 - \lambda) A_\vartheta(A_2).
$$
The mapping $A \mapsto A_\vartheta(A)$ is strictly **affine**.

Both payoff functions $a \mapsto (a - S_\vartheta)^+$ and $a \mapsto (S_\vartheta - a)^+$
are convex in $a$ (since $z \mapsto z^+$ is convex, and the composition of a convex
function with an affine map is convex).  Therefore, pathwise:
$$
\Phi(S_\vartheta, A_\vartheta(A_\lambda)) \le \lambda \Phi(S_\vartheta, A_\vartheta(A_1)) + (1 - \lambda) \Phi(S_\vartheta, A_\vartheta(A_2)).
$$
Multiplying by $e^{-r(\vartheta - t)} \ge 0$ and taking expectations under $\mathbb{Q}$:
$$
J(\vartheta; S, A_\lambda, t) \le \lambda J(\vartheta; S, A_1, t) + (1 - \lambda) J(\vartheta; S, A_2, t)
\quad \text{for each fixed } \vartheta \in \mathcal{T}_{[t, T]}.
$$
Thus, for every fixed stopping time $\vartheta$, the expected discounted payoff
functional $A \mapsto J(\vartheta; S, A, t)$ is convex.

### Supremum of Convex Functions
A fundamental theorem of convex analysis states that the **pointwise supremum
of any family of convex functions is convex**.

Indeed, for any $\vartheta \in \mathcal{T}_{[t, T]}$:
$$
J(\vartheta; S, A_\lambda, t) \le \lambda J(\vartheta; S, A_1, t) + (1 - \lambda) J(\vartheta; S, A_2, t)
                              \le \lambda V(S, A_1, t) + (1 - \lambda) V(S, A_2, t).
$$
Since this upper bound is independent of $\vartheta$, taking the supremum over
$\vartheta \in \mathcal{T}_{[t, T]}$ on the left-hand side yields:
$$
V(S, \lambda A_1 + (1 - \lambda) A_2, t) \le \lambda V(S, A_1, t) + (1 - \lambda) V(S, A_2, t).
$$
Hence $A \mapsto V(S, A, t)$ is convex.

Dividing by $S > 0$ and setting $\xi_i = A_i / S$:
$$
u(\lambda \xi_1 + (1 - \lambda) \xi_2, t) \le \lambda u(\xi_1, t) + (1 - \lambda) u(\xi_2, t).
$$
$$
\boxed{u(\xi, t) \text{ is convex in } \xi \text{ on } (0, \infty) \text{ for both put and call.}}
$$

---

## 5  Derivative Consequences

Because $u(\xi, t)$ is convex and Lipschitz continuous on $(0, \infty)$ for each $t \in (0, T)$:
1. By Rademacher's theorem, $u(\xi, t)$ is differentiable with respect to $\xi$
   almost everywhere.
2. One-sided derivatives $u_\xi(\xi^-, t)$ and $u_\xi(\xi^+, t)$ exist everywhere,
   are non-decreasing in $\xi$, and satisfy $u_\xi(\xi^-, t) \le u_\xi(\xi^+, t)$.
3. The second derivative $u_{\xi\xi}$ exists almost everywhere and defines a
   non-negative Radon measure in the sense of distributions.

Wherever the classical derivatives exist (and in the sense of one-sided limits
at the free boundaries and payoff kinks):

| Property | Put Option ($u_p$) | Call Option ($u_c$) |
|:---|:---|:---|
| **Value bounds** | $u(\xi, t) \ge (\xi - 1)^+ \ge 0$ | $u(\xi, t) \ge (1 - \xi)^+ \ge 0$ |
| **Monotonicity** | Non-decreasing: $u_\xi \ge 0$ | Non-increasing: $u_\xi \le 0$ |
| **Slope bounds** | $0 \le u_\xi(\xi, t) \le 1$ | $-1 \le u_\xi(\xi, t) \le 0$ |
| **Convexity** | $u_{\xi\xi}(\xi, t) \ge 0$ | $u_{\xi\xi}(\xi, t) \ge 0$ |

At the free boundary $\xi = B_p(t)$, smooth pasting gives $u_\xi(B_p^-, t) = 1$,
which attains the upper slope bound.  For the call at $\xi = B_c(t)$, smooth
pasting gives $u_\xi(B_c^+, t) = -1$, attaining the lower slope bound.

---

## 6  Translation into Front-Fixed Coordinates

We now express these structural bounds in the computational coordinates
used by the Crank–Nicolson solver.

### 6.1  Put Option: $x = \xi / B_p(t)$, $w(x, t) = u(x B_p, t)$

From Derivation 3:
$$
u_\xi = \frac{1}{B_p(t)}\,w_x, \qquad u_{\xi\xi} = \frac{1}{B_p(t)^2}\,w_{xx}.
$$

1. **Slope bounds:**
   Since $0 \le u_\xi \le 1$ and $B_p(t) \ge 1 > 0$:
   $$
   0 \le \frac{1}{B_p} w_x \le 1
   \quad \Longleftrightarrow \quad
   \boxed{0 \le w_x(x, t) \le B_p(t) \quad \text{for } x \in (0, 1).}
   $$
2. **Convexity:**
   Since $u_{\xi\xi} \ge 0$ and $B_p(t)^2 > 0$:
   $$
   \boxed{w_{xx}(x, t) \ge 0 \quad \text{for } x \in (0, 1).}
   $$
   The front-fixed put profile $w(x, t)$ is convex in the computational coordinate $x$.

### 6.2  Call Option: $x = B_c(t) / \xi$, $v(x, t) = u(B_c/x, t)$

From Derivation 3:
$$
u_\xi = -\frac{x^2}{B_c(t)}\,v_x, \qquad u_{\xi\xi} = \frac{x^3}{B_c(t)^2}\bigl(x\,v_{xx} + 2\,v_x\bigr).
$$

1. **Slope bounds:**
   Since $-1 \le u_\xi \le 0$:
   $$
   -1 \le -\frac{x^2}{B_c} v_x \le 0
   \quad \Longleftrightarrow \quad
   0 \le \frac{x^2}{B_c} v_x \le 1.
   $$
   $$
   \boxed{0 \le \frac{x^2}{B_c(t)}\,v_x(x, t) \le 1 \quad \text{for } x \in (0, 1].}
   $$
   Since $x > 0$ and $B_c > 0$, this implies $v_x(x, t) \ge 0$: the transformed
   profile $v(x, t)$ is non-decreasing in $x$ (increasing from $v(0, t) = 0$
   up to $v(1, t) = 1 - B_c$).

2. **Convexity:**
   Since $u_{\xi\xi} \ge 0$ and $x > 0, B_c > 0$:
   $$
   \frac{x^3}{B_c^2}\bigl(x\,v_{xx} + 2\,v_x\bigr) \ge 0
   \quad \Longleftrightarrow \quad
   \boxed{x\,v_{xx}(x, t) + 2\,v_x(x, t) \ge 0 \quad \text{for } x \in (0, 1].}
   $$

> **Crucial Warning: Do NOT impose $v_{xx} \ge 0$ on the call.**
> As established in Milestone 4, the reciprocal map $\xi \mapsto 1/\xi$ has
> non-zero geometric curvature.  The requirement $u_{\xi\xi} \ge 0$ demands only
> $v_{xx} \ge -\frac{2}{x} v_x$.  Because $v_x \ge 0$, the lower bound $-\frac{2}{x} v_x$
> is nonpositive, and strictly negative where $v_x > 0$.  Therefore, the quantity $v_{xx}$ can
> be strictly negative (concave profile in $x$) near $x = 1$ while the true
> option price $u(\xi, t)$ remains strictly convex in $\xi$.  Enforcing $v_{xx} \ge 0$
> would falsely flag valid physical solutions as invalid.

---

## 7  Role in Numerical Verification (Acceptance Checks)

In the future numerical solver pipeline (Methodology §7.2, §8.3; Blueprint V3):

1. **Transfer checks (at $t_h = 0.9T$):** The numerical vectors transferred
   from the penalty grid to the front-fixing grid are tested against structural bounds:
   - **Obstacle non-violation:** $u \ge g - \tau_{\text{tol}}$;
   - **Put slope and convexity:** On the uniform front-fixing grid $x \in [0, 1]$,
     $0 \le \Delta w/\Delta x \le B_p + \tau_{\text{tol}}$ and uniform second differences
     $\Delta^2 w \ge -\tau_{\text{tol}}$;
   - **Call slope and convexity diagnostics:**
     - For the call slope in computational coordinates, $0 \le (x^2 / B_c) v_x \le 1 + \tau_{\text{tol}}$.
     - For the physical convexity diagnostic, omit the singular/degenerate origin $x = 0$,
       map the finite computational grid points $x_i > 0$ to physical similarity coordinates
       $\xi_i = B_c(t) / x_i$, sort them in increasing order of $\xi$, and compute the
       nonuniform secant slopes:
       $$
       d_i = \frac{u_{i+1} - u_i}{\xi_{i+1} - \xi_i}.
       $$
       Convexity in $\xi$ requires these secant slopes to be non-decreasing within tolerance:
       $$
       d_{i+1} - d_i \ge -\tau_{\text{tol}}.
       $$
       Raw second differences in $x$ or on the nonuniform $\xi$ grid are unsuitable for
       verifying call convexity.

2. **Per-level march diagnostics:** At each Crank–Nicolson time level down to $t_{\min}$,
   obstacle residual $e_{\text{FF}}(t_j) = \max_i(g_i - u_i)$ and positivity $\min_i u_i$
   may be monitored.

3. **Status of numerical diagnostic tolerances:** All numerical diagnostic tolerances
   (such as $\tau_{\text{tol}} \sim 10^{-8}$) are provisional and configurable engineering
   parameters. A detected tolerance violation may reflect spatial/temporal discretisation,
   interpolation error, penalty parameter truncation, or floating-point roundoff; it does
   not by itself prove mathematical instability or an invalid formulation.
   *(Note: These numerical diagnostics are documented here for design reference and will be
   implemented only when numerical solvers are constructed.)*
