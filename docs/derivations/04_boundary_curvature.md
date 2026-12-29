# Derivation 4 — Boundary-Curvature Identities for Put and Call

> **Scope.** This document derives the boundary-curvature identities for the
> American floating-strike arithmetic Asian put and call options in both
> the original similarity variable $\xi = A/S$ and the front-fixed coordinate $x$.
> It details the cancellation of the boundary speed, the resulting jump in
> the financial Gamma, and the relationship between coordinate curvature and
> convexity.
>
> **References.** Methodology §4, §5; Blueprint milestone D6.

---

## 1  Regularity Assumptions

Deriving the curvature identities requires establishing a connection between
time derivatives along the free boundary, spatial derivatives across the
boundary, and the continuation PDE.  We adopt the following standard
regularity assumptions (evidence label [A]):

1. **Boundary regularity:** The optimal early-exercise boundary $B(t)$
   ($B_p(t)$ for the put, $B_c(t)$ for the call) is a strictly positive,
   continuously differentiable ($C^1$) curve for $t \in (0, T)$.
2. **Value function regularity:** The continuation value function $u(\xi, t)$
   is $C^1$ in $(\xi, t)$ up to the boundary curve $\xi = B(t)$ from the
   continuation side.
3. **One-sided second derivative limits:** The solution satisfies the reduced
   PDE up to the boundary in the sense of one-sided limits:
   $u_t(B^\pm, t)$, $u_\xi(B^\pm, t)$, and $u_{\xi\xi}(B^\pm, t)$ exist as
   finite one-sided limits from the continuation region:
   - Put: limit from below, $\xi \to B_p(t)^-$.
   - Call: limit from above, $\xi \to B_c(t)^+$.

These assumptions are standard in the mathematical analysis of free-boundary
problems (e.g., Wilmott et al. 1993; Dai & Kwok 2006).  They are not proved
here; the identities derived below are conditional on this regularity.

---

## 2  Derivation of $u_t(B(t), t) = 0$ along the Boundary

### 2.1  Total time derivative along the boundary

Along the free boundary curve $\xi = B(t)$, value matching states that the
option price equals the linear in-the-money payoff branch:
$$
u(B(t), t) = \ell(B(t)),
$$
where:
- **Put:** $\ell_p(\xi) = \xi - 1$, with slope $\ell_p'(\xi) = 1$.
- **Call:** $\ell_c(\xi) = 1 - \xi$, with slope $\ell_c'(\xi) = -1$.

Differentiating both sides with respect to calendar time $t$ along the curve
using the chain rule:
$$
\frac{d}{dt}\bigl[u(B(t), t)\bigr]
= u_\xi(B(t)^\pm, t)\,B'(t) + u_t(B(t)^\pm, t).
$$
Differentiating the right-hand side:
$$
\frac{d}{dt}\bigl[\ell(B(t))\bigr]
= \ell'(B(t))\,B'(t).
$$

Equating the two expressions:
$$
u_\xi(B(t)^\pm, t)\,B'(t) + u_t(B(t)^\pm, t) = \ell'(B(t))\,B'(t).
$$

### 2.2  Application of smooth pasting

The smooth-pasting condition guarantees that the continuation slope matches
the payoff slope at the boundary:
$$
u_\xi(B(t)^\pm, t) = \ell'(B(t)).
$$

Substituting this into the total derivative identity:
$$
\ell'(B(t))\,B'(t) + u_t(B(t)^\pm, t) = \ell'(B(t))\,B'(t).
$$
The boundary-velocity terms $\ell'(B(t))\,B'(t)$ cancel out completely:
$$
\boxed{u_t(B(t)^\pm, t) = 0.}
$$

> **Key insight.** The time derivative $u_t$ (evaluated at fixed average-to-spot
> ratio $\xi = A/S$) vanishes identically at the moving free boundary.  This holds
> for both the put and the call, regardless of the boundary velocity $B'(t)$.

---

## 3  Curvature Identities in Original Similarity Coordinates

### 3.1  General formulation

Recall the 1D reduced continuation PDE from Derivation 1:
$$
u_t + \tfrac{1}{2}\sigma^2\xi^2 u_{\xi\xi} + b(\xi, t)\,u_\xi = 0,
\qquad b(\xi, t) = \frac{1 - \xi}{t} - r\xi.
$$

Evaluating this PDE at the boundary $\xi = B(t)$ in the one-sided limit from
the continuation region, and substituting $u_t(B^\pm, t) = 0$:
$$
\tfrac{1}{2}\sigma^2 B(t)^2 u_{\xi\xi}(B^\pm, t) + b(B(t), t)\,u_\xi(B^\pm, t) = 0.
$$

Solving for $B(t)^2 u_{\xi\xi}(B^\pm, t)$:
$$
B(t)^2 u_{\xi\xi}(B^\pm, t) = -\frac{2}{\sigma^2}\,b(B(t), t)\,u_\xi(B^\pm, t).
$$

### 3.2  Put option curvature identity

For the put option, $\xi \to B_p(t)^-$.
- Smooth pasting: $u_\xi(B_p^-, t) = 1$.
- Drift: $b(B_p, t) = \dfrac{1 - B_p}{t} - r B_p$.

Substituting these into the general formula:
$$
B_p^2\,u_{\xi\xi}(B_p^-, t)
= -\frac{2}{\sigma^2}\left(\frac{1 - B_p}{t} - r B_p\right)(1)
= \frac{2}{\sigma^2}\left(\frac{B_p - 1}{t} + r B_p\right).
$$

$$
\boxed{
B_p(t)^2\,u_{\xi\xi}(B_p^-, t) = \frac{2}{\sigma^2}\left[\frac{B_p(t) - 1}{t} + r\,B_p(t)\right].
}
$$

Because $B_p(t) \ge 1$ and $r \ge 0$, the bracketed expression is strictly
non-negative:
$$
\frac{B_p - 1}{t} + r B_p \ge 0 \implies u_{\xi\xi}(B_p^-, t) \ge 0.
$$

### 3.3  Call option curvature identity

For the call option, $\xi \to B_c(t)^+$.
- Smooth pasting: $u_\xi(B_c^+, t) = -1$.
- Drift: $b(B_c, t) = \dfrac{1 - B_c}{t} - r B_c$.

Substituting these into the general formula:
$$
B_c^2\,u_{\xi\xi}(B_c^+, t)
= -\frac{2}{\sigma^2}\left(\frac{1 - B_c}{t} - r B_c\right)(-1)
= \frac{2}{\sigma^2}\left(\frac{1 - B_c}{t} - r B_c\right).
$$

$$
\boxed{
B_c(t)^2\,u_{\xi\xi}(B_c^+, t) = \frac{2}{\sigma^2}\left[\frac{1 - B_c(t)}{t} - r\,B_c(t)\right].
}
$$

Because the necessary call bound gives $B_c(t) \le \dfrac{1}{1 + rt}$,
the bracketed expression is also non-negative:
$$
\frac{1 - B_c}{t} - r B_c \ge 0 \implies u_{\xi\xi}(B_c^+, t) \ge 0.
$$

---

## 4  Curvature Identities in Front-Fixed Coordinates

We now transform the second-derivative identities into boundary conditions
for the computational variables $w(x, t)$ and $v(x, t)$ at $x = 1$.

### 4.1  Put option: $w_{xx}(1, t)$

Recall the Landau coordinate $x = \xi / B_p(t)$ and $w(x, t) = u(x B_p, t)$.
From Derivation 3:
$$
u_{\xi\xi} = \frac{1}{B_p^2}\,w_{xx}.
$$
Evaluating at $\xi = B_p(t)$, which corresponds to $x = 1$:
$$
B_p^2\,u_{\xi\xi}(B_p^-, t) = B_p^2\left(\frac{w_{xx}(1, t)}{B_p^2}\right) = w_{xx}(1, t).
$$
Equating this with the identity from §3.2 gives:
$$
\boxed{
w_{xx}(1, t) = \frac{2}{\sigma^2}\left[\frac{B_p(t) - 1}{t} + r\,B_p(t)\right].
}
$$

### 4.2  Call option: $v_{xx}(1, t)$

Recall the reciprocal coordinate $x = B_c(t)/\xi$ and $v(x, t) = u(B_c/x, t)$.
From Derivation 3, transforming the second derivative through the curved map
$\xi \mapsto 1/\xi$ produced an extra first-derivative term:
$$
u_{\xi\xi} = \frac{x^4}{B_c^2}\,v_{xx} + \frac{2 x^3}{B_c^2}\,v_x
           = \frac{x^3}{B_c^2}\bigl(x\,v_{xx} + 2\,v_x\bigr).
$$
Evaluating at $x = 1$ ($\xi = B_c$):
$$
u_{\xi\xi}(B_c^+, t) = \frac{1}{B_c^2}\bigl(v_{xx}(1, t) + 2\,v_x(1, t)\bigr).
$$
Multiply by $B_c^2$:
$$
B_c^2\,u_{\xi\xi}(B_c^+, t) = v_{xx}(1, t) + 2\,v_x(1, t).
$$
Now substitute smooth pasting $v_x(1, t) = B_c(t)$ and the identity from §3.3:
$$
v_{xx}(1, t) + 2\,B_c(t) = \frac{2}{\sigma^2}\left[\frac{1 - B_c(t)}{t} - r\,B_c(t)\right].
$$
Subtracting $2 B_c(t)$ yields:
$$
\boxed{
v_{xx}(1, t) = \frac{2}{\sigma^2}\left[\frac{1 - B_c(t)}{t} - r\,B_c(t)\right] - 2\,B_c(t).
}
$$

> **The extra term $-2 B_c$.** The negative offset $-2 B_c$ arises directly from
> the nonlinearity of the reciprocal transformation $x = B_c / \xi$.  It reflects
> the geometric curvature of the reciprocal mapping.

---

## 5  Independent Derivation from Transformed PDEs

To verify consistency, we now derive $w_{xx}(1, t)$ and $v_{xx}(1, t)$
independently, starting directly from the transformed PDEs on $x \in (0, 1)$.

### 5.1  Time derivatives at the fixed spatial boundary $x = 1$

> **Critical distinction.**
> - In original coordinates, $\xi = B(t)$ is a moving point.  As shown in §2,
>   $\left.u_t\right|_\xi(B(t), t) = 0$.
> - In front-fixed coordinates, $x = 1$ is a **fixed spatial point**.  However,
>   the Dirichlet boundary value assigned at $x = 1$ is time-dependent:
>   $w(1, t) = B_p(t) - 1$ and $v(1, t) = 1 - B_c(t)$.
>   Therefore, the time derivative of the solution *at fixed $x = 1$* is possibly non-zero:
>   $$
>   w_t(1, t) = \frac{\partial}{\partial t}\bigl[B_p(t) - 1\bigr] = B_p'(t),
>   $$
>   $$
>   v_t(1, t) = \frac{\partial}{\partial t}\bigl[1 - B_c(t)\bigr] = -B_c'(t).
>   $$

### 5.2  Put option transformed PDE at $x = 1$

The transformed put PDE is:
$$
w_t + \tfrac{1}{2}\sigma^2 x^2 w_{xx} + c_p(x, t)\,w_x = 0,
$$
where
$$
c_p(x, t) = \frac{1}{t B_p} - x\left(\frac{1}{t} + r + \frac{B_p'}{B_p}\right).
$$
Evaluate at $x = 1$, using $w_t(1, t) = B_p'$ and smooth pasting $w_x(1, t) = B_p$:
$$
B_p' + \tfrac{1}{2}\sigma^2 (1)^2 w_{xx}(1, t) + c_p(1, t)\,B_p = 0.
$$
Compute $c_p(1, t)\,B_p$:
$$
c_p(1, t)\,B_p = \left[\frac{1}{t B_p} - \left(\frac{1}{t} + r + \frac{B_p'}{B_p}\right)\right] B_p
              = \frac{1}{t} - \frac{B_p}{t} - r B_p - B_p'
              = \frac{1 - B_p}{t} - r B_p - B_p'.
$$
Substitute this into the PDE:
$$
B_p' + \tfrac{1}{2}\sigma^2 w_{xx}(1, t) + \frac{1 - B_p}{t} - r B_p - B_p' = 0.
$$
The boundary speed $B_p'$ cancels with $-B_p'$:
$$
\tfrac{1}{2}\sigma^2 w_{xx}(1, t) = -\left(\frac{1 - B_p}{t} - r B_p\right)
                                 = \frac{B_p - 1}{t} + r B_p.
$$
Multiplying by $2/\sigma^2$:
$$
w_{xx}(1, t) = \frac{2}{\sigma^2}\left[\frac{B_p - 1}{t} + r B_p\right].
$$
This reproduces §4.1 identically.

### 5.3  Call option transformed PDE at $x = 1$

The transformed call PDE is:
$$
v_t + \tfrac{1}{2}\sigma^2 x^2 v_{xx} + c_c(x, t)\,v_x = 0,
$$
where
$$
c_c(x, t) = (\sigma^2 + r)\,x + \frac{x - x^2/B_c}{t} + x\,\frac{B_c'}{B_c}.
$$
Evaluate at $x = 1$, using $v_t(1, t) = -B_c'$ and smooth pasting $v_x(1, t) = B_c$:
$$
-B_c' + \tfrac{1}{2}\sigma^2 (1)^2 v_{xx}(1, t) + c_c(1, t)\,B_c = 0.
$$
Compute $c_c(1, t)\,B_c$:
$$
c_c(1, t)\,B_c = \left[(\sigma^2 + r) + \frac{1 - 1/B_c}{t} + \frac{B_c'}{B_c}\right] B_c
              = (\sigma^2 + r) B_c + \frac{B_c - 1}{t} + B_c'.
$$
Substitute this into the PDE:
$$
-B_c' + \tfrac{1}{2}\sigma^2 v_{xx}(1, t) + (\sigma^2 + r) B_c + \frac{B_c - 1}{t} + B_c' = 0.
$$
The boundary speed $-B_c'$ cancels with $+B_c'$:
$$
\tfrac{1}{2}\sigma^2 v_{xx}(1, t) + \sigma^2 B_c + r B_c - \frac{1 - B_c}{t} = 0,
$$
$$
\tfrac{1}{2}\sigma^2 v_{xx}(1, t) = \frac{1 - B_c}{t} - r B_c - \sigma^2 B_c.
$$
Multiplying by $2/\sigma^2$:
$$
v_{xx}(1, t) = \frac{2}{\sigma^2}\left[\frac{1 - B_c}{t} - r B_c\right] - 2 B_c.
$$
This reproduces §4.2 identically.

---

## 6  Connection to Financial Gamma and Exercise-Side Curvature

### 6.1  Gamma definition and exercise-branch curvature

In financial terms, Gamma measures the convexity of the option value with
respect to the underlying asset:
$$
\Gamma \equiv \frac{\partial^2 V}{\partial S^2}.
$$
From Derivation 1, the similarity reduction gives:
$$
\Gamma(S, A, t) = \frac{\xi^2}{S}\,u_{\xi\xi}(\xi, t).
$$

On the exercise side of the free boundary, the option is exercised and
its value equals the intrinsic linear payoff:
- **Put exercise region ($\xi \ge B_p$):**
  $V(S, A, t) = A - S$.  Differentiating twice with respect to $S$:
  $$
  \frac{\partial^2}{\partial S^2}(A - S) = 0 \implies \Gamma_{\text{ex}} = 0.
  $$
- **Call exercise region ($\xi \le B_c$):**
  $V(S, A, t) = S - A$.  Differentiating twice with respect to $S$:
  $$
  \frac{\partial^2}{\partial S^2}(S - A) = 0 \implies \Gamma_{\text{ex}} = 0.
  $$

On the exercise branch, Gamma is identically zero for both options.

### 6.2  Jump discontinuity across the free boundary

As the free boundary is approached from the continuation region:
$$
\Gamma_{\text{cont}}(B(t)^\pm, t)
= \frac{B(t)^2\,u_{\xi\xi}(B^\pm, t)}{S}
\ge 0.
$$

Substituting the curvature identities:
- **Put option:**
  $$
  \Gamma(B_p^-, t) = \frac{2}{\sigma^2 S}\left[\frac{B_p - 1}{t} + r B_p\right] \ge 0.
  $$
- **Call option:**
  $$
  \Gamma(B_c^+, t) = \frac{2}{\sigma^2 S}\left[\frac{1 - B_c}{t} - r B_c\right] \ge 0.
  $$

Across the optimal exercise boundary $\xi = B(t)$:
1. The option price $V$ is continuous (value matching).
2. The Delta $\Delta = \partial V/\partial S$ is continuous (smooth pasting).
3. The Gamma $\Gamma = \partial^2 V/\partial S^2$ exhibits a jump discontinuity:
   $$
   [\Gamma]_B \equiv \Gamma_{\text{cont}} - \Gamma_{\text{ex}} = \frac{B(t)^2\,u_{\xi\xi}(B^\pm, t)}{S} \ge 0.
   $$

> **Non-negativity vs. strict positivity.** The established necessary bounds
> ($B_p(t) \ge 1$ and $B_c(t) \le 1/(1+rt)$) establish non-negativity of the
> curvature brackets, ensuring $[\Gamma]_B \ge 0$.  Strict positivity
> $[\Gamma]_B > 0$ requires the corresponding bracket to be strictly positive
> (for instance, $B_p > 1$ or $r > 0$ for the put; $B_c < 1/(1+rt)$ for the call).
> The established non-strict boundary bounds alone do not prove strict positivity.

---

## 7  Convexity in $\xi$ vs. Sign of $v_{xx}$ for the Call

In original coordinates, the option price $V(S, A, t)$ is convex in $(S, A)$,
implying that $u(\xi, t)$ is convex in $\xi$:
$$
u_{\xi\xi}(\xi, t) \ge 0 \quad \text{for all } \xi > 0.
$$

Does convexity of $u$ in $\xi$ require that the transformed call solution
$v(x, t)$ be convex in the computational coordinate $x$ ($v_{xx} \ge 0$)?
**No.**

Recall the transformation of $u_{\xi\xi}$:
$$
u_{\xi\xi} = \frac{x^3}{B_c^2}\bigl(x\,v_{xx} + 2\,v_x\bigr).
$$
Since $x > 0$ and $B_c > 0$, $u_{\xi\xi} \ge 0$ requires only:
$$
x\,v_{xx} + 2\,v_x \ge 0
\quad \Longleftrightarrow \quad
v_{xx} \ge -\frac{2}{x}\,v_x.
$$
For the call, $v_x > 0$ in the continuation region (with $v_x(1, t) = B_c > 0$).
Therefore, the lower bound $-\frac{2}{x} v_x$ is strictly negative!

In particular, at $x = 1$:
$$
v_{xx}(1, t) = \frac{2}{\sigma^2}\left[\frac{1 - B_c}{t} - r B_c\right] - 2\,B_c.
$$
If $\sigma^2 B_c > \frac{1 - B_c}{t} - r B_c$, then:
$$
v_{xx}(1, t) < 0.
$$
The transformed profile $v(x, t)$ can be **strictly concave in $x$** near $x = 1$,
even while the original financial option price $u(\xi, t)$ is strictly convex in $\xi$.
This is a standard feature of nonlinear coordinate inversions ($x \propto 1/\xi$).

---

## 8  Role as Consistency Diagnostics

These boundary-curvature identities are derived consequences of:
1. Value matching;
2. Smooth pasting; and
3. The continuation PDE.

They are **conditional consistency relations**, not independent boundary
conditions.  Imposing them as boundary conditions during time stepping would
overdetermine the numerical scheme (which already enforces value matching
and determines $B(t)$ from smooth pasting).

Instead, they serve two vital verification roles in the solver:
1. **Transfer diagnostic (Methodology §7):** When transferring the numerical
   profile from the penalty stage to the front-fixing stage at $t_h = 0.9T$,
   the numerical second derivative is compared against this analytical curvature
   to verify that the profile is smooth and unperturbed.
2. **Per-level march diagnostic (Methodology §8.4):** At each time level of the
   front-fixing march, the finite-difference curvature residual
   $$
   \frac{2 w_N - 5 w_{N-1} + 4 w_{N-2} - w_{N-3}}{\Delta x^2} - w_{xx}(1, t_j)
   $$
   is recorded to monitor discretisation accuracy and detect oscillations.
