# Derivation 2 — American Obstacle Problem and Free-Boundary Formulations

> **Scope.** This document formulates the American early-exercise
> constraints for floating-strike arithmetic Asian put and call options,
> and derives the separate free-boundary problems.  It builds on the 1D
> reduced PDE from Derivation 1.
>
> Front-fixing transformations and boundary-curvature identities are
> deferred to a later step.
>
> **References.** Methodology §1, §4; Blueprint milestones D3, D6–D7.

---

## 1  Exercise payoffs

### 1.1  Original payoffs (in terms of $S$ and $A$)

The holder of a **floating-strike** (average-strike) option can
exercise at any stopping time $\vartheta \in [t, T]$ and receive:

| Option | Payoff $\Phi(S, A)$ |
|--------|---------------------|
| Put    | $(A - S)^+$         |
| Call   | $(S - A)^+$         |

Both payoffs are homogeneous of degree one in $(S, A)$, which is what
permitted the reduction $V = S\,u(\xi, t)$ with $\xi = A/S$.

### 1.2  Reduced payoffs (in terms of $\xi$)

Since $V = S\,u(\xi, t)$ and $\Phi = S\,g(\xi)$, the reduced
(normalised) payoffs are:

| Option | Reduced payoff $g(\xi)$     | Linear in-the-money branch |
|--------|-----------------------------|----------------------------|
| Put    | $g_p(\xi) = (\xi - 1)^+$   | $\ell_p(\xi) = \xi - 1$ for $\xi > 1$ |
| Call   | $g_c(\xi) = (1 - \xi)^+$   | $\ell_c(\xi) = 1 - \xi$ for $\xi < 1$ |

Both payoffs have a kink at $\xi = 1$ and are zero on one side.

### 1.3  Terminal condition

At expiry $t = T$, the option is worth its exercise value:

$$
u(\xi, T) = g(\xi).
$$

---

## 2  Optimal stopping interpretation

The American option value is the optimal stopping value:

$$
V(S, A, t)
= \sup_{\vartheta \in [t, T]}
  \mathbb{E}^{\mathbb{Q}}\!\left[
    e^{-r(\vartheta - t)}\,\Phi(S_\vartheta, A_\vartheta)
    \;\middle|\; S_t = S,\; A_t = A
  \right],
\qquad t > 0.
$$

The supremum is over all $[t, T]$-valued stopping times.  In the
reduced variable the value is $u(\xi, t) = V(S, A, t) / S$, and the
optimal stopping structure carries over to $u$.

Two consequences used below:

1. The option is **never worth less than immediate exercise**:
   $u(\xi, t) \ge g(\xi)$ for all $\xi > 0$ and $0 < t \le T$.

2. The discounted value $e^{-rt}\,V$ is a **$\mathbb{Q}$-supermartingale**.
   In the continuation region (where the holder does not exercise),
   $e^{-rt}\,V$ is a martingale and the PDE $\mathcal{L}_2 V = 0$ holds.
   In the exercise region, $V = \Phi$ and the PDE inequality
   $\mathcal{L}_2 V \le 0$ holds (the discounted value decreases in
   expectation — waiting would be suboptimal).

---

## 3  Obstacle inequalities and complementarity

### 3.1  The two inequalities

Combining the PDE and the exercise constraint:

| Inequality | Meaning |
|------------|---------|
| $u \ge g$ | The option is never worth less than its exercise value. |
| $-u_t - \mathcal{L}\,u \ge 0$ | The discounted value is a supermartingale; holding on never increases the expected discounted payoff beyond the value. |

Here $\mathcal{L}\,u = \tfrac{1}{2}\sigma^2\xi^2 u_{\xi\xi}
+ b(\xi,t)\,u_\xi$ is the reduced spatial operator from Derivation 1.

### 3.2  Sign justification

- **$u \ge g$** follows from the fact that exercising immediately is
  one feasible stopping strategy, and the supremum over all strategies
  is at least as large.

- **$-u_t - \mathcal{L}\,u \ge 0$** is the supermartingale property
  of $e^{-rt}V$ expressed in terms of $u$.  In the 2D formulation,
  $\mathcal{L}_2 V \le 0$ everywhere (with equality in the
  continuation region).  After the similarity reduction, dividing by
  $S > 0$ preserves the direction of the inequality.  The sign
  convention follows the methodology: $u_t + \mathcal{L}\,u = 0$ in
  continuation, so $-u_t - \mathcal{L}\,u = 0$ there, and
  $-u_t - \mathcal{L}\,u \ge 0$ in the exercise region.

### 3.3  Complementarity condition

The two inequalities are **complementary**: at every point, at least
one of them is binding.  In the reduced variable:

$$
\boxed{
\min\bigl\{
  -u_t - \mathcal{L}\,u,\;\;
  u - g
\bigr\} = 0,
\qquad
u(\xi, T) = g(\xi).
}
$$

- Where $u > g$ (continuation region): the first factor must be zero,
  giving the PDE $u_t + \mathcal{L}\,u = 0$.
- Where $u = g$ (exercise region): the second factor is zero, and the
  PDE inequality $-u_t - \mathcal{L}\,u \ge 0$ holds.

The two regions partition the domain $\{(\xi, t) : \xi > 0,\;
0 < t < T\}$.

---

## 4  Continuation and exercise regions

### 4.1  Put ($g_p = (\xi - 1)^+$)

| Region | Description |
|--------|-------------|
| Exercise | $\xi \ge \xi_p^*(t)$, where $u = \xi - 1$ |
| Continuation | $0 \le \xi < \xi_p^*(t)$ (bounded) |

The exercise region lies to the **right** of the boundary because
the put payoff $(\xi - 1)^+$ is positive for large $\xi$ (high
$A/S$), and waiting becomes suboptimal when $A$ is sufficiently above
$S$.

### 4.2  Call ($g_c = (1 - \xi)^+$)

| Region | Description |
|--------|-------------|
| Exercise | $\xi \le \xi_c^*(t)$, where $u = 1 - \xi$ |
| Continuation | $\xi > \xi_c^*(t)$ (unbounded) |

The exercise region lies to the **left** of the boundary because the
call payoff $(1 - \xi)^+$ is positive for small $\xi$ (low $A/S$),
and waiting becomes suboptimal when $S$ is sufficiently above $A$.

> **Note.** The single-boundary structure for each option is an
> established characterisation adopted from Dai and Kwok (2006) and
> Bokes and Ševčovič (2011).  Each option is characterised by a single
> monotonic free-boundary curve separating the continuation and exercise
> regions.

---

## 5  Value matching and smooth pasting

### 5.1  Regularity assumption

> We assume that, for $0 < t < T$, the exercise boundary is a
> continuous curve and the value function $u(\xi, t)$ is $C^1$ in
> $\xi$ across the boundary.  This is standard for free-boundary
> problems of this type but is not proved here; it is taken as a
> modelling assumption (evidence label [A] in the methodology).

### 5.2  Conditions at the boundary

Under the regularity assumption, the following conditions hold at
$\xi = \xi_p^*(t)$ (put) and $\xi = \xi_c^*(t)$ (call):

**Value matching** — the option value equals the exercise value at
the boundary (continuity of $u$):

| Option | Value matching |
|--------|---------------|
| Put | $u\bigl(\xi_p^*(t),\, t\bigr) = \xi_p^*(t) - 1$ |
| Call | $u\bigl(\xi_c^*(t),\, t\bigr) = 1 - \xi_c^*(t)$ |

**Smooth pasting** — the first derivative of $u$ matches that of the
payoff at the boundary (continuity of $u_\xi$):

| Option | Smooth pasting |
|--------|---------------|
| Put | $u_\xi\bigl(\xi_p^{*-},\, t\bigr) = 1$ |
| Call | $u_\xi\bigl(\xi_c^{*+},\, t\bigr) = -1$ |

The superscripts ${}^-$ and ${}^+$ indicate the limit from the
continuation side.

---

## 6  Necessary bounds on the exercise boundaries

### 6.1  Approach

In the exercise region, the complementarity condition requires the PDE
inequality $-u_t - \mathcal{L}\,u \ge 0$.  Since $u = g$ there and
$g$ does not depend on $t$, this reduces to $\mathcal{L}\,g \le 0$.

The payoff $g$ has a kink at $\xi = 1$, so $\mathcal{L}\,g$ is only
meaningful on the linear in-the-money branch, away from the kink.  We
do **not** differentiate through the kink.

### 6.2  Reduced operator on the linear branches

On the in-the-money branch, the payoff is linear:
$g'' = 0$, so the diffusion term $\tfrac{1}{2}\sigma^2\xi^2 g''$
vanishes.  Only the convection term $b(\xi, t)\,g'$ survives.

**Put branch** ($\xi > 1$): $\ell_p(\xi) = \xi - 1$, $\ell_p' = 1$,
$\ell_p'' = 0$.

$$
\mathcal{L}\,\ell_p
= b(\xi, t) \cdot 1
= \frac{1 - \xi}{t} - r\,\xi.
$$

**Call branch** ($\xi < 1$): $\ell_c(\xi) = 1 - \xi$, $\ell_c' = -1$,
$\ell_c'' = 0$.

$$
\mathcal{L}\,\ell_c
= b(\xi, t) \cdot (-1)
= -\frac{1 - \xi}{t} + r\,\xi
= \frac{\xi - 1}{t} + r\,\xi.
$$

### 6.3  Deriving the bounds

The exercise-region condition $\mathcal{L}\,g \le 0$ must hold at
every point where exercise is optimal.  Additionally, exercise is
only optimal where the payoff is positive.

**Put bound.**

We need $\mathcal{L}\,\ell_p \le 0$ for $\xi > 1$:

$$
\frac{1 - \xi}{t} - r\,\xi \le 0
\quad\Longleftrightarrow\quad
1 - \xi \le r\,\xi\,t
\quad\Longleftrightarrow\quad
\xi \ge \frac{1}{1 + rt}.
$$

Since $1/(1 + rt) \le 1$ for $r \ge 0$ and $t > 0$, and the payoff
is positive only for $\xi > 1$, the **binding requirement** is that
the payoff be positive:

$$
\boxed{\xi_p^*(t) \ge 1.}
$$

The inequality $\mathcal{L}\,\ell_p \le 0$ is automatically satisfied
for all $\xi \ge 1$, because at $\xi = 1$ we get $-r \le 0$ and the
expression is decreasing in $\xi$.

**Call bound.**

We need $\mathcal{L}\,\ell_c \le 0$ for $\xi < 1$:

$$
\frac{\xi - 1}{t} + r\,\xi \le 0
\quad\Longleftrightarrow\quad
\xi\!\left(\frac{1}{t} + r\right) \le \frac{1}{t}
\quad\Longleftrightarrow\quad
\xi \le \frac{1}{1 + rt}.
$$

Here the positive-payoff condition $\xi < 1$ is *not* the binding
constraint.  The tighter requirement is:

$$
\boxed{\xi_c^*(t) \le \frac{1}{1 + rt}.}
$$

This bound is strictly less than $1$ for $r > 0$ and $t > 0$.

### 6.4  Summary of bounds

| Option | Necessary bound on $B(t)$ | Source |
|--------|---------------------------|--------|
| Put | $\xi_p^*(t) \ge 1$ | Positive payoff; $\mathcal{L}\,\ell_p \le 0$ is automatic for $\xi \ge 1$. |
| Call | $\xi_c^*(t) \le 1/(1 + rt)$ | $\mathcal{L}\,\ell_c \le 0$ requires $\xi \le 1/(1+rt)$. |

> **What these bounds establish.** They are *necessary* conditions: if
> a point lies in the exercise region, it must satisfy the bound.
> Equivalently, the boundary itself must lie on the correct side of
> the bound.  They do not, by themselves, prove that exercise *is*
> optimal at the bound.

---

## 7  Expiry limits

### 7.1  Distinction between terminal condition and boundary limits

It is essential to distinguish between two distinct concepts:
1. **The terminal condition** $u(\xi, T) = g(\xi)$: at expiry $t = T$,
   the contract terminates and its value equals the payoff $g(\xi)$
   everywhere across the spatial domain $\xi > 0$.  This identity holds
   throughout the domain by definition of expiry, regardless of continuation
   or exercise classifications.
2. **The limit of the optimal exercise boundary as $t \to T^-$**:
   $\xi^*(T^-) = \lim_{t \to T^-} \xi^*(t)$.  This describes the
   asymptotic location approached by the free boundary separating the
   continuation and stopping regions as time approaches expiry from below.

The terminal payoff and its in-the-money support alone do not establish
the limiting free-boundary position.  Furthermore, the necessary bounds
derived in §6 ($\xi_p^*(t) \ge 1$ and $\xi_c^*(t) \le 1/(1+rt)$) merely
delimit where early exercise can be viable; they do not by themselves
prove that the actual optimal boundaries attain these bounds in the limit
$t \to T^-$.

### 7.2  Referenced expiry limits

The limiting boundary positions as $t \to T^-$ are established in the
literature as referenced results:

| Option | Expiry limit $\xi^*(T^-)$ | Reference |
|--------|--------------------------|-----------|
| Put | $\xi_p^*(T^-) = 1$ | Bokes & Ševčovič (2011), Table 3 ($q=0$) |
| Call | $\xi_c^*(T^-) = \dfrac{1}{1 + rT}$ | Bokes & Ševčovič (2011), Corollary 3.1 & Table 3 ($q=0$) |

**Citation.** Bokes, T. and Ševčovič, D. (2011). *Early exercise boundary
for American type of floating strike Asian option and its numerical
approximation.* Applied Mathematical Finance 18(5), 367–394; arXiv preprint:
[https://arxiv.org/pdf/0912.1321](https://arxiv.org/pdf/0912.1321).

In Corollary 3.1 and Table 3 of Bokes & Ševčovič (2011), the limiting
positions are derived via local asymptotic analysis of the integral
formulation of the free boundary.  Under zero dividend yield ($q = 0$),
their transformed similarity coordinates map directly to:
- $\xi_p^*(T^-) = 1$ (the put boundary touches the payoff kink at expiry).
- $\xi_c^*(T^-) = \dfrac{1}{1 + rT}$ (the call boundary terminates strictly below the kink for $r > 0$).

This document does not claim to independently prove these limits.  The
algebraic bounds of §6 demonstrate that $\xi_c^*(t) \le 1/(1+rt)$ is
necessary for $\mathcal{L}\ell_c \le 0$, but the fact that the boundary
asymptotically hits $1/(1+rT)$ as $t \to T^-$ is taken strictly as a
referenced result [L].

### 7.3  Special case $r = 0$

When $r = 0$:
- The put expiry limit remains $\xi_p^*(T^-) = 1$.
- The call expiry limit becomes $\xi_c^*(T^-) = 1/(1 + 0) = 1$.
  Both boundaries therefore terminate at the payoff kink $\xi = 1$ in the
  zero-interest-rate limit.

---

## 8  Why early exercise of the call is non-trivial with $q = 0$

For a standard vanilla call on a non-dividend-paying stock, early
exercise is never optimal.  The situation here is different.

The call bound $\xi_c^*(t) \le 1/(1 + rt) < 1$ (for $r > 0$) shows
that $\mathcal{L}\,\ell_c < 0$ strictly for small $\xi$, so the
PDE operator makes the exercise region viable.  Intuitively: while
the holder waits, the running average $A$ drifts towards $S$ at rate
$(S - A)/t$, which erodes the payoff $S - A$.  This erosion can make
early exercise optimal even without dividends.

---

## 9  Algebraic verification

The symbolic script
[`derivations/check_obstacle_algebra.py`](../../derivations/check_obstacle_algebra.py)
verifies:

1. The reduced spatial operator $\mathcal{L}$ applied to each payoff's
   linear in-the-money branch (not through the kink).
2. The algebra that produces the necessary exercise-boundary bounds.

This checks that the expressions in §6.2–6.3 are correct.  It does not
verify the financial interpretation of the complementarity condition,
the regularity assumption behind smooth pasting, or the single-boundary
structure — those are modelling assumptions.

---

## 10  What is deferred

The following are **not** covered in this document and are left for
subsequent milestones:

- Front-fixing transformations (Landau for the put, reciprocal for the
  call) and their coefficient derivations.
- Boundary-curvature identities.
- Slope bounds and convexity of $u$ in $\xi$.
- Inception identities.
- Edge and far-field boundary conditions for the numerical domain.
