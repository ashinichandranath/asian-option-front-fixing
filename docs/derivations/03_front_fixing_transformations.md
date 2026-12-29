# Derivation 3 — Front-Fixing Transformations for Put and Call

> **Scope.** This document derives the front-fixing coordinate transformations
> that map the time-dependent continuation domains onto the fixed unit interval
> $x \in (0, 1)$ for both the American floating-strike arithmetic Asian put
> and call options.
>
> **References.** Methodology §5; Blueprint milestones D4, D5, D6.

---

## 1  Motivation and Objectives

In the similarity variable $\xi = A/S$, the continuation region for each
option is bounded on one side by an unknown, time-varying optimal
early-exercise boundary:
- **Put:** $0 < \xi < \xi_p^*(t)$ (bounded spatial domain).
- **Call:** $\xi_c^*(t) < \xi < \infty$ (unbounded spatial domain).

In a free-boundary formulation on a fixed $\xi$-grid, tracking the boundary
requires interpolation across moving grid cells.  **Front-fixing** transforms
the spatial coordinate so that the free boundary is immobilized at $x = 1$
for all $t < T$:
1. The free boundary becomes a fixed computational coordinate line $x = 1$.
2. The smooth-pasting condition determines the boundary position $B(t)$ as an
   explicit algebraic root-finding problem at each time step.
3. The PDE acquires an additional convective velocity proportional to the
   boundary speed $B'(t)$, rendering the transformed PDE nonlinear in $B$.

Throughout this derivation, we denote the free boundaries by:
$$
B_p(t) \equiv \xi_p^*(t), \qquad B_c(t) \equiv \xi_c^*(t).
$$
We treat $B_p(t)$ and $B_c(t)$ as positive, continuously differentiable ($C^1$)
functions of calendar time $t \in (0, T)$.  These algebraic transformations
do not establish their existence or regularity; those are taken as modeling
assumptions.

Recall the 1D reduced continuation PDE from Derivation 1:
$$
u_t + \tfrac{1}{2}\sigma^2\xi^2 u_{\xi\xi} + b(\xi,t)\,u_\xi = 0,
\qquad b(\xi,t) = \frac{1 - \xi}{t} - r\xi.
$$

---

## 2  Put Option: Standard Landau Transformation

### 2.1  Coordinate mapping

For the put option, the continuation region is $0 < \xi < B_p(t)$, with
$B_p(t) \ge 1$.  We define the standard Landau coordinate:
$$
x = \frac{\xi}{B_p(t)}, \qquad \xi = x\,B_p(t).
$$
The transformed solution is:
$$
w(x, t) = u(x\,B_p(t), t) \quad \Longleftrightarrow \quad u(\xi, t) = w\!\left(\frac{\xi}{B_p(t)}, t\right).
$$

**Domain mapping:**
- As $\xi \to 0^+$, $x \to 0^+$.
- As $\xi \to B_p(t)^-$, $x \to 1^-$.
- The bounded interval $(0, B_p(t))$ maps bijectively onto $(0, 1)$ for every $t > 0$.

### 2.2  Chain-rule derivatives

Let $x(\xi, t) = \xi / B_p(t)$.  Using the chain rule for $u(\xi, t) = w(x(\xi, t), t)$:

1. **Spatial derivative $u_\xi$:**
   $$
   u_\xi = \frac{\partial w}{\partial x}\frac{\partial x}{\partial \xi}
         = w_x \cdot \frac{1}{B_p(t)}
         = \frac{1}{B_p} w_x.
   $$

2. **Second spatial derivative $u_{\xi\xi}$:**
   $$
   u_{\xi\xi} = \frac{\partial}{\partial \xi}\left(\frac{1}{B_p} w_x\right)
              = \frac{1}{B_p} \frac{\partial w_x}{\partial x}\frac{\partial x}{\partial \xi}
              = \frac{1}{B_p^2} w_{xx}.
   $$

3. **Time derivative $u_t$ at fixed $\xi$:**
   At fixed $\xi$, the coordinate $x(\xi, t)$ varies with time because the boundary moves:
   $$
   \left.\frac{\partial x}{\partial t}\right|_\xi
   = \frac{\partial}{\partial t}\left(\frac{\xi}{B_p(t)}\right)
   = -\frac{\xi\,B_p'(t)}{B_p(t)^2}
   = -x\,\frac{B_p'(t)}{B_p(t)}.
   $$
   Applying the total time derivative to $w(x(\xi, t), t)$:
   $$
   \left.u_t\right|_\xi
   = w_t + w_x \left.\frac{\partial x}{\partial t}\right|_\xi
   = w_t - x\,\frac{B_p'}{B_p}\,w_x.
   $$

### 2.3  Transformed PDE and convection coefficient

Substitute the transformed derivatives and $\xi = x\,B_p$ into the reduced PDE:

$$
\left(w_t - x\,\frac{B_p'}{B_p}\,w_x\right)
+ \tfrac{1}{2}\sigma^2(x\,B_p)^2\left(\frac{w_{xx}}{B_p^2}\right)
+ b(x\,B_p, t)\left(\frac{w_x}{B_p}\right) = 0.
$$

Simplify each term:
- **Diffusion term:**
  $$
  \tfrac{1}{2}\sigma^2 x^2 B_p^2 \cdot \frac{w_{xx}}{B_p^2} = \tfrac{1}{2}\sigma^2 x^2 w_{xx}.
  $$
- **Convection term:**
  $$
  b(x\,B_p, t)\,\frac{w_x}{B_p}
  = \left(\frac{1 - x\,B_p}{t} - r\,x\,B_p\right)\frac{w_x}{B_p}
  = \left[\frac{1}{t\,B_p} - x\left(\frac{1}{t} + r\right)\right]w_x.
  $$
- **Boundary-motion term:**
  $$
  -x\,\frac{B_p'}{B_p}\,w_x.
  $$

Combining the coefficients of $w_x$:
$$
c_p(x, t) = \frac{1}{t\,B_p} - x\left(\frac{1}{t} + r\right) - x\,\frac{B_p'}{B_p}
          = \frac{1}{t\,B_p} - x\left(\frac{1}{t} + r + \frac{B_p'}{B_p}\right).
$$

The transformed PDE for the put option is:
$$
\boxed{
w_t + \tfrac{1}{2}\sigma^2 x^2 w_{xx} + c_p(x, t)\,w_x = 0,
\qquad 0 < x < 1,
}
$$
with
$$
\boxed{
c_p(x, t) = \frac{1}{t\,B_p(t)} - x\left(\frac{1}{t} + r + \frac{B_p'(t)}{B_p(t)}\right).
}
$$

### 2.4  Transformed boundary conditions at $x = 1$

At the exercise boundary $\xi = B_p(t)$, corresponding to $x = 1$:

1. **Value matching:**
   $u(B_p(t), t) = B_p(t) - 1$.  Since $w(1, t) = u(B_p(t), t)$:
   $$
   \boxed{w(1, t) = B_p(t) - 1.}
   $$
2. **Smooth pasting:**
   $u_\xi(B_p^-, t) = 1$.  Using $u_\xi = \frac{1}{B_p} w_x$:
   $$
   \frac{1}{B_p(t)} w_x(1, t) = 1
   \quad \Longleftrightarrow \quad
   \boxed{w_x(1, t) = B_p(t).}
   $$
   This condition determines $B_p(t)$ at each time level.

### 2.5  Limiting behavior at $x = 0$ (outflow boundary)

At $x = 0$:
- The diffusion coefficient vanishes: $\tfrac{1}{2}\sigma^2 (0)^2 = 0$.
- The convection coefficient is:
  $$
  c_p(0, t) = \frac{1}{t\,B_p(t)} > 0 \quad (\text{since } t > 0 \text{ and } B_p \ge 1).
  $$

To determine whether boundary data must be imposed, we distinguish the
generator drift from the transport characteristics in computational time.
When marching forward in backward calendar time $\tau = T - t$, the PDE
without diffusion takes the transport form:
$$
w_\tau - c_p(x, t)\,w_x = 0
\quad \Longleftrightarrow \quad
\partial_\tau w + V(x, t)\,\partial_x w = 0,
$$
where the transport velocity is $V(x, t) = -c_p(x, t)$.  At $x = 0$:
$$
V(0, t) = -c_p(0, t) = -\frac{1}{t\,B_p(t)} < 0.
$$
Because $V(0, t) < 0$, the characteristic curves $dx/d\tau = V$ carry
information to the left, **out of the domain** $[0, 1]$ across $x = 0$.
Hence $x = 0$ is an **outflow boundary**.

By **Fichera's classification of degenerate parabolic equations** (and standard
hyperbolic theory), no boundary condition may be prescribed at an outflow
boundary.  Imposing an arbitrary Dirichlet value (such as $w(0, t) = 0$ or an
extrapolated constant) would overdetermine the system and generate artificial
boundary layers.  Instead, the PDE itself governs the solution at $x = 0$:
$$
w_t + c_p(0, t)\,w_x = 0 \quad \text{at } x = 0,
$$
which is solved numerically using a forward upwind difference.

---

## 3  Call Option: Reciprocal Landau Transformation

### 3.1  Motivation and domain mapping

For the American call, the continuation region is unbounded: $\xi_c^*(t) < \xi < \infty$.
A direct Landau scaling $x = \xi / B_c(t)$ would map this region onto $x \in (1, \infty)$,
requiring an artificial numerical cutoff $\xi_{\max} < \infty$ and a boundary condition at
infinity.

Instead, we apply the **reciprocal transformation**:
$$
x = \frac{B_c(t)}{\xi}, \qquad \xi = \frac{B_c(t)}{x}.
$$
The transformed solution is:
$$
v(x, t) = u\!\left(\frac{B_c(t)}{x}, t\right) \quad \Longleftrightarrow \quad u(\xi, t) = v\!\left(\frac{B_c(t)}{\xi}, t\right).
$$

**Domain mapping:**
- As $\xi \to B_c(t)^+$, $x \to 1^-$.
- As $\xi \to \infty$, $x \to 0^+$.
- The unbounded continuation region $(B_c(t), \infty)$ maps smoothly and bijectively
  onto the bounded interval $(0, 1)$ without domain truncation.

### 3.2  Chain-rule derivatives

Let $x(\xi, t) = B_c(t) / \xi$.  Using the chain rule for $u(\xi, t) = v(x(\xi, t), t)$:

1. **Spatial derivative $u_\xi$:**
   $$
   \frac{\partial x}{\partial \xi} = -\frac{B_c(t)}{\xi^2} = -\frac{x^2}{B_c(t)}.
   $$
   Therefore:
   $$
   u_\xi = v_x \cdot \frac{\partial x}{\partial \xi} = -\frac{x^2}{B_c} v_x.
   $$

2. **Second spatial derivative $u_{\xi\xi}$:**
   Differentiating $u_\xi$ with respect to $\xi$:
   $$
   u_{\xi\xi} = \frac{\partial}{\partial \xi}\left(-\frac{B_c}{\xi^2} v_x\right)
              = \frac{2 B_c}{\xi^3} v_x - \frac{B_c}{\xi^2}\frac{\partial v_x}{\partial \xi}
              = \frac{2 B_c}{\xi^3} v_x - \frac{B_c}{\xi^2}\left(v_{xx}\frac{\partial x}{\partial \xi}\right).
   $$
   Substitute $\frac{\partial x}{\partial \xi} = -\frac{B_c}{\xi^2}$:
   $$
   u_{\xi\xi} = \frac{2 B_c}{\xi^3} v_x + \frac{B_c^2}{\xi^4} v_{xx}.
   $$
   Now rewrite in terms of $x = B_c / \xi$:
   $$
   \frac{B_c}{\xi^3} = \frac{x^3}{B_c^2}, \qquad \frac{B_c^2}{\xi^4} = \frac{x^4}{B_c^2}.
   $$
   Hence:
   $$
   u_{\xi\xi} = \frac{x^4}{B_c^2} v_{xx} + \frac{2 x^3}{B_c^2} v_x
              = \frac{x^3}{B_c^2}\bigl(2 v_x + x v_{xx}\bigr).
   $$
   > **Crucial observation.** Because the coordinate map $\xi \mapsto 1/\xi$ is nonlinear
   > (curved), transforming the second derivative produces both a second-derivative term
   > $\frac{x^4}{B_c^2} v_{xx}$ and an **extra first-derivative contribution**
   > $\frac{2 x^3}{B_c^2} v_x$.

3. **Time derivative $u_t$ at fixed $\xi$:**
   Because $B_c(t)$ is in the **numerator** of $x = B_c(t)/\xi$:
   $$
   \left.\frac{\partial x}{\partial t}\right|_\xi
   = \frac{B_c'(t)}{\xi}
   = \frac{x}{B_c(t)} B_c'(t)
   = x\,\frac{B_c'(t)}{B_c(t)}.
   $$
   Note the positive sign, in contrast to the negative sign in the put Landau transformation.
   Applying the chain rule:
   $$
   \left.u_t\right|_\xi
   = v_t + v_x \left.\frac{\partial x}{\partial t}\right|_\xi
   = v_t + x\,\frac{B_c'}{B_c}\,v_x.
   $$

### 3.3  Transformed PDE and convection coefficient

Substitute these derivatives and $\xi = B_c / x$ into the reduced PDE:

$$
\left(v_t + x\,\frac{B_c'}{B_c}\,v_x\right)
+ \tfrac{1}{2}\sigma^2\left(\frac{B_c}{x}\right)^2\left(\frac{x^4}{B_c^2} v_{xx} + \frac{2 x^3}{B_c^2} v_x\right)
+ b\!\left(\frac{B_c}{x}, t\right)\left(-\frac{x^2}{B_c} v_x\right) = 0.
$$

Examine each term:

- **Diffusion term:**
  $$
  \tfrac{1}{2}\sigma^2 \frac{B_c^2}{x^2}\left(\frac{x^4}{B_c^2} v_{xx} + \frac{2 x^3}{B_c^2} v_x\right)
  = \tfrac{1}{2}\sigma^2 x^2 v_{xx} + \sigma^2 x\,v_x.
  $$
  Notice the extra convection term $\sigma^2 x\,v_x$ generated by the diffusion curvature!

- **Original convection term:**
  Recall $b(\xi, t) = \frac{1 - \xi}{t} - r\xi$.  At $\xi = B_c / x$:
  $$
  b\!\left(\frac{B_c}{x}, t\right) = \frac{1 - B_c/x}{t} - r\,\frac{B_c}{x}.
  $$
  Multiplying by $u_\xi = -\frac{x^2}{B_c} v_x$:
  $$
  -\frac{x^2}{B_c}\left(\frac{1 - B_c/x}{t} - r\,\frac{B_c}{x}\right) v_x
  = \left[-\frac{x^2}{t\,B_c} + \frac{x}{t} + r\,x\right] v_x
  = \left[\frac{x - x^2/B_c}{t} + r\,x\right] v_x.
  $$

- **Boundary-motion term:**
  $$
  x\,\frac{B_c'}{B_c}\,v_x.
  $$

Now collect all contributions to the coefficient of $v_x$:
$$
c_c(x, t) = \underbrace{\sigma^2 x}_{\text{from diffusion}}
          + \underbrace{r\,x + \frac{x - x^2/B_c}{t}}_{\text{from convection}}
          + \underbrace{x\,\frac{B_c'}{B_c}}_{\text{from boundary motion}}
          = (\sigma^2 + r)\,x + \frac{x - x^2/B_c(t)}{t} + x\,\frac{B_c'(t)}{B_c(t)}.
$$

The transformed PDE for the call option is:
$$
\boxed{
v_t + \tfrac{1}{2}\sigma^2 x^2 v_{xx} + c_c(x, t)\,v_x = 0,
\qquad 0 < x < 1,
}
$$
with
$$
\boxed{
c_c(x, t) = (\sigma^2 + r)\,x + \frac{x - x^2/B_c(t)}{t} + x\,\frac{B_c'(t)}{B_c(t)}.
}
$$

### 3.4  Transformed boundary conditions at $x = 1$

At the free boundary $\xi = B_c(t)$, corresponding to $x = 1$:

1. **Value matching:**
   $u(B_c(t), t) = 1 - B_c(t)$.  Since $v(1, t) = u(B_c(t), t)$:
   $$
   \boxed{v(1, t) = 1 - B_c(t).}
   $$
2. **Smooth pasting:**
   $u_\xi(B_c^+, t) = -1$.  Using $u_\xi = -\frac{x^2}{B_c} v_x$, at $x = 1$:
   $$
   -\frac{1^2}{B_c(t)} v_x(1, t) = -1
   \quad \Longleftrightarrow \quad
   \boxed{v_x(1, t) = B_c(t).}
   $$
   > **Symmetry of smooth pasting.** The smooth-pasting condition for the reciprocal call
   > takes the *identical algebraic form* as that of the Landau put: $v_x(1, t) = B_c(t)$
   > and $w_x(1, t) = B_p(t)$.  This allows a unified root-finding interface for both options.

### 3.5  Limiting endpoint at $x = 0$ ($\xi \to \infty$)

The endpoint $x = 0$ is a limiting boundary corresponding to $\xi = A/S \to \infty$.

1. **Far-field boundary value:**
   In terms of the original similarity variables, when the running average $A$
   is arbitrarily large relative to spot $S$ ($\xi \to \infty$), the call
   option is deeply out of the money with payoff $(1 - \xi)^+ = 0$.  The
   probability of the stock price overtaking the running average before expiry
   vanishes, so the option price satisfies:
   $$
   \lim_{\xi \to \infty} u(\xi, t) = 0 \quad \text{for all } t \in (0, T].
   $$
   Under the reciprocal coordinate $x = B_c(t)/\xi$, the limit $\xi \to \infty$
   maps to $x \to 0^+$.  Therefore, the boundary condition is obtained directly
   from the original far-field behavior:
   $$
   \boxed{v(0, t) = 0 \quad \text{for all } t \in (0, T].}
   $$

2. **Consistency check with PDE degeneracy:**
   In the transformed PDE at $x \to 0^+$:
   - The diffusion coefficient vanishes: $\tfrac{1}{2}\sigma^2 x^2 \to 0$.
   - The convection coefficient vanishes: $c_c(x, t) = O(x) \to 0$ as $x \to 0$.
   Assuming suitable regularity of $v$ near $x = 0$ (so that $x^2 v_{xx} \to 0$
   and $x v_x \to 0$), the spatial terms formally vanish at $x = 0$, leaving
   $v_t(0, t) = 0$, which is consistent with the constant value $v(0, t) = 0$.
   We emphasize that vanishing coefficients alone do not prove that the
   boundary value is zero; the Dirichlet condition $v(0, t) = 0$ is inherited
   strictly from the original far-field limit $u(\infty, t) = 0$, and the PDE
   degeneracy serves as a consistency observation.

---

## 4  Summary of Front-Fixing Formulations

| Feature | Put Option ($w$) | Call Option ($v$) |
|---------|------------------|-------------------|
| **Continuation region** | $0 < \xi < B_p(t)$ | $B_c(t) < \xi < \infty$ |
| **Coordinate map** | $x = \xi / B_p(t) \in (0, 1)$ | $x = B_c(t) / \xi \in (0, 1)$ |
| **Inverse map** | $\xi = x\,B_p(t)$ | $\xi = B_c(t) / x$ |
| **PDE form** | $w_t + \tfrac{1}{2}\sigma^2 x^2 w_{xx} + c_p w_x = 0$ | $v_t + \tfrac{1}{2}\sigma^2 x^2 v_{xx} + c_c v_x = 0$ |
| **Convection coeff.** | $c_p = \dfrac{1}{t B_p} - x\left(\dfrac{1}{t} + r + \dfrac{B_p'}{B_p}\right)$ | $c_c = (\sigma^2 + r)x + \dfrac{x - x^2/B_c}{t} + x\dfrac{B_c'}{B_c}$ |
| **Boundary $x = 0$** | Outflow ($c_p > 0$): no Dirichlet condition; upwinded | Limiting endpoint: exact Dirichlet $v(0, t) = 0$ |
| **Value matching ($x=1$)** | $w(1, t) = B_p(t) - 1$ | $v(1, t) = 1 - B_c(t)$ |
| **Smooth pasting ($x=1$)** | $w_x(1, t) = B_p(t)$ | $v_x(1, t) = B_c(t)$ |
| **Reading point ($\xi = 1$)** | $x = 1 / B_p(t)$ | $x = B_c(t)$ |

---

## 5  Underlying Assumptions and Scope

1. **Boundary regularity [A]:** The boundaries $B_p(t)$ and $B_c(t)$ are assumed
   strictly positive and $C^1$ in $t \in (0, T)$.  The chain-rule substitutions
   and PDE transformations do not prove existence, uniqueness, or differentiability
   of the free boundary.
2. **Smooth pasting [A]:** Smooth pasting is assumed to hold in the sense that the
   continuation solution is $C^1$ up to the boundary $x = 1$.
3. **Behavior at $t \to 0$:** Both convection coefficients contain terms scaling as
   $O(1/t)$.  This singularity requires cutting off the numerical domain at a small
   positive time.  The value $t_{\min} = 10^{-3}T$ is the proposed numerical baseline
   adopted in this methodology, not a value mathematically forced by the $1/t$ coefficient.
   When $t$ is small, convection dominates diffusion, requiring upwind spatial discretisation.
