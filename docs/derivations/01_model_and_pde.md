# Derivation 1 — Model, 2D PDE and Similarity Reduction

> **Scope.** This document derives the continuation-region PDE for an
> Asian option with a running arithmetic average, then reduces it from
> two spatial variables to one via a similarity (homogeneity) argument.
> The complete American early-exercise constraints (obstacle conditions,
> free-boundary formulations) are addressed in a later step.
>
> **References.** Methodology §2–3; Blueprint milestones D1–D2.

---

## 1  Definitions

| Symbol | Meaning |
|--------|---------|
| $S = S_t$ | Spot price of the underlying asset at time $t$. |
| $A = A_t$ | Running arithmetic average of $S$ over $[0, t]$. |
| $t$ | Calendar time measured from the start of the averaging window. |
| $T$ | Maturity (expiry) of the option, with $0 < t \le T$. |
| $r$ | Risk-free interest rate, constant, $r \ge 0$. |
| $\sigma$ | Volatility, constant, $\sigma > 0$. |
| $V(S, A, t)$ | Fair value of the option at time $t$, given spot $S$ and running average $A$. |

---

## 2  Risk-neutral stock dynamics (no dividends)

Under the risk-neutral measure $\mathbb{Q}$, the spot price follows
geometric Brownian motion with zero dividend yield:

$$
dS_t = r\,S_t\,dt + \sigma\,S_t\,dW_t,
$$

where $W_t$ is a standard Brownian motion under $\mathbb{Q}$, and $r$
and $\sigma$ are constants.

---

## 3  Running arithmetic average and its dynamics

The continuously monitored arithmetic average starting at inception is

$$
A_t = \frac{1}{t}\int_0^t S_u\,du, \qquad t > 0, \qquad A_0 = S_0.
$$

Define the cumulative sum $I_t = \int_0^t S_u\,du = t\,A_t$.  Then
$dI_t = S_t\,dt$ (this is an ordinary Riemann integral, so there is no
stochastic differential for $I$).  Since $A_t = I_t / t$,

$$
dA_t = d\!\left(\frac{I_t}{t}\right)
     = \frac{dI_t}{t} - \frac{I_t}{t^2}\,dt
     = \frac{S_t}{t}\,dt - \frac{A_t}{t}\,dt
     = \frac{S_t - A_t}{t}\,dt.
$$

> **Key observation.** The differential $dA_t$ has **no Brownian term**
> — it is a finite-variation process whose path is smooth given the
> path of $S$.  However, $A$ is still a **random process**: its value
> depends on the entire stock-price path $\{S_u : 0 \le u \le t\}$,
> which is random.  Knowing only the current spot $S_t$ does not
> determine the future path of $A$.  What matters for the PDE
> derivation is that the *differential* $dA$ contains no $dW$ component,
> so the Itô cross and pure second-order terms in $A$ vanish.  This is
> why the 2D PDE will have no $V_{AA}$ or $V_{SA}$ terms.

---

## 4  The 2D continuation PDE — Itô derivation

### 4.1  Set-up

In the **continuation region** (where the holder does not exercise),
the discounted option value $e^{-rt}\,V(S_t, A_t, t)$ must be a
$\mathbb{Q}$-martingale.  We compute its stochastic differential and
set the drift to zero.

### 4.2  Itô's lemma applied to $e^{-rt}\,V(S_t, A_t, t)$

Write $F(S, A, t) = e^{-rt}\,V(S, A, t)$.  Itô's lemma for two state
variables gives

$$
dF = F_t\,dt + F_S\,dS + F_A\,dA
   + \tfrac{1}{2}\,F_{SS}\,(dS)^2
   + F_{SA}\,dS\,dA
   + \tfrac{1}{2}\,F_{AA}\,(dA)^2.
$$

Now substitute the differentials:

- $(dS)^2 = \sigma^2 S^2\,dt$ (the standard quadratic variation of GBM).
- $dA = \frac{S - A}{t}\,dt$, which is $O(dt)$.
- $dS\,dA = (\sigma S\,dW)\!\left(\frac{S-A}{t}\,dt\right) = 0$,
  because $dW\,dt = 0$.
- $(dA)^2 = O(dt^2) = 0$.

Therefore the mixed and pure-$A$ second-order terms vanish:

$$
F_{SA}\,dS\,dA = 0, \qquad
\tfrac{1}{2}\,F_{AA}\,(dA)^2 = 0.
$$

### 4.3  Why there are no $V_{AA}$ or $V_{SA}$ terms

Both vanishing terms trace back to the same cause: **$dA$ contains no
$dW$ component**.  The average $A$ accumulates past values of $S$
through ordinary integration, which produces a smooth (finite-variation)
path.  Itô's cross and pure second-order terms are driven by quadratic
variation, which requires a Brownian component in *both* differentials.
Since $dA$ lacks one, $dS\,dA = 0$ and $(dA)^2 = 0$.

The 2D pricing operator is therefore **degenerate parabolic**: it has
second-order derivatives in $S$ but not in $A$.

### 4.4  Expanding and collecting terms

Substituting $F = e^{-rt}V$ and computing $F_t$, $F_S$ etc.:

$$
F_t = e^{-rt}(V_t - rV), \qquad
F_S = e^{-rt}V_S, \qquad
F_A = e^{-rt}V_A, \qquad
F_{SS} = e^{-rt}V_{SS}.
$$

The drift of $dF$ (the $dt$ coefficient) is

$$
e^{-rt}\!\left[
  V_t - rV + rS\,V_S + \frac{S - A}{t}\,V_A
  + \tfrac{1}{2}\sigma^2 S^2\,V_{SS}
\right]dt.
$$

Setting this drift to zero (martingale condition in the continuation
region) and dividing by $e^{-rt}$ gives

$$
\boxed{
\mathcal{L}_2 V
\;:=\;
V_t
+ \tfrac{1}{2}\sigma^2 S^2\,V_{SS}
+ r\,S\,V_S
+ \frac{S - A}{t}\,V_A
- r\,V
\;=\; 0,
\qquad S,A > 0,\;\; 0 < t < T.
}
$$

This is the **2D Asian Black–Scholes PDE** in the continuation region.
It is the standard result given in Wilmott, Dewynne and Howison (1993)
and in the project methodology [M§2].

> **Note.** The full American problem adds the constraint $V \ge \Phi$
> and replaces the PDE equality with a complementarity condition.  That
> formulation is covered in a subsequent derivation step.

---

## 5  Similarity reduction to one spatial dimension

### 5.1  The homogeneity argument

The dynamics of the pair $(S, A)$ preserve their form under the scaling
$(S, A) \to (\lambda S, \lambda A)$ for $\lambda > 0$.  Specifically,
$dS/S = r\,dt + \sigma\,dW$ is unchanged, and $dA$ scales by
$\lambda$:

$$
d(\lambda A) = \frac{\lambda S - \lambda A}{t}\,dt
             = \lambda\,\frac{S - A}{t}\,dt
             = \lambda\,dA.
$$

The *form* of the ODE $dA = (S - A)/t\,dt$ is therefore preserved
under the joint scaling; $dA$ itself is multiplied by $\lambda$, not
unchanged.

The floating-strike payoffs are homogeneous of degree one in $(S, A)$:

$$
\Phi_p(\lambda S, \lambda A) = (\lambda A - \lambda S)^+
= \lambda\,(A - S)^+
= \lambda\,\Phi_p(S, A),
$$

and similarly for the call payoff $\Phi_c = (S - A)^+$.

Since the dynamics preserve their form and the payoff is degree-one
homogeneous, consider the optimal stopping value

$$
V(S, A, t)
= \sup_{\vartheta \in [t,T]}
  \mathbb{E}^{\mathbb{Q}}\!\left[
    e^{-r(\vartheta - t)}\,\Phi(S_\vartheta, A_\vartheta)
    \;\middle|\; S_t = S,\; A_t = A
  \right].
$$

Under $(S, A) \to (\lambda S, \lambda A)$, the paths scale by
$\lambda$, the payoff scales by $\lambda$, and the discount factor
$e^{-r(\vartheta - t)}$ does not depend on $(S, A)$.  Each expected
discounted payoff therefore scales by $\lambda$, and the supremum over
stopping times inherits this.  Hence $V$ is homogeneous of degree one
in $(S, A)$ (see Wilmott et al. 1993; Dai and Kwok 2006).

Therefore we can write

$$
V(S, A, t) = S \cdot u(\xi, t), \qquad \xi = \frac{A}{S},
$$

where $u(\xi, t)$ is the **reduced (normalised) option price**.

### 5.2  Transformed derivatives

Set $\xi = A/S$.  From $V = S\,u(\xi, t)$:

**Time derivative:**

$$
V_t = S\,u_t.
$$

($\xi$ does not depend on $t$ explicitly when $S$ and $A$ are held
fixed as state variables.)

**Derivative with respect to $A$:**

$$
V_A = \frac{\partial}{\partial A}\bigl[S\,u(A/S, t)\bigr]
    = S \cdot u_\xi \cdot \frac{1}{S}
    = u_\xi.
$$

**Derivative with respect to $S$:**

$$
V_S = \frac{\partial}{\partial S}\bigl[S\,u(A/S, t)\bigr]
    = u + S\,u_\xi\,\frac{\partial\xi}{\partial S}
    = u + S\,u_\xi\!\left(-\frac{A}{S^2}\right)
    = u - \xi\,u_\xi.
$$

**Second derivative with respect to $S$:**

$$
V_{SS} = \frac{\partial}{\partial S}\bigl[u - \xi\,u_\xi\bigr]
       = -\xi\,u_{\xi\xi}\,\frac{\partial\xi}{\partial S}
         + u_\xi\,\frac{\partial\xi}{\partial S}
         - u_\xi\,\frac{\partial\xi}{\partial S}
$$

Working through the chain rule carefully:

$$
\frac{\partial}{\partial S}[u(\xi,t)]
  = u_\xi \cdot \left(-\frac{\xi}{S}\right), \qquad
\frac{\partial}{\partial S}[\xi\,u_\xi(\xi,t)]
  = u_\xi\!\left(-\frac{\xi}{S}\right)
    + \xi\,u_{\xi\xi}\!\left(-\frac{\xi}{S}\right).
$$

Therefore

$$
V_{SS} = -\frac{\xi}{S}\,u_\xi
         + \frac{\xi}{S}\,u_\xi
         + \frac{\xi^2}{S}\,u_{\xi\xi}
       = \frac{\xi^2}{S}\,u_{\xi\xi}.
$$

### 5.3  Summary of transformed derivatives

| Original | Transformed |
|----------|-------------|
| $V_t$ | $S\,u_t$ |
| $V_A$ | $u_\xi$ |
| $V_S$ | $u - \xi\,u_\xi$ |
| $V_{SS}$ | $\dfrac{\xi^2}{S}\,u_{\xi\xi}$ |

### 5.4  Substitution into the 2D PDE

Substitute the expressions from §5.3 into $\mathcal{L}_2 V = 0$:

$$
S\,u_t
+ \tfrac{1}{2}\sigma^2 S^2 \cdot \frac{\xi^2}{S}\,u_{\xi\xi}
+ r\,S\,(u - \xi\,u_\xi)
+ \frac{S - A}{t}\,u_\xi
- r\,S\,u
= 0.
$$

Simplify each term:

1. $\tfrac{1}{2}\sigma^2 S^2 \cdot \frac{\xi^2}{S} = \tfrac{1}{2}\sigma^2 S\,\xi^2$.
2. $r\,S\,(u - \xi\,u_\xi) - r\,S\,u = -r\,S\,\xi\,u_\xi$.
   The $+ru$ and $-ru$ terms cancel exactly.
3. $\frac{S - A}{t} = \frac{S(1 - \xi)}{t}$, so the $V_A$ term
   becomes $\frac{S(1 - \xi)}{t}\,u_\xi$.

Collecting and factoring out $S$ (which is positive):

$$
S\!\left[
  u_t
  + \tfrac{1}{2}\sigma^2\xi^2\,u_{\xi\xi}
  + \left(\frac{1 - \xi}{t} - r\,\xi\right)u_\xi
\right] = 0.
$$

Dividing by $S > 0$:

$$
\boxed{
u_t + \mathcal{L}\,u = 0,
\qquad
\mathcal{L}\,u
= \tfrac{1}{2}\sigma^2\xi^2\,u_{\xi\xi}
+ b(\xi,t)\,u_\xi,
\qquad
b(\xi,t) = \frac{1 - \xi}{t} - r\,\xi.
}
$$

This is the **1D reduced continuation PDE** (methodology [M§3]).  It
holds in the continuation region for both the put and the call; the two
options differ only in their payoffs, exercise regions and boundary
conditions, which are derived separately in a later step.

> **Observation.** The cancellation of $\pm r\,u$ during the
> substitution is exact and eliminates the reaction (zeroth-order) term
> from the reduced PDE.  The operator $\mathcal{L}$ therefore has no
> $u$ term — only diffusion and convection.

---

## 6  Algebraic verification

The symbolic verification script
[`derivations/check_similarity_reduction.py`](../../derivations/check_similarity_reduction.py)
independently reconstructs the substitution using SymPy and confirms
that the residual (2D PDE expressed in terms of $u$ minus the stated 1D
PDE) simplifies to identically zero.  This checks the algebra of the
reduction; it does not verify the financial modelling assumptions
(risk-neutrality, no dividends, continuous monitoring) on which the 2D
PDE is based.
