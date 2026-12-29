# Numerical Method Note: Continuous Positive-Coefficient Spatial Discretization for American Put Front-Fixing

## 1. Context and Problem Statement

In Milestone 12, the front-fixed American put continuation equation on $x \in [0, 1]$ is:
$$w_t + a(x) w_{xx} + c_p(x) w_x = 0,$$
where
$$a(x) = \frac{1}{2}\sigma^2 x^2,$$
$$c_p(x) = \frac{1}{t B(t)} - x\left(\frac{1}{t} + r + \frac{\dot{B}(t)}{B(t)}\right).$$

In backward calendar-time marching with midpoint Crank–Nicolson, candidate free boundaries $B_{\text{trial}}$ are evaluated by solving the linear system for $w_{\text{trial}}$ and checking the discrete smooth-pasting condition:
$$R(B_{\text{trial}}) = \frac{3 w_N - 4 w_{N-1} + w_{N-2}}{2 h} - B_{\text{trial}} = 0.$$

When using a discontinuous switching hybrid scheme (switching abruptly from centered differences to pure upwinding when the local cell Péclet condition $|c_p| h > 2a$ is met):
- At candidate boundary values $B_{\text{trial}}$, the calendar-time derivative $\dot{B}_{\text{mid}} = (B_{\text{old}} - B_{\text{trial}})/\Delta t$ directly alters the convection velocity $c_p(x)$ across all interior grid nodes.
- When multiple grid points cross $|c_p| h = 2a$ simultaneously, the spatial discretization stencil introduces discontinuous jumps of size $O(a/h^2)$ into the discrete operator coefficients.
- Consequently, the trial residual function $R(B_{\text{trial}})$ suffers finite discontinuities (observed jumps of order $0.5$). While the residual jumped across zero (e.g. from $-0.34$ to $+0.18$), the strict tolerance $|R(B)| \le 10^{-10}$ correctly rejected the narrow bracket because no actual root existed on the discontinuous profile.

---

## 2. Derivation of the Continuous Positive-Coefficient Scheme

To eliminate artificial residual jumps while preserving unconditional diagonal dominance (M-matrix generator property), we implement an explicitly continuous spatial scheme.

### 2.1 Formulation via Effective Diffusion

For interior nodes $j = 1, \dots, N-1$ with grid spacing $h = \Delta x$, define the effective diffusion:
$$a_{\text{eff}}(x_j) = \max\left(a_j, \frac{|c_j| h}{2}\right) = a_j + \max\left(0, \frac{|c_j| h}{2} - a_j\right).$$

The added numerical diffusion is:
$$\Delta a_j = a_{\text{eff}}(x_j) - a_j = \max\left(0, \frac{|c_j| h}{2} - a_j\right) \ge 0.$$

Applying centered convection with effective diffusion yields the discrete operator entries:
$$(L w)_j = k_{-} w_{j-1} + k_0 w_j + k_{+} w_{j+1},$$
with
$$k_{-} = \frac{a_{\text{eff}}}{h^2} - \frac{c_j}{2h},$$
$$k_{+} = \frac{a_{\text{eff}}}{h^2} + \frac{c_j}{2h},$$
$$k_0 = -(k_{-} + k_{+}) = -\frac{2 a_{\text{eff}}}{h^2}.$$

### 2.2 Equivalence to the NIST FiPy Positive-Coefficient Formulation

In NIST FiPy (and standard finite-volume convection-diffusion theory, e.g., Patankar 1980), convection-diffusion fluxes are formulated to guarantee non-negative off-diagonal coupling without discontinuous switching.

Defining:
$$s = \max\left(\frac{a}{h^2} - \frac{|c|}{2h}, 0\right),$$
the off-diagonal coefficients are written as:
$$k_{-} = s + \frac{\max(-c, 0)}{h},$$
$$k_{+} = s + \frac{\max(c, 0)}{h},$$
$$k_0 = -(k_{-} + k_{+}).$$

**Proof of Equivalence:**
1. If $|c| h \le 2a$ (diffusion-dominated):
   - $s = \frac{a}{h^2} - \frac{|c|}{2h}$.
   - $k_{-} = \frac{a}{h^2} - \frac{|c|}{2h} + \frac{|c|-c}{2h} = \frac{a}{h^2} - \frac{c}{2h}$.
   - $k_{+} = \frac{a}{h^2} - \frac{|c|}{2h} + \frac{|c|+c}{2h} = \frac{a}{h^2} + \frac{c}{2h}$.
   - $a_{\text{eff}} = a$, matching the effective diffusion formulation.
2. If $|c| h > 2a$ (convection-dominated):
   - $s = 0$.
   - For $c > 0$: $k_{-} = 0$, $k_{+} = \frac{c}{h}$.
     Under effective diffusion: $a_{\text{eff}} = \frac{c h}{2}$, so $k_{-} = \frac{c/(2h)}{h} - \frac{c}{2h} = 0$, and $k_{+} = \frac{c}{2h} + \frac{c}{2h} = \frac{c}{h}$.
   - For $c < 0$: $k_{-} = \frac{-c}{h}$, $k_{+} = 0$.
     Under effective diffusion: $a_{\text{eff}} = \frac{-c h}{2}$, so $k_{-} = \frac{-c}{h}$, and $k_{+} = 0$.

Thus, the effective diffusion formulation and the NIST FiPy formulation are mathematically identical.

---

## 3. Mathematical Properties

1. **Non-negative Off-Diagonal Coefficients:**
   Since $a_{\text{eff}} \ge \frac{|c_j| h}{2}$, we have:
   $$k_{-} = \frac{a_{\text{eff}}}{h^2} - \frac{c_j}{2h} \ge \frac{|c_j| - c_j}{2h} \ge 0,$$
   $$k_{+} = \frac{a_{\text{eff}}}{h^2} + \frac{c_j}{2h} \ge \frac{|c_j| + c_j}{2h} \ge 0.$$
   Consequently, the spatial operator $L$ produces an M-matrix for the implicit factor $(I - \frac{\Delta t}{2} L)$, ensuring that pure backward Euler steps are unconditionally monotone.

2. **Zero Row Sums:**
   $$k_{-} + k_0 + k_{+} = k_{-} - (k_{-} + k_{+}) + k_{+} = 0.$$
   The discrete operator annihilates constants: $L \mathbf{1} = \mathbf{0}$.

3. **Exact First-Order Drift Preservation:**
   $$h (k_{+} - k_{-}) = h \left(\frac{c_j}{h}\right) = c_j.$$
   Convective transport velocity is preserved exactly without scaling distortions.

4. **$C^0$ Continuity Across $|c| h = 2a$:**
   Since $a_{\text{eff}}(c) = \max(a, \frac{|c| h}{2})$ is a continuous function of $c$, all stencil entries $k_{-}, k_{+}, k_0$ are continuous in $c$. As $B_{\text{trial}}$ varies, $R(B_{\text{trial}})$ varies continuously. However, continuity of the residual function does not guarantee that an admissible root exists, that root-finding algorithms will reliably converge, or that solutions reach machine-precision accuracy. The required residual tolerance is strictly $|R| \le 10^{-10}$.

---

## 4. Limitations, Stability Considerations, and Accuracy

1. **Complete Time-Step Stability vs. Spatial M-Matrix:**
   Although the spatial operator $L$ produces an M-matrix for the implicit factor $(I - \frac{\Delta t}{2} L)$, this property alone does **not** guarantee unconditional positivity or the absence of oscillations for the complete Crank–Nicolson time step. The complete time-advancement operator:
   $$S = \left(I - \frac{\Delta t}{2} L\right)^{-1} \left(I + \frac{\Delta t}{2} L\right)$$
   involves the explicit factor $(I + \frac{\Delta t}{2} L)$. For the positive-coefficient spatial generator $L$ (with $k_{\pm} \ge 0$ and $k_0 = -(k_{-} + k_{+}) \le 0$), the explicit factor $(I + \frac{\Delta t}{2} L)$ has **nonnegative off-diagonal entries** $\frac{\Delta t}{2} k_{\pm} \ge 0$; however, its **diagonal entries** $1 + \frac{\Delta t}{2} k_0 = 1 - \frac{\Delta t}{2}(k_{-} + k_{+})$ can become **negative** whenever $\frac{\Delta t}{2}(k_{-} + k_{+}) > 1$. For high-frequency spatial modes where $\Delta t |\lambda_h| > 2$, the amplification factor is negative, which can produce non-physical sign inversions or subtle oscillations (such as discrete convexity violations). This motivates our step-by-step physical shape screening and recursive subdivision retries.

2. **Root Existence and Continuous Stencils:**
   Continuous coefficients remove the artificial finite jumps caused by abrupt upwind switching, ensuring that $R(B_{\text{trial}})$ is a continuous function. However, continuity alone does **not** guarantee that a root exists within the admissible boundary interval, that root-finding algorithms will always converge, or that machine-precision accuracy is achieved. The required residual acceptance threshold remains strictly $|R| \le 10^{-10}$.

3. **Added Numerical Diffusion and Curvature Accuracy:**
   - Where $|c| h \le 2a$, $\Delta a = 0$, and the spatial discretization is standard centered second order: $O(h^2)$.
   - Where $|c| h > 2a$, numerical diffusion of magnitude $\Delta a = \frac{|c| h}{2} - a = O(h)$ is added to ensure positive off-diagonals.
   - Consequently, local spatial accuracy transitions to first order $O(h)$ in convection-dominated zones. While the scheme prevents artificial bracket tearing and stabilizes marching, we describe this added dissipation without asserting an established global convergence order across the full simulation.
   - Furthermore, the large boundary curvature residual near inception reflects steep boundary layer gradients where the theoretical boundary curvature $\kappa_{\text{theo}} \sim \frac{2}{\sigma^2 B^2} \frac{1-B}{t}$ grows rapidly as $t \to 0$. This remains an unresolved accuracy diagnostic across all tested resolutions.

---

## 5. Scope and Reference Verification

- **Reference Documents:** The project reference specifications `docs/blueprint.pdf` and `docs/methodology.pdf` remain strictly untouched and unchanged, with verified SHA-256 hashes:
  - `docs/blueprint.pdf`: `4F0A28FD8E37358E3833437BDE0495A928F27BB881BF1CCB515149D5BFA209DB`
  - `docs/methodology.pdf`: `8AAC1EED232904B29CD5FEA2A6135C9A6B5EC392FD1E1E91E461CEAA55713A66`
- **Implementation Scope:** This continuous scheme is used exclusively in the front-fixing continuation PDE. The penalty startup stage remains completely unchanged.
