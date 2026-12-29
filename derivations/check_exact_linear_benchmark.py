"""
Symbolic verification of the exact linear solution benchmark (D8).

This script verifies:
  1. Derivation of coefficient ODEs for ansatz u(xi, t) = alpha(t)*xi + beta(t)
     from the unconstrained continuation PDE L*u = 0 with terminal data u(xi, T) = xi.
  2. Terminal conditions alpha(T) = 1 and beta(T) = 0.
  3. Exact solution for r > 0:
     - alpha(t) = (t / T) * exp(-r * (T - t))
     - beta(t)  = (1 - exp(-r * (T - t))) / (r * T)
     - ODE residuals and complete PDE residual identically zero.
  4. Exact solution for r = 0:
     - alpha(t) = t / T
     - beta(t)  = (T - t) / T
     - Complete PDE residual identically zero.
  5. Smooth limit as r -> 0 matches the r = 0 formulas.
  6. Volatility sigma independence (diffusion term identically vanishes).
  7. Degenerate boundary identity at xi = 0: u_t(0, t) + u_xi(0, t) / t = 0.

References: Methodology Section 5; Blueprint milestone D8;
            Bokes & Sevcovic (2011).
"""

import sympy as sp


def check_ansatz_and_coefficient_odes():
    print("=" * 70)
    print("CHECK 1: Ansatz Substitution and Coefficient ODE Derivation")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    T = sp.Symbol("T", positive=True)
    r = sp.Symbol("r", nonnegative=True)
    sigma = sp.Symbol("sigma", positive=True)
    xi = sp.Symbol("xi", positive=True)

    alpha = sp.Function("alpha")(t)
    beta = sp.Function("beta")(t)

    # Ansatz: u(xi, t) = alpha(t) * xi + beta(t)
    u = alpha * xi + beta

    u_t = sp.diff(u, t)
    u_xi = sp.diff(u, xi)
    u_xixi = sp.diff(u, xi, 2)

    assert u_xixi == 0, f"u_xixi should be 0, got {u_xixi}"
    print("  u_xixi = 0 (diffusion term identically vanishes).")

    # Continuation PDE operator:
    # L*u = u_t + 1/2 * sigma^2 * xi^2 * u_xixi + ((1 - xi)/t - r*xi) * u_xi
    b = (1 - xi) / t - r * xi
    pde_expr = sp.simplify(u_t + sp.Rational(1, 2) * sigma**2 * xi**2 * u_xixi + b * u_xi)

    # Collect powers of xi:
    pde_poly = sp.Poly(pde_expr, xi)
    coeff_xi1 = pde_poly.coeff_monomial(xi)
    coeff_xi0 = pde_poly.coeff_monomial(1)

    print(f"  PDE coefficient of xi^1: {coeff_xi1}")
    print(f"  PDE coefficient of xi^0: {coeff_xi0}")

    # Expected ODE forms:
    # alpha'(t) - (1/t + r) * alpha(t) = 0
    # beta'(t) + alpha(t) / t = 0
    expected_coeff_xi1 = sp.diff(alpha, t) - (1 / t + r) * alpha
    expected_coeff_xi0 = sp.diff(beta, t) + alpha / t

    assert sp.simplify(coeff_xi1 - expected_coeff_xi1) == 0, "xi^1 coefficient mismatch"
    assert sp.simplify(coeff_xi0 - expected_coeff_xi0) == 0, "xi^0 coefficient mismatch"

    print("  PASS: Coefficient ODEs verified:")
    print("    alpha'(t) = (1/t + r) * alpha(t)")
    print("    beta'(t)  = -alpha(t) / t")

    # Terminal conditions at t = T from u(xi, T) = xi:
    # alpha(T) * xi + beta(T) = xi  <=>  alpha(T) = 1, beta(T) = 0
    print("  Terminal conditions: alpha(T) = 1, beta(T) = 0")
    print("  PASS: Check 1 completed successfully.")
    print()


def check_exact_solution_positive_r():
    print("=" * 70)
    print("CHECK 2: Exact Solution for r > 0")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    T = sp.Symbol("T", positive=True)
    r = sp.Symbol("r", positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    xi = sp.Symbol("xi", positive=True)

    # Proposed exact formulas:
    alpha_expr = (t / T) * sp.exp(-r * (T - t))
    beta_expr = (1 - sp.exp(-r * (T - t))) / (r * T)

    # 1. Verify terminal conditions:
    alpha_T = sp.simplify(alpha_expr.subs(t, T))
    beta_T = sp.simplify(beta_expr.subs(t, T))
    print(f"  alpha(T) = {alpha_T}")
    print(f"  beta(T)  = {beta_T}")
    assert alpha_T == 1, f"alpha(T) should be 1, got {alpha_T}"
    assert beta_T == 0, f"beta(T) should be 0, got {beta_T}"
    print("  PASS: Terminal conditions alpha(T) = 1, beta(T) = 0 satisfied.")

    # 2. Verify ODE satisfaction:
    d_alpha_dt = sp.diff(alpha_expr, t)
    ode_alpha_residual = sp.simplify(d_alpha_dt - (1 / t + r) * alpha_expr)
    print(f"  alpha ODE residual = {ode_alpha_residual}")
    assert ode_alpha_residual == 0, f"alpha ODE residual non-zero: {ode_alpha_residual}"

    d_beta_dt = sp.diff(beta_expr, t)
    ode_beta_residual = sp.simplify(d_beta_dt + alpha_expr / t)
    print(f"  beta ODE residual  = {ode_beta_residual}")
    assert ode_beta_residual == 0, f"beta ODE residual non-zero: {ode_beta_residual}"
    print("  PASS: Both coefficient ODEs satisfied identically.")

    # 3. Verify complete PDE residual:
    u = alpha_expr * xi + beta_expr
    u_t = sp.diff(u, t)
    u_xi = sp.diff(u, xi)
    u_xixi = sp.diff(u, xi, 2)
    b = (1 - xi) / t - r * xi

    pde_residual = sp.simplify(u_t + sp.Rational(1, 2) * sigma**2 * xi**2 * u_xixi + b * u_xi)
    print(f"  Complete PDE residual (r > 0) = {pde_residual}")
    assert pde_residual == 0, f"PDE residual non-zero: {pde_residual}"
    print("  PASS: Complete PDE residual is identically 0 for r > 0.")
    print()


def check_exact_solution_zero_r():
    print("=" * 70)
    print("CHECK 3: Exact Solution for r = 0")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    T = sp.Symbol("T", positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    xi = sp.Symbol("xi", positive=True)

    # Proposed exact formulas for r = 0:
    alpha_0 = t / T
    beta_0 = (T - t) / T

    # 1. Verify terminal conditions:
    alpha_0_T = sp.simplify(alpha_0.subs(t, T))
    beta_0_T = sp.simplify(beta_0.subs(t, T))
    print(f"  alpha_0(T) = {alpha_0_T}")
    print(f"  beta_0(T)  = {beta_0_T}")
    assert alpha_0_T == 1, f"alpha_0(T) should be 1, got {alpha_0_T}"
    assert beta_0_T == 0, f"beta_0(T) should be 0, got {beta_0_T}"
    print("  PASS: Terminal conditions satisfied for r = 0.")

    # 2. Verify ODE satisfaction:
    d_alpha_0_dt = sp.diff(alpha_0, t)
    ode_alpha_0_residual = sp.simplify(d_alpha_0_dt - alpha_0 / t)
    assert ode_alpha_0_residual == 0, f"alpha_0 ODE residual non-zero: {ode_alpha_0_residual}"

    d_beta_0_dt = sp.diff(beta_0, t)
    ode_beta_0_residual = sp.simplify(d_beta_0_dt + alpha_0 / t)
    assert ode_beta_0_residual == 0, f"beta_0 ODE residual non-zero: {ode_beta_0_residual}"
    print("  PASS: Coefficient ODEs satisfied for r = 0.")

    # 3. Verify complete PDE residual with r = 0:
    u0 = alpha_0 * xi + beta_0
    u0_t = sp.diff(u0, t)
    u0_xi = sp.diff(u0, xi)
    u0_xixi = sp.diff(u0, xi, 2)
    b0 = (1 - xi) / t

    pde_residual_0 = sp.simplify(u0_t + sp.Rational(1, 2) * sigma**2 * xi**2 * u0_xixi + b0 * u0_xi)
    print(f"  Complete PDE residual (r = 0) = {pde_residual_0}")
    assert pde_residual_0 == 0, f"PDE residual (r = 0) non-zero: {pde_residual_0}"
    print("  PASS: Complete PDE residual is identically 0 for r = 0.")
    print()


def check_r_to_zero_limit():
    print("=" * 70)
    print("CHECK 4: Limit as r -> 0")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    T = sp.Symbol("T", positive=True)
    r = sp.Symbol("r", positive=True)

    alpha_expr = (t / T) * sp.exp(-r * (T - t))
    beta_expr = (1 - sp.exp(-r * (T - t))) / (r * T)

    alpha_lim = sp.limit(alpha_expr, r, 0)
    beta_lim = sp.limit(beta_expr, r, 0)

    expected_alpha_0 = t / T
    expected_beta_0 = (T - t) / T

    print(f"  limit(alpha, r -> 0) = {alpha_lim}")
    print(f"  limit(beta,  r -> 0) = {beta_lim}")

    assert sp.simplify(alpha_lim - expected_alpha_0) == 0, "alpha limit mismatch"
    assert sp.simplify(beta_lim - expected_beta_0) == 0, "beta limit mismatch"
    print("  PASS: Both alpha and beta converge continuously to r = 0 formulas as r -> 0.")
    print()


def check_degenerate_boundary_and_sigma_independence():
    print("=" * 70)
    print("CHECK 5: Degenerate Lower Boundary at xi = 0 & Sigma Independence")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    T = sp.Symbol("T", positive=True)
    r = sp.Symbol("r", positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    xi = sp.Symbol("xi", positive=True)

    alpha_expr = (t / T) * sp.exp(-r * (T - t))
    beta_expr = (1 - sp.exp(-r * (T - t))) / (r * T)
    u = alpha_expr * xi + beta_expr

    # 1. Sigma independence:
    pde_op = sp.diff(u, t) + sp.Rational(1, 2) * sigma**2 * xi**2 * sp.diff(u, xi, 2) + ((1 - xi) / t - r * xi) * sp.diff(u, xi)
    d_pde_dsigma = sp.diff(pde_op, sigma)
    assert d_pde_dsigma == 0, f"PDE operator depends on sigma: {d_pde_dsigma}"
    print("  PASS: PDE operator on linear ansatz is strictly independent of sigma.")

    # 2. Degenerate boundary equation at xi = 0:
    # At xi = 0, diffusion vanishes, convection is 1/t.
    # The degenerate equation is: u_t(0, t) + (1/t) * u_xi(0, t) = 0.
    u_at_0 = u.subs(xi, 0)
    u_t_at_0 = sp.diff(u, t).subs(xi, 0)
    u_xi_at_0 = sp.diff(u, xi).subs(xi, 0)

    degenerate_residual = sp.simplify(u_t_at_0 + u_xi_at_0 / t)
    print(f"  u(0, t)    = {u_at_0}")
    print(f"  u_t(0, t)  = {u_t_at_0}")
    print(f"  u_xi(0, t) = {u_xi_at_0}")
    print(f"  Degenerate boundary residual: u_t(0, t) + u_xi(0, t)/t = {degenerate_residual}")
    assert degenerate_residual == 0, f"Degenerate boundary residual non-zero: {degenerate_residual}"
    print("  PASS: Degenerate boundary identity at xi = 0 satisfied identically.")
    print()


def main():
    check_ansatz_and_coefficient_odes()
    check_exact_solution_positive_r()
    check_exact_solution_zero_r()
    check_r_to_zero_limit()
    check_degenerate_boundary_and_sigma_independence()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("All exact linear solution benchmark checks passed successfully.")
    print()
    print("Key Results:")
    print("1. Linear ansatz u(xi, t) = alpha(t)*xi + beta(t) exact for all t in (0, T].")
    print("2. For r > 0:")
    print("     alpha(t) = (t / T) * exp(-r * (T - t))")
    print("     beta(t)  = (1 - exp(-r * (T - t))) / (r * T) = -expm1(-r*(T-t)) / (r*T)")
    print("3. For r = 0:")
    print("     alpha(t) = t / T")
    print("     beta(t)  = (T - t) / T")
    print("4. Independent of volatility sigma because u_xixi = 0 identically.")
    print("5. Degenerate transport equation u_t + u_xi / t = 0 satisfied at xi = 0.")


if __name__ == "__main__":
    main()
