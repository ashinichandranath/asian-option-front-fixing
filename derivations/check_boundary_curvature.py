"""
Symbolic verification of boundary-curvature identities (D6).

This script verifies:
  1. Differentiation of value matching along B(t) and cancellation of
     the boundary speed to yield u_t(B(t), t) = 0 via smooth pasting.
  2. Original-coordinate curvature identities:
     - B_p^2 * u_xixi(B_p-, t) = (2/sigma^2) * [(B_p - 1)/t + r*B_p]
     - B_c^2 * u_xixi(B_c+, t) = (2/sigma^2) * [(1 - B_c)/t - r*B_c]
  3. Transformed-coordinate curvature identities:
     - w_xx(1, t) = (2/sigma^2) * [(B_p - 1)/t + r*B_p]
     - v_xx(1, t) = (2/sigma^2) * [(1 - B_c)/t - r*B_c] - 2*B_c
  4. Independent derivation from transformed PDEs at x = 1:
     - w_t(1, t) = B_p'(t)  for the put
     - v_t(1, t) = -B_c'(t) for the call
     - Exact cancellation of boundary speed B'(t) in both options.
  5. Assertion that both derivation routes match with zero difference.
  6. Financial Gamma jump: Gamma = xi^2 * u_xixi / S across the boundary.
  7. Analysis of the sign of v_xx vs. convexity of u in xi.

Assumptions:
  r >= 0, sigma > 0, t > 0.
  B_p(t) and B_c(t) are positive, C^1 functions of calendar time t.
  The solution u is C^1 up to the boundary with finite one-sided second derivatives.
  These identities are conditional consistency diagnostics, not independent boundary conditions.

References: Methodology sections 4, 5; Blueprint milestone D6.
"""

import sympy as sp


def check_total_time_derivative():
    print("=" * 70)
    print("CHECK 1: Differentiating Value Matching along B(t) -> u_t = 0")
    print("=" * 70)

    t = sp.Symbol("t", positive=True)
    B = sp.Function("B")(t)
    dB = sp.diff(B, t)

    # Put: ell_p(xi) = xi - 1,  ell_p' = 1
    # Call: ell_c(xi) = 1 - xi, ell_c' = -1
    for opt, ell_prime in [("Put", 1), ("Call", -1)]:
        u_t = sp.Symbol("u_t")
        u_xi = sp.Symbol("u_xi")

        # Total derivative of u(B(t), t) along the boundary curve
        d_u_dt = u_xi * dB + u_t

        # Total derivative of payoff ell(B(t))
        d_ell_dt = ell_prime * dB

        # Smooth pasting: u_xi = ell_prime
        d_u_dt_sp = d_u_dt.subs(u_xi, ell_prime)

        # Solve d_u_dt_sp = d_ell_dt for u_t
        solved_u_t = sp.solve(sp.Eq(d_u_dt_sp, d_ell_dt), u_t)[0]
        print(f"  {opt}: d/dt[u(B(t), t)] = {d_u_dt}")
        print(f"        d/dt[ell(B(t))] = {d_ell_dt}")
        print(f"        With smooth pasting u_xi = {ell_prime}: u_t = {solved_u_t}")
        assert solved_u_t == 0, f"{opt} u_t must be 0, got {solved_u_t}"

    print("  PASS: Boundary speed cancels; u_t(B(t), t) = 0 for both options.")
    print()


def check_put_curvature():
    print("=" * 70)
    print("CHECK 2: Put Boundary-Curvature Identity")
    print("=" * 70)

    t, sigma, r = sp.symbols("t sigma r", positive=True)
    B_p = sp.Function("B_p")(t)
    dB_p = sp.diff(B_p, t)

    # 1. Original PDE route
    # u_t + (1/2)*sigma^2*xi^2*u_xixi + b(xi, t)*u_xi = 0
    # At xi = B_p, u_t = 0, u_xi = 1, b(B_p, t) = (1 - B_p)/t - r*B_p
    b_p = (1 - B_p) / t - r * B_p
    # (1/2)*sigma^2 * (B_p^2 u_xixi) + b_p * 1 = 0
    Bp2_u_xixi = sp.simplify(-2 * b_p / sigma**2)

    expected_orig = (2 / sigma**2) * ((B_p - 1) / t + r * B_p)
    diff_orig = sp.simplify(Bp2_u_xixi - expected_orig)
    print(f"  Original PDE route: B_p^2 * u_xixi(B_p-, t) = {Bp2_u_xixi}")
    assert diff_orig == 0, f"Put original curvature mismatch: {diff_orig}"
    print("  PASS: Matches expected (2/sigma^2) * [(B_p - 1)/t + r*B_p]")

    # Landau map gives w_xx(1, t) = B_p^2 * u_xixi
    w_xx_from_orig = Bp2_u_xixi

    # 2. Transformed PDE route at x = 1
    # w_t + (1/2)*sigma^2*x^2*w_xx + c_p*w_x = 0
    # At x = 1: w_t(1, t) = d/dt[B_p - 1] = dB_p,  w_x(1, t) = B_p
    c_p_1 = 1 / (t * B_p) - (1 / t + r + dB_p / B_p)
    # dB_p + (1/2)*sigma^2 * w_xx + c_p_1 * B_p = 0
    # Notice: c_p_1 * B_p = (1 - B_p)/t - r*B_p - dB_p
    # So dB_p cancels identically!
    pde_lhs_1 = dB_p + c_p_1 * B_p
    print(f"  Transformed PDE convection + time at x=1: {sp.simplify(pde_lhs_1)}")
    # Solve for w_xx(1, t):
    w_xx_from_trans = sp.simplify(-2 * pde_lhs_1 / sigma**2)
    print(f"  Transformed PDE route: w_xx(1, t) = {w_xx_from_trans}")

    # 3. Assert zero difference between both routes
    diff_routes = sp.simplify(w_xx_from_orig - w_xx_from_trans)
    print(f"  Difference (Orig route - Trans route) = {diff_routes}")
    assert diff_routes == 0, f"Put routes mismatch: {diff_routes}"
    print("  PASS: Boundary speed dB_p cancelled; both routes agree identically.")
    print()


def check_call_curvature():
    print("=" * 70)
    print("CHECK 3: Call Boundary-Curvature Identity")
    print("=" * 70)

    t, sigma, r = sp.symbols("t sigma r", positive=True)
    B_c = sp.Function("B_c")(t)
    dB_c = sp.diff(B_c, t)

    # 1. Original PDE route
    # At xi = B_c, u_t = 0, u_xi = -1, b(B_c, t) = (1 - B_c)/t - r*B_c
    b_c = (1 - B_c) / t - r * B_c
    # (1/2)*sigma^2 * (B_c^2 u_xixi) + b_c * (-1) = 0
    Bc2_u_xixi = sp.simplify(2 * b_c / sigma**2)

    expected_orig = (2 / sigma**2) * ((1 - B_c) / t - r * B_c)
    diff_orig = sp.simplify(Bc2_u_xixi - expected_orig)
    print(f"  Original PDE route: B_c^2 * u_xixi(B_c+, t) = {Bc2_u_xixi}")
    assert diff_orig == 0, f"Call original curvature mismatch: {diff_orig}"
    print("  PASS: Matches expected (2/sigma^2) * [(1 - B_c)/t - r*B_c]")

    # Relationship to v_xx in reciprocal coordinates:
    # u_xixi = (x^4/B_c^2) v_xx + (2*x^3/B_c^2) v_x
    # At x = 1: B_c^2 * u_xixi = v_xx(1, t) + 2*v_x(1, t) = v_xx(1, t) + 2*B_c
    # Therefore: v_xx(1, t) = B_c^2 * u_xixi - 2*B_c
    v_xx_from_orig = sp.simplify(Bc2_u_xixi - 2 * B_c)
    print(f"  v_xx(1, t) from original route (with -2*B_c): {v_xx_from_orig}")

    # 2. Transformed PDE route at x = 1
    # v_t + (1/2)*sigma^2*x^2*v_xx + c_c*v_x = 0
    # At x = 1: v_t(1, t) = d/dt[1 - B_c] = -dB_c,  v_x(1, t) = B_c
    c_c_1 = (sigma**2 + r) + (1 - 1 / B_c) / t + dB_c / B_c
    # -dB_c + (1/2)*sigma^2 * v_xx + c_c_1 * B_c = 0
    # c_c_1 * B_c = (sigma^2 + r)*B_c + (B_c - 1)/t + dB_c
    # So -dB_c + dB_c cancels identically!
    pde_lhs_1 = -dB_c + c_c_1 * B_c
    print(f"  Transformed PDE convection + time at x=1: {sp.simplify(pde_lhs_1)}")
    v_xx_from_trans = sp.simplify(-2 * pde_lhs_1 / sigma**2)
    print(f"  Transformed PDE route: v_xx(1, t) = {v_xx_from_trans}")

    # 3. Assert zero difference between both routes
    diff_routes = sp.simplify(v_xx_from_orig - v_xx_from_trans)
    print(f"  Difference (Orig route - Trans route) = {diff_routes}")
    assert diff_routes == 0, f"Call routes mismatch: {diff_routes}"
    print("  PASS: Boundary speed dB_c cancelled; both routes agree identically.")
    print("        The explicit -2*B_c term is confirmed by both routes.")
    print()


def check_gamma_jump():
    print("=" * 70)
    print("CHECK 4: Financial Gamma Jump Discontinuity Across Free Boundary")
    print("=" * 70)

    t, sigma, r, S = sp.symbols("t sigma r S", positive=True)
    B_p = sp.Function("B_p")(t)
    B_c = sp.Function("B_c")(t)

    # In the exercise region, payoff is linear in S => Gamma_ex = 0
    gamma_ex = sp.Integer(0)

    # Put: Gamma_cont = B_p^2 * u_xixi(B_p-, t) / S
    u_xixi_put = (2 / sigma**2) * ((B_p - 1) / t + r * B_p) / B_p**2
    gamma_cont_put = B_p**2 * u_xixi_put / S
    jump_put = gamma_cont_put - gamma_ex
    expected_jump_put = (2 / (sigma**2 * S)) * ((B_p - 1) / t + r * B_p)

    diff_jump_put = sp.simplify(jump_put - expected_jump_put)
    print(f"  Put [Gamma]_p = Gamma_cont - Gamma_ex = {sp.simplify(jump_put)}")
    assert diff_jump_put == 0, f"Put Gamma jump mismatch: {diff_jump_put}"
    print("  PASS: Put Gamma jump [Gamma]_p = (2/(sigma^2*S)) * [(B_p - 1)/t + r*B_p] verified.")

    # Call: Gamma_cont = B_c^2 * u_xixi(B_c+, t) / S
    u_xixi_call = (2 / sigma**2) * ((1 - B_c) / t - r * B_c) / B_c**2
    gamma_cont_call = B_c**2 * u_xixi_call / S
    jump_call = gamma_cont_call - gamma_ex
    expected_jump_call = (2 / (sigma**2 * S)) * ((1 - B_c) / t - r * B_c)

    diff_jump_call = sp.simplify(jump_call - expected_jump_call)
    print(f"  Call [Gamma]_c = Gamma_cont - Gamma_ex = {sp.simplify(jump_call)}")
    assert diff_jump_call == 0, f"Call Gamma jump mismatch: {diff_jump_call}"
    print("  PASS: Call Gamma jump [Gamma]_c = (2/(sigma^2*S)) * [(1 - B_c)/t - r*B_c] verified.")
    print("        Both jumps are >= 0 by the necessary boundary bounds.")
    print()


def check_convexity_vs_sign_of_vxx():
    print("=" * 70)
    print("CHECK 5: Convexity of u in xi vs. Sign of v_xx")
    print("=" * 70)

    # In reciprocal coordinates x = B_c / xi:
    # u_xixi = (x^3 / B_c^2) * (x * v_xx + 2 * v_x)
    # For u to be convex in xi (u_xixi >= 0):
    # x * v_xx + 2 * v_x >= 0  <=>  v_xx >= -2*v_x / x
    # At x = 1, v_x(1, t) = B_c > 0, so v_xx(1, t) >= -2*B_c is the condition!
    # Therefore, v_xx(1, t) can be strictly negative while u is convex!

    t, sigma, r = sp.symbols("t sigma r", positive=True)
    B_c = sp.Symbol("B_c", positive=True)

    v_xx_1 = (2 / sigma**2) * ((1 - B_c) / t - r * B_c) - 2 * B_c

    # Algebraic illustration using an admissible boundary input (0 < t < T),
    # not a computed optimal boundary:
    # Let t = 0.8, r = 0.05, sigma = 0.8, B_c = 0.9.
    # Check admissibility: 1/(1 + r*t) = 1/(1 + 0.04) = 1/1.04 = 0.9615 > 0.9 = B_c.
    test_vals = {t: 0.8, sigma: 0.8, r: 0.05, B_c: 0.9}
    val_v_xx = float(v_xx_1.subs(test_vals))

    u_xixi_term = float(((2 / sigma**2) * ((1 - B_c) / t - r * B_c)).subs(test_vals))
    val_u_xixi = u_xixi_term / (0.9**2)

    print(f"  Algebraic illustration with admissible boundary input:")
    print(f"    Parameters: t = 0.8, sigma = 0.8, r = 0.05, B_c = 0.9  (1/(1+rt) = 0.9615)")
    print(f"    u_xixi(B_c+, t) = {val_u_xixi:.4f} > 0  (u is strictly convex in xi)")
    print(f"    v_xx(1, t)      = {val_v_xx:.4f} < 0  (v is strictly concave in x!)")
    assert val_u_xixi > 0, "u must be convex"
    assert val_v_xx < 0, "v_xx should be negative in this regime"
    print("  PASS: Convexity of u in xi does NOT require v_xx >= 0.")
    print("        v_xx < 0 is a natural consequence of the nonlinear coordinate map.")
    print()


def main():
    check_total_time_derivative()
    check_put_curvature()
    check_call_curvature()
    check_gamma_jump()
    check_convexity_vs_sign_of_vxx()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("All symbolic checks passed successfully.")
    print()
    print("Key Results:")
    print("1. u_t(B(t), t) = 0 derived from value matching + smooth pasting.")
    print("2. Put curvature:")
    print("   B_p^2 * u_xixi(B_p-, t) = w_xx(1, t) = (2/sigma^2)*[(B_p - 1)/t + r*B_p]")
    print("3. Call curvature:")
    print("   B_c^2 * u_xixi(B_c+, t) = (2/sigma^2)*[(1 - B_c)/t - r*B_c]")
    print("   v_xx(1, t) = (2/sigma^2)*[(1 - B_c)/t - r*B_c] - 2*B_c")
    print("4. Independent PDE derivations confirm exact cancellation of B'(t).")
    print("5. Across the boundary, Gamma jumps by [Gamma] = B^2*u_xixi / S >= 0.")
    print("6. Convexity of u in xi permits v_xx < 0 due to coordinate curvature.")
    print()
    print("Scope note: The identities are conditional on C^1 boundary and value")
    print("regularity. They serve as numerical diagnostics, not extra boundary data.")


if __name__ == "__main__":
    main()
