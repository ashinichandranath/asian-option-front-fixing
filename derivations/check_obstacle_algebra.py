"""
Symbolic verification of the obstacle algebra (D3).

This script checks:
  1. The reduced spatial operator L applied to each payoff's LINEAR
     in-the-money branch (not through the kink).
  2. The algebra that yields the necessary exercise-boundary bounds.

It does NOT differentiate through the payoff kink.  The payoff (xi-1)^+
is not smooth at xi=1; we work only on the branch where xi > 1 (put)
or xi < 1 (call), where the payoff is a plain linear function.

Assumptions: r >= 0,  sigma > 0,  t > 0.

References: Methodology section 4; Blueprint milestone D3.
"""

import sympy as sp


def main():
    # ----------------------------------------------------------------
    # Symbols
    # ----------------------------------------------------------------
    xi = sp.Symbol("xi", positive=True)
    t = sp.Symbol("t", positive=True)
    r = sp.Symbol("r", nonnegative=True)
    sigma = sp.Symbol("sigma", positive=True)

    # Drift coefficient from the reduced PDE
    b = (1 - xi) / t - r * xi

    print("=" * 60)
    print("CHECK 1:  L applied to the put's in-the-money branch")
    print("=" * 60)

    # Put in-the-money branch: ell_p(xi) = xi - 1,  for xi > 1
    ell_p = xi - 1
    ell_p_prime = sp.diff(ell_p, xi)       # = 1
    ell_p_double = sp.diff(ell_p, xi, 2)   # = 0

    L_ell_p = (
        sp.Rational(1, 2) * sigma**2 * xi**2 * ell_p_double
        + b * ell_p_prime
    )
    L_ell_p_simplified = sp.simplify(L_ell_p)

    print(f"  ell_p       = {ell_p}")
    print(f"  ell_p'      = {ell_p_prime}")
    print(f"  ell_p''     = {ell_p_double}")
    print(f"  L(ell_p)    = {L_ell_p_simplified}")

    # Verify it equals b(xi, t) * 1 = (1 - xi)/t - r*xi
    expected_put = (1 - xi) / t - r * xi
    diff_put = sp.simplify(L_ell_p - expected_put)
    print(f"  L(ell_p) - expected = {diff_put}")
    assert diff_put == 0, f"Put L(ell_p) mismatch: {diff_put}"
    print("  PASS: L(ell_p) = (1 - xi)/t - r*xi")
    print()

    # ----------------------------------------------------------------
    # Put bound: L(ell_p) <= 0  for  xi >= 1
    # ----------------------------------------------------------------
    print("=" * 60)
    print("CHECK 2:  Put exercise-boundary bound")
    print("=" * 60)

    # At xi = 1:  L(ell_p)|_{xi=1} = (1-1)/t - r*1 = -r
    L_at_1 = L_ell_p_simplified.subs(xi, 1)
    print(f"  L(ell_p) at xi=1 = {sp.simplify(L_at_1)}")
    assert sp.simplify(L_at_1 + r) == 0, "L(ell_p) at xi=1 should be -r"
    print("  PASS: L(ell_p)|_{xi=1} = -r  (<=0 since r >= 0)")

    # Show L(ell_p) is decreasing in xi (the derivative wrt xi):
    dL_dxi_put = sp.diff(L_ell_p_simplified, xi)
    dL_dxi_put_simplified = sp.simplify(dL_dxi_put)
    print(f"  d/dxi L(ell_p) = {dL_dxi_put_simplified}")

    # Expected: -1/t - r, which is < 0 for t > 0 and r >= 0
    expected_deriv = -1 / t - r
    diff_deriv = sp.simplify(dL_dxi_put_simplified - expected_deriv)
    assert diff_deriv == 0, f"Derivative mismatch: {diff_deriv}"
    print(f"  PASS: d/dxi L(ell_p) = -1/t - r  (<0 for t > 0, r >= 0)")
    print(f"  => L(ell_p) <= -r <= 0  for all xi >= 1")
    print(f"  => Necessary bound: xi_p*(t) >= 1  (positive payoff is binding)")
    print()

    # ----------------------------------------------------------------
    print("=" * 60)
    print("CHECK 3:  L applied to the call's in-the-money branch")
    print("=" * 60)

    # Call in-the-money branch: ell_c(xi) = 1 - xi,  for xi < 1
    ell_c = 1 - xi
    ell_c_prime = sp.diff(ell_c, xi)       # = -1
    ell_c_double = sp.diff(ell_c, xi, 2)   # = 0

    L_ell_c = (
        sp.Rational(1, 2) * sigma**2 * xi**2 * ell_c_double
        + b * ell_c_prime
    )
    L_ell_c_simplified = sp.simplify(L_ell_c)

    print(f"  ell_c       = {ell_c}")
    print(f"  ell_c'      = {ell_c_prime}")
    print(f"  ell_c''     = {ell_c_double}")
    print(f"  L(ell_c)    = {L_ell_c_simplified}")

    # Verify it equals -b(xi, t) = -(1-xi)/t + r*xi = (xi-1)/t + r*xi
    expected_call = (xi - 1) / t + r * xi
    diff_call = sp.simplify(L_ell_c - expected_call)
    print(f"  L(ell_c) - expected = {diff_call}")
    assert diff_call == 0, f"Call L(ell_c) mismatch: {diff_call}"
    print("  PASS: L(ell_c) = (xi - 1)/t + r*xi")
    print()

    # ----------------------------------------------------------------
    # Call bound: L(ell_c) <= 0  for the exercise region
    # ----------------------------------------------------------------
    print("=" * 60)
    print("CHECK 4:  Call exercise-boundary bound")
    print("=" * 60)

    # Solve L(ell_c) <= 0 for xi:
    #   (xi - 1)/t + r*xi <= 0
    #   xi/t - 1/t + r*xi <= 0
    #   xi*(1/t + r) <= 1/t
    #   xi <= 1/(1 + r*t)
    bound_call = sp.Rational(1, 1) / (1 + r * t)

    # Verify: substitute xi = 1/(1+rt) into L(ell_c), should give 0
    L_at_bound = L_ell_c_simplified.subs(xi, bound_call)
    L_at_bound_simplified = sp.simplify(L_at_bound)
    print(f"  L(ell_c) at xi = 1/(1+rt) = {L_at_bound_simplified}")
    assert L_at_bound_simplified == 0, (
        f"L(ell_c) at the bound should be 0, got {L_at_bound_simplified}"
    )
    print("  PASS: L(ell_c)|_{xi=1/(1+rt)} = 0 (operator threshold is exact)")

    # Show L(ell_c) is increasing in xi (so L <= 0 iff xi <= bound):
    dL_dxi_call = sp.diff(L_ell_c_simplified, xi)
    dL_dxi_call_simplified = sp.simplify(dL_dxi_call)
    print(f"  d/dxi L(ell_c) = {dL_dxi_call_simplified}")

    # Expected: 1/t + r, which is > 0
    expected_call_deriv = 1 / t + r
    diff_call_deriv = sp.simplify(dL_dxi_call_simplified - expected_call_deriv)
    assert diff_call_deriv == 0, f"Call derivative mismatch: {diff_call_deriv}"
    print(f"  PASS: d/dxi L(ell_c) = 1/t + r  (>0 for t > 0)")
    print(f"  => L(ell_c) <= 0  iff  xi <= 1/(1+rt)")
    print(f"  => Operator threshold gives necessary condition: xi_c*(t) <= 1/(1+rt)")
    print(f"     (Note: This threshold does not prove the finite-time boundary attains it.)")
    print()

    # ----------------------------------------------------------------
    # Necessary bound formula evaluated at t = T
    # ----------------------------------------------------------------
    print("=" * 60)
    print("CHECK 5:  Algebraic evaluation of call bound formula at t = T")
    print("=" * 60)

    T = sp.Symbol("T", positive=True)
    call_bound_at_T = bound_call.subs(t, T)
    print(f"  Call bound formula at t=T: 1/(1+rT) = {call_bound_at_T}")
    assert sp.simplify(call_bound_at_T - 1 / (1 + r * T)) == 0
    print("  PASS: Formula evaluates algebraically to 1/(1+rT)")

    # For r = 0: the formula becomes 1
    call_r0 = call_bound_at_T.subs(r, 0)
    print(f"  Call bound formula at t=T, r=0: {call_r0}")
    assert call_r0 == 1, f"Expected 1, got {call_r0}"
    print("  PASS: Call bound formula at t=T with r=0 evaluates to 1")
    print("  (Note: This checks formula algebra only. The actual expiry limit")
    print("   xi_c*(T-) = 1/(1+rT) is an external referenced result from")
    print("   Bokes & Sevcovic 2011, not proven by this substitution.)")
    print()

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    print("All checks passed.  What they establish:")
    print()
    print("1. L(ell_p) = (1-xi)/t - r*xi, evaluated on the put's linear")
    print("   in-the-money branch (xi > 1), without differentiating")
    print("   through the payoff kink.")
    print()
    print("2. L(ell_p) <= 0 for all xi >= 1  (since L(ell_p) is")
    print("   decreasing in xi and equals -r <= 0 at xi = 1).")
    print("   The binding constraint is positive payoff: xi_p*(t) >= 1.")
    print()
    print("3. L(ell_c) = (xi-1)/t + r*xi, evaluated on the call's")
    print("   linear in-the-money branch (xi < 1).")
    print()
    print("4. L(ell_c) <= 0  iff  xi <= 1/(1+rt).  The zero at")
    print("   xi = 1/(1+rt) is an operator threshold for the linear")
    print("   branch, establishing the necessary bound xi_c*(t) <= 1/(1+rt).")
    print("   It does not prove that the finite-time optimal boundary attains it.")
    print()
    print("5. Evaluating the bound formula 1/(1+rt) at t = T yields")
    print("   1/(1+rT) (and 1 for r = 0). This checks the formula's algebra")
    print("   only. The actual boundary limit xi_c*(T-) = 1/(1+rT) is an")
    print("   established referenced result (Bokes & Sevcovic 2011), not an")
    print("   independent proof established by this substitution.")
    print()
    print("These are algebraic facts about the reduced operator applied")
    print("to linear functions.  They do not verify the financial")
    print("modelling assumptions, the existence of free boundaries, or")
    print("their asymptotic convergence at expiry.")


if __name__ == "__main__":
    main()
