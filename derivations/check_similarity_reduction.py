"""
Symbolic verification of the similarity reduction (D1–D2).

Starting from V = S * u(A/S, t), this script:
  1. Computes V_t, V_S, V_SS and V_A symbolically.
  2. Substitutes them into the 2D Asian Black–Scholes continuation PDE.
  3. Divides by S and simplifies.
  4. Compares the result with the independently stated 1D reduced PDE.
  5. Asserts that their difference is identically zero.

This checks the algebra of the reduction.  It does not verify the
financial modelling assumptions on which the 2D PDE rests.

References: Methodology sections 2–3; Blueprint milestones D1–D2.
"""

import sympy as sp

def main():
    # ----------------------------------------------------------------
    # Symbols
    # ----------------------------------------------------------------
    S, A, t, T = sp.symbols("S A t T", positive=True)
    r, sigma = sp.symbols("r sigma", positive=True)
    xi = sp.Symbol("xi", positive=True)  # xi = A/S

    # u is an arbitrary function of (xi, t)
    u = sp.Function("u")

    # ----------------------------------------------------------------
    # Step 1: Build V = S * u(A/S, t) and compute derivatives
    # ----------------------------------------------------------------
    xi_expr = A / S  # xi in terms of S, A
    V = S * u(xi_expr, t)

    V_t  = sp.diff(V, t)
    V_S  = sp.diff(V, S)
    V_SS = sp.diff(V, S, 2)
    V_A  = sp.diff(V, A)

    print("=== Transformed derivatives (raw) ===")
    print(f"V_t  = {V_t}")
    print(f"V_A  = {V_A}")
    print(f"V_S  = {V_S}")
    print(f"V_SS = {V_SS}")
    print()

    # ----------------------------------------------------------------
    # Step 2: Substitute into the 2D PDE
    #
    #   L2V := V_t + (1/2)*sigma^2*S^2*V_SS + r*S*V_S
    #          + (S - A)/t * V_A - r*V = 0
    # ----------------------------------------------------------------
    L2V = (
        V_t
        + sp.Rational(1, 2) * sigma**2 * S**2 * V_SS
        + r * S * V_S
        + (S - A) / t * V_A
        - r * V
    )

    # Divide by S (positive, so this is safe)
    L2V_over_S = sp.simplify(L2V / S)

    # Replace A/S -> xi so the result is in terms of xi and t
    L2V_reduced = L2V_over_S.subs(A / S, xi).subs(A, xi * S)
    L2V_reduced = sp.simplify(L2V_reduced)

    print("=== 2D PDE / S, expressed in (xi, t) ===")
    print(f"  {L2V_reduced}")
    print()

    # ----------------------------------------------------------------
    # Step 3: State the expected 1D reduced PDE independently
    #
    #   u_t + (1/2)*sigma^2*xi^2*u_{xi xi}
    #       + b(xi,t)*u_xi = 0
    #
    #   where b(xi, t) = (1 - xi)/t - r*xi
    # ----------------------------------------------------------------
    b = (1 - xi) / t - r * xi

    expected = (
        sp.diff(u(xi, t), t)
        + sp.Rational(1, 2) * sigma**2 * xi**2 * sp.diff(u(xi, t), xi, 2)
        + b * sp.diff(u(xi, t), xi)
    )

    print("=== Expected 1D PDE (independently stated) ===")
    print(f"  {expected}")
    print()

    # ----------------------------------------------------------------
    # Step 4: Compute the difference and simplify
    # ----------------------------------------------------------------
    # To compare, we need L2V_reduced in terms of u(xi, t).
    # The substitution A/S -> xi already did this structurally, but
    # SymPy may still carry S in intermediate forms.  We eliminate S by
    # noting that in the reduced form no S should remain.  If S persists,
    # something is wrong.
    #
    # A cleaner approach: rebuild L2V_reduced directly from the
    # derivative formulas.
    # ----------------------------------------------------------------

    # Rebuild from the known derivative formulas (methodology §3)
    u_t   = sp.diff(u(xi, t), t)
    u_xi  = sp.diff(u(xi, t), xi)
    u_xixi = sp.diff(u(xi, t), xi, 2)

    # Transformed derivatives in terms of u(xi, t):
    #   V_t  = S * u_t
    #   V_A  = u_xi
    #   V_S  = u - xi * u_xi
    #   V_SS = xi^2 / S * u_xixi
    Vt_sub  = S * u_t
    VA_sub  = u_xi
    VS_sub  = u(xi, t) - xi * u_xi
    VSS_sub = xi**2 / S * u_xixi

    L2V_sub = (
        Vt_sub
        + sp.Rational(1, 2) * sigma**2 * S**2 * VSS_sub
        + r * S * VS_sub
        + (S - S * xi) / t * VA_sub  # (S - A)/t with A = S*xi
        - r * S * u(xi, t)
    )

    L2V_sub_over_S = sp.expand(L2V_sub / S)

    print("=== 2D PDE / S via direct formula substitution ===")
    print(f"  {L2V_sub_over_S}")
    print()

    # Difference with the expected 1D PDE
    diff = sp.simplify(L2V_sub_over_S - expected)
    print(f"=== Difference (should be 0) ===")
    print(f"  {diff}")
    print()

    # Also verify the fully symbolic substitution route
    diff2 = sp.simplify(L2V_reduced - expected)
    print(f"=== Difference via full symbolic route (should be 0) ===")
    print(f"  {diff2}")
    print()

    # ----------------------------------------------------------------
    # Step 5: Assert zero residual
    # ----------------------------------------------------------------
    assert diff == 0, f"Direct substitution residual is non-zero: {diff}"
    assert diff2 == 0, f"Symbolic substitution residual is non-zero: {diff2}"

    print("PASS: Both residuals are identically zero.")
    print("The similarity reduction V = S*u(A/S, t) is algebraically verified.")


if __name__ == "__main__":
    main()
