"""
Unit tests for similarity spatial differential operators (Milestone 8).
"""

import math
import numpy as np
import pytest
from asian_ff.operators import build_similarity_spatial_operator


def test_grid_validation_rejects_invalid_inputs():
    """Verify that build_similarity_spatial_operator rejects invalid grids."""
    t = 0.5
    sigma = 0.3
    r = 0.05

    # 1. Nonfinite grid
    with pytest.raises(ValueError, match="finite values"):
        build_similarity_spatial_operator(np.array([0.0, np.nan, 2.0]), t, sigma, r)
    with pytest.raises(ValueError, match="finite values"):
        build_similarity_spatial_operator(np.array([0.0, 1.0, np.inf]), t, sigma, r)

    # 2. Descending grid (negative spacing)
    with pytest.raises(ValueError, match="strictly positive spacing"):
        build_similarity_spatial_operator(np.array([2.0, 1.0, 0.0]), t, sigma, r)

    # 3. Non-increasing grid (zero spacing)
    with pytest.raises(ValueError, match="strictly positive spacing"):
        build_similarity_spatial_operator(np.array([0.0, 1.0, 1.0]), t, sigma, r)

    # 4. Non-uniform grid
    with pytest.raises(ValueError, match="uniformly spaced"):
        build_similarity_spatial_operator(np.array([0.0, 1.0, 1.5]), t, sigma, r)

    # 5. Grid not starting at 0
    with pytest.raises(ValueError, match="start at 0.0"):
        build_similarity_spatial_operator(np.array([0.1, 1.1, 2.1]), t, sigma, r)


def test_upper_boundary_row_is_zero():
    """Verify that row N of the spatial operator is explicitly zero (reserved for Dirichlet)."""
    xi_grid = np.linspace(0.0, 2.0, 201)
    op = build_similarity_spatial_operator(xi_grid, t=0.5, sigma=0.3, r=0.05)

    N = len(xi_grid) - 1
    # Check that row N entries are zero
    assert op.lower[N - 1] == 0.0
    assert op.main[N] == 0.0
    assert op.row_sums()[N] == 0.0
    """Verify that the hybrid operator has zero row sums and nonnegative off-diagonals."""
    xi_grid = np.linspace(0.0, 4.0, 401)  # h = 0.01
    t = 0.5
    sigma = 0.3
    r = 0.05

    op = build_similarity_spatial_operator(xi_grid, t=t, sigma=sigma, r=r, scheme="hybrid")

    # 1. Row sums must be 0 within scaled tolerance
    row_sums = op.row_sums()
    assert np.allclose(row_sums, 0.0, atol=1e-11)

    # 2. Hybrid off-diagonals must be non-negative (M-matrix generator)
    assert np.all(op.lower >= -1e-14), "Lower diagonal contains negative entries."
    assert np.all(op.upper >= -1e-14), "Upper diagonal contains negative entries."


def test_drift_signs_and_switching():
    """Verify that drift b changes sign and hybrid scheme switches between centered and upwind."""
    xi_grid = np.linspace(0.0, 3.0, 301)  # h = 0.01
    t = 0.5
    sigma = 0.3
    r = 0.05

    # b(xi, t) = (1 - xi)/t - r*xi
    # At xi = 0, b = 1/0.5 = 2.0 > 0.
    # At xi = 2.0, b = (1 - 2)/0.5 - 0.05*2 = -2.0 - 0.1 = -2.1 < 0.
    # Root of b(xi, t) is xi_0 = 1 / (1 + r*t) = 1 / 1.025 ~ 0.9756
    op = build_similarity_spatial_operator(xi_grid, t=t, sigma=sigma, r=r, scheme="hybrid")

    # Verify both centered and upwind rows exist
    mask = op.upwind_mask
    assert np.any(mask), "Upwinding should be active near xi = 0 where a(xi) is small."
    assert not np.all(mask), "Centered differences should be active where a(xi) is sufficiently large."
    assert 0.0 < op.upwind_fraction < 1.0


def test_constant_and_linear_profiles():
    """Verify that L acts correctly on constant and linear profiles."""
    xi_grid = np.linspace(0.0, 3.0, 301)
    t = 0.8
    sigma = 0.25
    r = 0.04
    h = xi_grid[1] - xi_grid[0]

    op = build_similarity_spatial_operator(xi_grid, t=t, sigma=sigma, r=r, scheme="hybrid")

    # 1. Constant profile u = 7.5 -> L u must be 0 everywhere within scaled roundoff tolerance
    u_const = np.full_like(xi_grid, 7.5)
    L_const = op.matvec(u_const)
    assert np.allclose(L_const, 0.0, atol=1e-10)

    # 2. Linear profile u = xi -> u_xixi = 0, u_xi = 1.
    # Analytic continuous value: L u = b(xi, t).
    # On interior nodes, both centered (u_{i+1}-u_{i-1})/(2h) and upwind differences
    # on a linear profile are EXACTLY equal to 1.0!
    # Therefore L_h u must equal b(xi_i, t) exactly for all interior nodes!
    u_linear = xi_grid.copy()
    L_linear = op.matvec(u_linear)

    b_exact = (1.0 - xi_grid) / t - r * xi_grid
    # Check interior nodes 1..N-1
    assert np.allclose(L_linear[1:-1], b_exact[1:-1], atol=1e-10)

    # At xi = 0 (row 0): (L_h u)_0 = (xi_1 - xi_0)/(t*h) = h/(t*h) = 1/t = b(0, t).
    assert math.isclose(L_linear[0], 1.0 / t, abs_tol=1e-10)


def test_quadratic_profile_detects_diffusion():
    """Verify that quadratic profile phi(xi) = xi^2 accurately tests the diffusion term a(xi).

    For phi(xi) = xi^2:
        phi_xi   = 2*xi
        phi_xixi = 2
        L phi = 2*a(xi) + 2*xi*b(xi, t) = sigma^2 * xi^2 + 2*xi*((1 - xi)/t - r*xi).

    Centered second difference (phi_{i+1} - 2*phi_i + phi_{i-1})/h^2 = 2 (exact for quadratic!).
    Centered first difference (phi_{i+1} - phi_{i-1})/(2h) = 2*xi_i (exact for quadratic!).
    Therefore, on any row using centered differences, L_h phi is ALGEBRAICALLY EXACT!
    """
    xi_grid = np.linspace(0.0, 3.0, 301)
    t = 0.5
    sigma = 0.4
    r = 0.05

    op_centered = build_similarity_spatial_operator(xi_grid, t=t, sigma=sigma, r=r, scheme="centered")

    phi = xi_grid**2
    L_phi = op_centered.matvec(phi)

    a_exact = 0.5 * (sigma**2) * (xi_grid**2)
    b_exact = (1.0 - xi_grid) / t - r * xi_grid
    expected_L_phi = 2.0 * a_exact + 2.0 * xi_grid * b_exact

    # Exclude boundary rows 0 and -1
    assert np.allclose(L_phi[1:-1], expected_L_phi[1:-1], atol=1e-12)


def test_quartic_profile_convergence_rates():
    """Verify convergence rates on a quartic profile phi(xi) = xi^4 on a fixed interior subinterval.

    For phi(xi) = xi^4:
        phi_xi   = 4*xi^3
        phi_xixi = 12*xi^2
        L phi    = 12*a(xi)*xi^2 + 4*b(xi, t)*xi^3.

    On a fixed interior subinterval [1.5, 2.5]:
      - Centered scheme must show second-order convergence O(h^2): error ratio ~ 4.
      - Forced upwind scheme must show first-order convergence O(h): error ratio ~ 2.
    """
    t = 0.5
    sigma = 0.3
    r = 0.05
    L_domain = 4.0

    xi_sub_min, xi_sub_max = 1.5, 2.5

    def compute_max_error(N_intervals: int, scheme: str) -> float:
        grid = np.linspace(0.0, L_domain, N_intervals + 1)
        op = build_similarity_spatial_operator(grid, t=t, sigma=sigma, r=r, scheme=scheme)

        phi = grid**4
        L_num = op.matvec(phi)

        a_exact = 0.5 * (sigma**2) * (grid**2)
        b_exact = (1.0 - grid) / t - r * grid
        L_exact = 12.0 * a_exact * (grid**2) + 4.0 * b_exact * (grid**3)

        # Restrict strictly to interior subinterval [1.5, 2.5]
        sub_mask = (grid >= xi_sub_min) & (grid <= xi_sub_max)
        error = np.max(np.abs(L_num[sub_mask] - L_exact[sub_mask]))
        return float(error)

    # 1. Centered difference second-order convergence O(h^2)
    err_c_100 = compute_max_error(100, scheme="centered")
    err_c_200 = compute_max_error(200, scheme="centered")
    err_c_400 = compute_max_error(400, scheme="centered")

    ratio_c_1 = err_c_100 / err_c_200
    ratio_c_2 = err_c_200 / err_c_400
    order_c_1 = math.log2(ratio_c_1)
    order_c_2 = math.log2(ratio_c_2)

    # Centered order should be approximately 2.0 (e.g. 1.95 - 2.05)
    assert 1.90 <= order_c_1 <= 2.10, f"Expected O(h^2) centered order ~ 2, got {order_c_1:.3f}"
    assert 1.90 <= order_c_2 <= 2.10, f"Expected O(h^2) centered order ~ 2, got {order_c_2:.3f}"

    # 2. Forced upwind first-order convergence O(h)
    err_u_100 = compute_max_error(100, scheme="upwind")
    err_u_200 = compute_max_error(200, scheme="upwind")
    err_u_400 = compute_max_error(400, scheme="upwind")

    ratio_u_1 = err_u_100 / err_u_200
    ratio_u_2 = err_u_200 / err_u_400
    order_u_1 = math.log2(ratio_u_1)
    order_u_2 = math.log2(ratio_u_2)

    # Upwind order should be approximately 1.0 (e.g. 0.95 - 1.05)
    assert 0.90 <= order_u_1 <= 1.10, f"Expected O(h) upwind order ~ 1, got {order_u_1:.3f}"
    assert 0.90 <= order_u_2 <= 1.10, f"Expected O(h) upwind order ~ 1, got {order_u_2:.3f}"
