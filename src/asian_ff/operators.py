"""
Similarity-coordinate spatial operator discretization (Milestone 8).

Discretizes the shared continuation PDE operator on a uniform similarity grid:
    L u = a(xi) u_xixi + b(xi, t) u_xi,
where:
    a(xi)   = 0.5 * sigma^2 * xi^2,
    b(xi, t) = (1 - xi) / t - r * xi.

Discretization Schemes:
  - Hybrid M-matrix scheme: Centered differences where the mesh Peclet condition
    |b| * h <= 2 * a holds (enforced sign-safely so that a/h^2 - |b|/(2h) >= 0);
    generator upwinding otherwise.
  - Generator Upwinding Sign Convention:
    The evolution equation is u_t + L(t) u = 0, integrated backward in calendar time.
    In terms of forward time-to-maturity tau = T - t, the transport term is
    u_tau - b(xi, t) u_xi = 0, so the transport velocity in forward tau is -b.
    * When b > 0, the transport velocity is negative (information travels right to left),
      so the upwind node is i + 1: forward difference (u_{i+1} - u_i) / h.
    * When b < 0, the transport velocity is positive (information travels left to right),
      so the upwind node is i - 1: backward difference (u_i - u_{i-1}) / h.
    This guarantees non-negative off-diagonals and zero row sums (M-matrix generator).

Boundary Handling:
  - At xi = 0 (row 0), the degenerate equation u_t + (1/t) u_xi = 0 is discretized as:
      (L_h u)_0 = (u_1 - u_0) / (t * h).
    Exact benchmark value beta(t) is NOT prescribed as a lower Dirichlet condition.
  - At xi = L (row N), the row is explicitly reserved for prescribed Dirichlet data
    and set to zero. Prescribed boundary values are applied during time stepping.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class TridiagonalOperator:
    """Three-diagonal storage for a 1D spatial discretization operator.

    Diagonals:
        lower: shape (N,), entry lower[i-1] is L_{i, i-1} for i = 1, ..., N.
        main:  shape (N+1,), entry main[i] is L_{i, i} for i = 0, ..., N.
        upper: shape (N,), entry upper[i] is L_{i, i+1} for i = 0, ..., N-1.
    """

    lower: np.ndarray
    main: np.ndarray
    upper: np.ndarray
    h: float
    xi_grid: np.ndarray
    t: float
    sigma: float
    r: float
    upwind_mask: np.ndarray  # Boolean mask of length N-1 for interior nodes 1..N-1

    @property
    def num_nodes(self) -> int:
        return len(self.main)

    @property
    def upwind_fraction(self) -> float:
        """Fraction of interior nodes using upwinding."""
        if len(self.upwind_mask) == 0:
            return 0.0
        return float(np.mean(self.upwind_mask))

    def row_sums(self) -> np.ndarray:
        """Compute row sums of the tridiagonal matrix."""
        N = len(self.main) - 1
        sums = np.zeros(N + 1, dtype=np.float64)
        # Row 0
        sums[0] = self.main[0] + self.upper[0]
        # Interior rows 1..N-1
        sums[1:N] = self.lower[: N - 1] + self.main[1:N] + self.upper[1:N]
        # Row N
        sums[N] = self.lower[N - 1] + self.main[N]
        return sums

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Compute matrix-vector product L * u in O(N) operations."""
        u_arr = np.asarray(u, dtype=np.float64)
        if len(u_arr) != self.num_nodes:
            raise ValueError(f"Vector length {len(u_arr)} does not match operator size {self.num_nodes}")

        N = self.num_nodes - 1
        result = np.zeros(self.num_nodes, dtype=np.float64)
        # Row 0
        result[0] = self.main[0] * u_arr[0] + self.upper[0] * u_arr[1]
        # Interior rows 1..N-1
        result[1:N] = (
            self.lower[: N - 1] * u_arr[: N - 1]
            + self.main[1:N] * u_arr[1:N]
            + self.upper[1:N] * u_arr[2 : N + 1]
        )
        # Row N
        result[N] = self.lower[N - 1] * u_arr[N - 1] + self.main[N] * u_arr[N]
        return result

    def to_dense(self) -> np.ndarray:
        """Construct full dense (N+1, N+1) matrix for validation and inspection."""
        n = self.num_nodes
        mat = np.zeros((n, n), dtype=np.float64)
        np.fill_diagonal(mat, self.main)
        np.fill_diagonal(mat[1:, :-1], self.lower)
        np.fill_diagonal(mat[:-1, 1:], self.upper)
        return mat

    def to_banded(self) -> np.ndarray:
        """Construct (3, N+1) banded matrix for scipy.linalg.solve_banded.

        Format:
            ab[0, 1:] = upper
            ab[1, :]  = main
            ab[2, :-1]= lower
        """
        n = self.num_nodes
        ab = np.zeros((3, n), dtype=np.float64)
        ab[0, 1:] = self.upper
        ab[1, :] = self.main
        ab[2, :-1] = self.lower
        return ab


def build_similarity_spatial_operator(
    xi_grid: np.ndarray,
    t: float,
    sigma: float,
    r: float,
    scheme: str = "hybrid",
) -> TridiagonalOperator:
    """Build the tridiagonal spatial operator L on a uniform similarity grid.

    Args:
        xi_grid: 1D array of uniform similarity coordinates xi_i = i * h.
        t: Calendar time (t > 0).
        sigma: Volatility (sigma > 0).
        r: Risk-free rate (r >= 0).
        scheme: Discretization scheme: 'hybrid' (default), 'centered', or 'upwind'.

    Returns:
        TridiagonalOperator containing lower, main, upper diagonals and diagnostics.
    """
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"Time t must be a finite positive number, got {t}")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"Volatility sigma must be a finite positive number, got {sigma}")
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r < 0.0:
        raise ValueError(f"Rate r must be a finite non-negative number, got {r}")

    if not isinstance(xi_grid, np.ndarray) or xi_grid.ndim != 1 or len(xi_grid) < 3:
        raise ValueError("xi_grid must be a 1D NumPy array with at least 3 nodes.")

    if not np.all(np.isfinite(xi_grid)):
        raise ValueError("xi_grid must contain finite values (no NaN or infinity).")

    diffs = np.diff(xi_grid)
    h = float(diffs[0])
    if h <= 0.0 or not np.all(diffs > 0.0):
        raise ValueError("xi_grid must have strictly positive spacing h > 0 and be strictly increasing.")
    if not np.allclose(diffs, h, rtol=1e-10, atol=1e-12):
        raise ValueError("xi_grid must be uniformly spaced.")
    if not math.isclose(xi_grid[0], 0.0, abs_tol=1e-12):
        raise ValueError(f"xi_grid must start at 0.0, got {xi_grid[0]}")

    num_nodes = len(xi_grid)
    N = num_nodes - 1

    lower = np.zeros(N, dtype=np.float64)
    main = np.zeros(num_nodes, dtype=np.float64)
    upper = np.zeros(N, dtype=np.float64)
    upwind_mask = np.zeros(N - 1, dtype=bool)

    h2 = h * h

    # 1. Row 0: Degenerate PDE row at xi = 0: (L_h u)_0 = (u_1 - u_0) / (t * h)
    # Notice: a(0) = 0, b(0, t) = 1/t > 0.
    main[0] = -1.0 / (t * h)
    upper[0] = 1.0 / (t * h)

    # 2. Interior rows 1 <= i <= N - 1
    xi_int = xi_grid[1:N]
    a_int = 0.5 * (sigma**2) * (xi_int**2)
    b_int = (1.0 - xi_int) / t - r * xi_int

    for idx, (xi_i, a_i, b_i) in enumerate(zip(xi_int, a_int, b_int)):
        row = idx + 1
        # Sign-safe mesh Peclet condition: centered differences require a/h^2 - |b|/(2h) >= 0
        # This guarantees lower >= 0 and upper >= 0 strictly without relying on absolute tolerances.
        centered_lower_offdiag = a_i / h2 - abs(b_i) / (2.0 * h)
        peclet_ok = (centered_lower_offdiag >= 0.0)

        use_upwind = False
        if scheme == "hybrid":
            use_upwind = not peclet_ok
        elif scheme == "centered":
            use_upwind = False
        elif scheme == "upwind":
            use_upwind = True
        else:
            raise ValueError(f"Unknown scheme '{scheme}'; expected 'hybrid', 'centered', or 'upwind'.")

        upwind_mask[idx] = use_upwind

        if not use_upwind:
            # Centered differences:
            # u_xixi ~ (u_{i+1} - 2 u_i + u_{i-1}) / h^2
            # u_xi   ~ (u_{i+1} - u_{i-1}) / (2 h)
            lower[row - 1] = a_i / h2 - b_i / (2.0 * h)
            main[row] = -2.0 * a_i / h2
            upper[row] = a_i / h2 + b_i / (2.0 * h)
        else:
            # Generator upwinding: transport velocity in forward tau is -b
            if b_i > 0.0:
                # Velocity -b < 0: transport right-to-left, forward difference (u_{i+1} - u_i) / h
                lower[row - 1] = a_i / h2
                main[row] = -2.0 * a_i / h2 - b_i / h
                upper[row] = a_i / h2 + b_i / h
            else:
                # Velocity -b >= 0: transport left-to-right, backward difference (u_i - u_{i-1}) / h
                lower[row - 1] = a_i / h2 - b_i / h
                main[row] = -2.0 * a_i / h2 + b_i / h
                upper[row] = a_i / h2

    # 3. Row N: Upper boundary row is explicitly reserved for prescribed Dirichlet data
    # and initialized to zero.
    lower[N - 1] = 0.0
    main[N] = 0.0

    return TridiagonalOperator(
        lower=lower,
        main=main,
        upper=upper,
        h=h,
        xi_grid=xi_grid,
        t=t,
        sigma=sigma,
        r=r,
        upwind_mask=upwind_mask,
    )
