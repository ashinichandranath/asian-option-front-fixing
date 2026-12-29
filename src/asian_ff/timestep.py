"""
Midpoint Crank-Nicolson time stepping for the similarity-coordinate PDE (Milestone 8).

Implements the time-stepping scheme for the backward continuation equation:
    u_t + L(t) u = 0,
marching backward in calendar time from t_old to t_new (t_new < t_old).

Discretization:
    dt = t_old - t_new > 0,
    t_mid = (t_old + t_new) / 2.
    (I - dt/2 * L_mid) u_new = (I + dt/2 * L_mid) u_old.

Boundary Conventions:
  - At xi = 0 (lower endpoint), the degenerate PDE equation (L_mid u)_0 is integrated
    naturally as the first equation of the tridiagonal system.
  - At xi = L (upper endpoint), the Dirichlet condition u(L, t_new) = g_new is imposed.
    Both the old-time contribution (0.5 * dt * L_{upper, N-1} * g_old) and the
    new-time contribution (0.5 * dt * L_{upper, N-1} * g_new) are correctly included
    in the neighboring interior equation at node N - 1.

Stability and Oscillation Notice:
  Crank-Nicolson is unconditionally A-stable and second-order accurate in time.
  However, A-stability does NOT guarantee L-stability, unconditional positivity, or
  absence of spurious oscillations for nonsmooth data, because the amplification
  factor approaches -1 as the magnitude of discrete spatial eigenvalues grows.
  Oscillatory damping depends generally on dt * |lambda_h|, with spatial diffusion
  stiffness scaling as dt * a(xi) / h^2 and advection stiffness scaling as dt * |b| / h.
  Do not use dt / h alone as the general criterion.
  For the smooth linear benchmark, u_xixi = 0 so stiff high-frequency modes are not excited.
"""

import math
from typing import Callable, Optional, Tuple, Union
import numpy as np

from .linalg import solve_tridiagonal
from .operators import TridiagonalOperator, build_similarity_spatial_operator


def exact_linear_benchmark_solution(
    xi: Union[float, np.ndarray],
    t: float,
    T: float,
    r: float,
) -> Union[float, np.ndarray]:
    """Evaluate the exact linear benchmark solution u(xi, t) = alpha(t)*xi + beta(t).

    Verified in Milestone 6:
      Terminal condition: u(xi, T) = xi.
      For r > 0:
        alpha(t) = (t / T) * exp(-r * (T - t))
        beta(t)  = -expm1(-r * (T - t)) / (r * T)
      For r = 0:
        alpha(t) = t / T
        beta(t)  = (T - t) / T
    """
    if t <= 0.0 or T <= 0.0 or t > T:
        raise ValueError(f"Invalid time bounds: expected 0 < t <= T, got t={t}, T={T}")
    if r < 0.0:
        raise ValueError(f"Rate r must be non-negative, got {r}")

    tau = T - t
    if r > 0.0:
        alpha = (t / T) * math.exp(-r * tau)
        beta = -math.expm1(-r * tau) / (r * T)
    else:
        alpha = t / T
        beta = (T - t) / T

    if isinstance(xi, np.ndarray):
        return alpha * xi + beta
    return float(alpha * float(xi) + beta)


def crank_nicolson_step(
    u_old: np.ndarray,
    t_old: float,
    t_new: float,
    xi_grid: np.ndarray,
    sigma: float,
    r: float,
    upper_dirichlet_new: float,
    upper_dirichlet_old: Optional[float] = None,
    scheme: str = "hybrid",
) -> np.ndarray:
    """Advance the solution by one backward calendar-time step using midpoint Crank-Nicolson.

    Args:
        u_old: Solution array of shape (N + 1,) at calendar time t_old.
        t_old: Calendar time at start of step (t_old > t_new).
        t_new: Calendar time at end of step (t_new < t_old).
        xi_grid: 1D array of uniform similarity coordinates xi of length N + 1.
        sigma: Volatility (sigma > 0).
        r: Risk-free rate (r >= 0).
        upper_dirichlet_new: Exact prescribed boundary value at xi = L, time t_new.
        upper_dirichlet_old: Prescribed boundary value at xi = L, time t_old (defaults to u_old[-1]).
        scheme: Spatial discretization scheme ('hybrid', 'centered', or 'upwind').

    Returns:
        u_new: Solution array of shape (N + 1,) at calendar time t_new.
    """
    if isinstance(t_old, bool) or not isinstance(t_old, (int, float)) or not math.isfinite(t_old):
        raise ValueError(f"Calendar time t_old must be a finite number, got {t_old}")
    if isinstance(t_new, bool) or not isinstance(t_new, (int, float)) or not math.isfinite(t_new):
        raise ValueError(f"Calendar time t_new must be a finite number, got {t_new}")
    if t_new >= t_old:
        raise ValueError(f"Backward time marching requires t_new < t_old: got t_new={t_new}, t_old={t_old}")
    if t_new <= 0.0:
        raise ValueError(f"Calendar time t_new must be strictly positive, got {t_new}")

    if not isinstance(u_old, np.ndarray) or not np.all(np.isfinite(u_old)):
        raise ValueError("Solution vector u_old must be a NumPy array with finite values.")

    if isinstance(upper_dirichlet_new, bool) or not isinstance(upper_dirichlet_new, (int, float)) or not math.isfinite(upper_dirichlet_new):
        raise ValueError(f"upper_dirichlet_new must be a finite number, got {upper_dirichlet_new}")
    g_new = float(upper_dirichlet_new)

    if upper_dirichlet_old is not None:
        if isinstance(upper_dirichlet_old, bool) or not isinstance(upper_dirichlet_old, (int, float)) or not math.isfinite(upper_dirichlet_old):
            raise ValueError(f"upper_dirichlet_old must be a finite number, got {upper_dirichlet_old}")
        g_old = float(upper_dirichlet_old)
    else:
        g_old = float(u_old[-1])

    dt = t_old - t_new
    t_mid = 0.5 * (t_old + t_new)

    N = len(xi_grid) - 1
    if len(u_old) != N + 1:
        raise ValueError(f"Length of u_old ({len(u_old)}) must match xi_grid ({N + 1})")

    # Build operator at midpoint time t_mid
    L_mid = build_similarity_spatial_operator(
        xi_grid=xi_grid,
        t=t_mid,
        sigma=sigma,
        r=r,
        scheme=scheme,
    )

    # Unknowns are u_new[0..N-1] (system size N)
    # Left-hand matrix A = I - (dt/2) * L_mid for rows 0..N-1:
    #   main diagonal of length N
    #   lower diagonal of length N-1
    #   upper diagonal of length N-1
    A_main = 1.0 - 0.5 * dt * L_mid.main[:N]
    A_lower = -0.5 * dt * L_mid.lower[: N - 1]
    A_upper = -0.5 * dt * L_mid.upper[: N - 1]

    # Right-hand side rhs = (I + dt/2 * L_mid) * u_old for rows 0..N-1:
    rhs = np.zeros(N, dtype=np.float64)

    # Row 0: degenerate PDE row (involves u[0] and u[1])
    rhs[0] = (1.0 + 0.5 * dt * L_mid.main[0]) * u_old[0] + (0.5 * dt * L_mid.upper[0]) * u_old[1]

    # Interior rows 1..N-2:
    if N > 2:
        rhs[1 : N - 1] = (
            (0.5 * dt * L_mid.lower[: N - 2]) * u_old[: N - 2]
            + (1.0 + 0.5 * dt * L_mid.main[1 : N - 1]) * u_old[1 : N - 1]
            + (0.5 * dt * L_mid.upper[1 : N - 1]) * u_old[2:N]
        )

    # Row N-1: neighboring equation to upper boundary at node N
    # Old boundary value contribution from u_old[N]:
    rhs[N - 1] = (
        (0.5 * dt * L_mid.lower[N - 2]) * u_old[N - 2]
        + (1.0 + 0.5 * dt * L_mid.main[N - 1]) * u_old[N - 1]
        + (0.5 * dt * L_mid.upper[N - 1]) * g_old
    )

    # Add new boundary value contribution:
    # A_{N-1, N} * u_new[N] = (-0.5 * dt * L_mid.upper[N - 1]) * g_new
    # Moving to RHS subtracts this term, giving:
    rhs[N - 1] += 0.5 * dt * L_mid.upper[N - 1] * g_new

    # Solve N x N tridiagonal system
    u_new_int = solve_tridiagonal(A_lower, A_main, A_upper, rhs)

    # Assemble complete solution vector of length N + 1
    u_new = np.empty(N + 1, dtype=np.float64)
    u_new[:N] = u_new_int
    u_new[N] = g_new

    return u_new


def run_exact_linear_benchmark(
    xi_grid: np.ndarray,
    time_grid: np.ndarray,
    sigma: float,
    r: float,
    T: float,
    scheme: str = "hybrid",
) -> np.ndarray:
    """Run the exact linear benchmark solver from T down to the final time node.

    Args:
        xi_grid: 1D array of uniform similarity coordinates on [0, L].
        time_grid: 1D array of decreasing calendar times [T, ..., t_final].
        sigma: Volatility (sigma > 0).
        r: Risk-free rate (r >= 0).
        T: Maturity (T = time_grid[0]).
        scheme: Spatial discretization scheme ('hybrid', 'centered', or 'upwind').

    Returns:
        u_final: Numerical solution at the final calendar time time_grid[-1].
    """
    if not np.all(np.diff(time_grid) < 0):
        raise ValueError("time_grid must be strictly decreasing.")
    if not math.isclose(time_grid[0], T, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"time_grid[0] must equal maturity T: got {time_grid[0]}, T={T}")

    # Terminal condition at t = T: u(xi, T) = xi
    u = np.asarray(xi_grid, dtype=np.float64).copy()
    L = float(xi_grid[-1])

    for k in range(len(time_grid) - 1):
        t_old = float(time_grid[k])
        t_new = float(time_grid[k + 1])
        g_new = exact_linear_benchmark_solution(L, t_new, T, r)
        g_old = exact_linear_benchmark_solution(L, t_old, T, r)

        u = crank_nicolson_step(
            u_old=u,
            t_old=t_old,
            t_new=t_new,
            xi_grid=xi_grid,
            sigma=sigma,
            r=r,
            upper_dirichlet_new=g_new,
            upper_dirichlet_old=g_old,
            scheme=scheme,
        )

    return u
