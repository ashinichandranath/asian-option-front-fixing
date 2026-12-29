"""
Spatial and calendar-time grid generators for the Asian option solver (Milestone 7).

Generates:
  1. Front-fixing spatial grid on x in [0, 1] (uniform).
  2. Penalty spatial grid on xi in [0, xi_max] (uniform, with xi = 1 guaranteed).
  3. Penalty calendar-time grid from T down to t_h (uniform, decreasing).
  4. Front-fixing calendar-time grid from t_h down to t_min (quadratic, decreasing).

Shared Handover Endpoint Documentation:
  The penalty time grid runs over [t_h, T], returning nodes in decreasing order
  [T, ..., t_h].
  The front-fixing time grid runs over [t_min, t_h], returning nodes in decreasing order
  [t_h, ..., t_min].
  Both grids include their endpoints; neither includes t = 0.
  CRITICAL: When the two stages are combined into a complete solution trajectory,
  the shared handover time t_h must appear only once (for instance, via
  np.concatenate([t_penalty[:-1], t_front_fixing])).
"""

import math
import numpy as np


def build_x_grid(N: int) -> np.ndarray:
    """Build uniform front-fixing spatial grid on [0, 1].

    Args:
        N: Number of spatial intervals (must be a positive integer).

    Returns:
        1D NumPy array of shape (N + 1,) containing nodes from 0.0 to 1.0.
    """
    if isinstance(N, bool) or not isinstance(N, int) or N <= 0:
        raise ValueError(f"Interval count N must be a positive integer, got {N}")

    grid = np.linspace(0.0, 1.0, N + 1, dtype=np.float64)
    grid[0] = 0.0
    grid[-1] = 1.0
    return grid


def build_front_fixing_spatial_grid(N: int) -> np.ndarray:
    """Alias for build_x_grid."""
    return build_x_grid(N)


def build_xi_grid(dxi: float, xi_max: float) -> np.ndarray:
    """Build uniform penalty spatial grid on [0, xi_max], including xi = 1 exactly.

    Args:
        dxi: Spatial mesh size (must be strictly positive).
        xi_max: Maximum domain extent (must be >= 1.0).

    Returns:
        1D NumPy array of shape (N_xi + 1,) containing nodes from 0.0 to xi_max,
        with node xi = 1.0 guaranteed to be exact.

    Raises:
        ValueError: If dxi or xi_max is non-positive, if xi_max < 1.0, or if
            xi_max or 1.0 is not an integer multiple of dxi within floating-point tolerance.
    """
    if isinstance(dxi, bool) or not isinstance(dxi, (int, float)) or not math.isfinite(dxi) or dxi <= 0.0:
        raise ValueError(f"Spatial step dxi must be a finite positive number, got {dxi}")
    if isinstance(xi_max, bool) or not isinstance(xi_max, (int, float)) or not math.isfinite(xi_max) or xi_max <= 0.0:
        raise ValueError(f"Domain extent xi_max must be a finite positive number, got {xi_max}")

    # Check that xi_max is an integer multiple of dxi
    n_xi = round(xi_max / dxi)
    if not math.isclose(n_xi * dxi, xi_max, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"Incompatible grid parameters: xi_max={xi_max} is not an integer multiple of dxi={dxi}."
        )

    # Check that 1.0 is an integer multiple of dxi (so xi = 1 is an exact grid node)
    n_1 = round(1.0 / dxi)
    if not math.isclose(n_1 * dxi, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"Incompatible grid parameter: dxi={dxi} does not divide 1.0; xi = 1 would not be a grid node."
        )

    if xi_max < 1.0:
        raise ValueError(f"xi_max={xi_max} must be >= 1.0 so that xi = 1 is inside the domain.")

    grid = np.linspace(0.0, xi_max, n_xi + 1, dtype=np.float64)
    grid[0] = 0.0
    grid[n_1] = 1.0
    grid[-1] = float(xi_max)
    return grid


def build_penalty_spatial_grid(dxi: float, xi_max: float) -> np.ndarray:
    """Alias for build_xi_grid."""
    return build_xi_grid(dxi, xi_max)


def build_penalty_time_grid(T: float, t_h: float, M_p: int) -> np.ndarray:
    """Build uniform penalty stage calendar-time grid from T down to t_h.

    Nodes are ordered in strictly decreasing calendar time, ready for backward
    time marching from maturity T to the handover time t_h.

    Args:
        T: Maturity time (T > 0).
        t_h: Handover time (0 < t_h < T).
        M_p: Number of time intervals in penalty stage (positive integer).

    Returns:
        1D NumPy array of shape (M_p + 1,) with t_0 = T and t_{M_p} = t_h.
    """
    if isinstance(T, bool) or not isinstance(T, (int, float)) or not math.isfinite(T) or T <= 0.0:
        raise ValueError(f"Maturity T must be a finite positive number, got {T}")
    if isinstance(t_h, bool) or not isinstance(t_h, (int, float)) or not math.isfinite(t_h) or t_h <= 0.0:
        raise ValueError(f"Handover time t_h must be a finite positive number, got {t_h}")
    if t_h >= T:
        raise ValueError(f"Handover time t_h must be strictly less than T: got t_h={t_h}, T={T}")
    if isinstance(M_p, bool) or not isinstance(M_p, int) or M_p <= 0:
        raise ValueError(f"Interval count M_p must be a positive integer, got {M_p}")

    grid = np.linspace(T, t_h, M_p + 1, dtype=np.float64)
    grid[0] = float(T)
    grid[-1] = float(t_h)
    return grid


def build_front_fixing_time_grid(t_h: float, t_min: float, M: int) -> np.ndarray:
    r"""Build front-fixing quadratic calendar-time grid from t_h down to t_min.

    Formula:
        t_k = t_{\min} + (t_h - t_{\min})\left(1 - \frac{k}{M}\right)^2, \quad k = 0, \dots, M.

    Nodes are ordered in strictly decreasing calendar time, ready for backward
    marching from t_h to t_min:
        - k = 0: t_0 = t_h
        - k = M: t_M = t_{\min}
    The quadratic clustering clusters time levels near t_min where 1/t growth occurs.

    Args:
        t_h: Handover calendar time (t_h > t_min).
        t_min: Cutoff calendar time (0 < t_min < t_h).
        M: Number of front-fixing time intervals (positive integer).

    Returns:
        1D NumPy array of shape (M + 1,) with t_0 = t_h and t_M = t_min.
    """
    if isinstance(t_h, bool) or not isinstance(t_h, (int, float)) or not math.isfinite(t_h) or t_h <= 0.0:
        raise ValueError(f"Handover time t_h must be a finite positive number, got {t_h}")
    if isinstance(t_min, bool) or not isinstance(t_min, (int, float)) or not math.isfinite(t_min) or t_min <= 0.0:
        raise ValueError(f"Cutoff time t_min must be a finite positive number, got {t_min}")
    if t_min >= t_h:
        raise ValueError(f"Cutoff time t_min must be strictly less than t_h: got t_min={t_min}, t_h={t_h}")
    if isinstance(M, bool) or not isinstance(M, int) or M <= 0:
        raise ValueError(f"Interval count M must be a positive integer, got {M}")

    k = np.arange(M + 1, dtype=np.float64)
    fraction = 1.0 - k / float(M)
    grid = t_min + (t_h - t_min) * (fraction**2)
    grid[0] = float(t_h)
    grid[-1] = float(t_min)
    return grid
