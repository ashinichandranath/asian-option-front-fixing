"""
Banded linear solver utilities for tridiagonal systems (Milestone 8).

Wraps scipy.linalg.solve_banded for O(N) operations without forming dense
matrices or explicit matrix inverses.
"""

from typing import Union
import numpy as np
from scipy.linalg import solve_banded


def diagonals_to_banded(
    lower: np.ndarray,
    main: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Pack tridiagonal components into scipy banded matrix format.

    Args:
        lower: Lower subdiagonal entries of shape (N - 1,), A_{i, i-1} for i = 1..N-1.
        main:  Main diagonal entries of shape (N,), A_{i, i} for i = 0..N-1.
        upper: Upper superdiagonal entries of shape (N - 1,), A_{i, i+1} for i = 0..N-2.

    Returns:
        ab: NumPy array of shape (3, N) ready for solve_banded((1, 1), ab, rhs):
            ab[0, 1:] = upper
            ab[1, :]  = main
            ab[2, :-1]= lower
    """
    n = len(main)
    if len(lower) != n - 1 or len(upper) != n - 1:
        raise ValueError(
            f"Dimension mismatch: main has length {n}, but lower has length {len(lower)} "
            f"and upper has length {len(upper)} (expected {n - 1})."
        )

    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 1:] = upper
    ab[1, :] = main
    ab[2, :-1] = lower
    return ab


def solve_tridiagonal_banded(
    ab: np.ndarray,
    rhs: np.ndarray,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
) -> np.ndarray:
    """Solve A * x = rhs for tridiagonal A using scipy.linalg.solve_banded.

    Args:
        ab: Banded matrix of shape (3, N) with 1 subdiagonal and 1 superdiagonal.
        rhs: Right-hand side vector of shape (N,).
        overwrite_ab: Whether to overwrite ab in-place.
        overwrite_b: Whether to overwrite rhs in-place.

    Returns:
        Solution vector x of shape (N,).
    """
    if ab.ndim != 2 or ab.shape[0] != 3:
        raise ValueError(f"Expected ab of shape (3, N), got {ab.shape}")
    if rhs.ndim != 1 or len(rhs) != ab.shape[1]:
        raise ValueError(f"Dimension mismatch between ab (3, {ab.shape[1]}) and rhs ({len(rhs)})")
    if not np.all(np.isfinite(ab)):
        raise ValueError("Banded matrix ab contains non-finite entries (NaN or Inf).")
    if not np.all(np.isfinite(rhs)):
        raise ValueError("Right-hand side rhs contains non-finite entries (NaN or Inf).")

    # (1, 1) indicates 1 lower and 1 upper diagonal (tridiagonal)
    return solve_banded(
        (1, 1),
        ab,
        rhs,
        overwrite_ab=overwrite_ab,
        overwrite_b=overwrite_b,
        check_finite=False,
    )


def solve_tridiagonal(
    lower: np.ndarray,
    main: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve tridiagonal linear system directly from diagonal vectors.

    Args:
        lower: Lower subdiagonal of shape (N - 1,).
        main: Main diagonal of shape (N,).
        upper: Upper superdiagonal of shape (N - 1,).
        rhs: Right-hand side of shape (N,).

    Returns:
        Solution vector x of shape (N,).
    """
    ab = diagonals_to_banded(lower, main, upper)
    return solve_tridiagonal_banded(ab, rhs)
