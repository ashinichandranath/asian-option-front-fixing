"""
Unit tests for banded linear algebra solvers (Milestone 8).
"""

import numpy as np
import pytest
from asian_ff.linalg import (
    diagonals_to_banded,
    solve_tridiagonal,
    solve_tridiagonal_banded,
)


def test_independent_known_system():
    """Verify solve_tridiagonal on a small independently constructed system with known solution.

    System:
        [  2  -1   0   0 ] [ x0 ]   [ 1 ]
        [ -1   2  -1   0 ] [ x1 ] = [ 0 ]
        [  0  -1   2  -1 ] [ x2 ]   [ 0 ]
        [  0   0  -1   2 ] [ x3 ]   [ 1 ]

    Known exact solution: x = [ 1, 1, 1, 1 ]^T.
    """
    main = np.array([2.0, 2.0, 2.0, 2.0])
    lower = np.array([-1.0, -1.0, -1.0])
    upper = np.array([-1.0, -1.0, -1.0])
    rhs = np.array([1.0, 0.0, 0.0, 1.0])

    x = solve_tridiagonal(lower, main, upper, rhs)
    expected = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.allclose(x, expected, atol=1e-14)


def test_asymmetric_tridiagonal_system():
    """Verify solve_tridiagonal on an asymmetric tridiagonal system.

    System:
        [  4   1   0 ] [ x0 ]   [ 6 ]
        [  2   5   3 ] [ x1 ] = [ 15 ]
        [  0   1   3 ] [ x2 ]   [ 7 ]

    Known solution:
        x0 = 1, x1 = 2, x2 = (7 - 2)/3 = 1.6666666666666667
        Row 0: 4*1 + 1*2 = 6
        Row 1: 2*1 + 5*2 + 3*(5/3) = 2 + 10 + 5 = 17 != 15
        Let's construct exact x = [1, 2, 3]:
        Row 0: 4*1 + 1*2 = 6
        Row 1: 2*1 + 5*2 + 3*3 = 2 + 10 + 9 = 21
        Row 2: 1*2 + 3*3 = 11
    """
    main = np.array([4.0, 5.0, 3.0])
    lower = np.array([2.0, 1.0])
    upper = np.array([1.0, 3.0])
    rhs = np.array([6.0, 21.0, 11.0])

    x = solve_tridiagonal(lower, main, upper, rhs)
    expected = np.array([1.0, 2.0, 3.0])
    assert np.allclose(x, expected, atol=1e-14)


def test_banded_packing_format():
    main = np.array([10.0, 20.0, 30.0])
    lower = np.array([1.0, 2.0])
    upper = np.array([4.0, 5.0])

    ab = diagonals_to_banded(lower, main, upper)
    assert ab.shape == (3, 3)
    # scipy solve_banded format:
    # ab[0, 1:] = upper
    assert np.allclose(ab[0, 1:], upper)
    # ab[1, :] = main
    assert np.allclose(ab[1, :], main)
    # ab[2, :-1] = lower
    assert np.allclose(ab[2, :-1], lower)


def test_dimension_validation():
    main = np.array([1.0, 2.0, 3.0])
    lower = np.array([1.0])  # too short
    upper = np.array([1.0, 1.0])
    rhs = np.array([1.0, 1.0, 1.0])

    with pytest.raises(ValueError, match="Dimension mismatch"):
        solve_tridiagonal(lower, main, upper, rhs)

    ab = np.zeros((2, 3))  # wrong shape
    with pytest.raises(ValueError, match="Expected ab of shape"):
        solve_tridiagonal_banded(ab, rhs)

    # Nonfinite values rejected
    ab_nan = np.zeros((3, 3))
    ab_nan[1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        solve_tridiagonal_banded(ab_nan, rhs)

    rhs_inf = np.array([1.0, np.inf, 1.0])
    ab_valid = np.zeros((3, 3))
    ab_valid[1, :] = 2.0
    with pytest.raises(ValueError, match="non-finite"):
        solve_tridiagonal_banded(ab_valid, rhs_inf)
