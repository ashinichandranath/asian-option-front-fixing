"""
Unit tests for spatial and calendar-time grid generation (Milestone 7).
"""

import math
import numpy as np
import pytest
from asian_ff.grids import (
    build_front_fixing_time_grid,
    build_penalty_time_grid,
    build_x_grid,
    build_xi_grid,
)
from asian_ff.params import GridParams, ModelParams


def test_spatial_x_grid():
    N = 200
    x = build_x_grid(N)
    assert len(x) == N + 1
    assert x[0] == 0.0
    assert x[-1] == 1.0
    assert np.all(np.diff(x) > 0)
    assert np.allclose(np.diff(x), 1.0 / N)


def test_penalty_xi_grid():
    dxi = 0.005
    xi_max = 6.0
    xi = build_xi_grid(dxi=dxi, xi_max=xi_max)
    expected_len = round(xi_max / dxi) + 1  # 1201 nodes
    assert len(xi) == expected_len
    assert xi[0] == 0.0
    assert xi[-1] == xi_max
    assert np.all(np.diff(xi) > 0)
    assert np.allclose(np.diff(xi), dxi)

    # Verify xi = 1.0 node exists exactly
    idx_1 = round(1.0 / dxi)  # 200
    assert xi[idx_1] == 1.0


def test_penalty_xi_grid_incompatible():
    with pytest.raises(ValueError, match="Incompatible grid parameters"):
        build_xi_grid(dxi=0.007, xi_max=6.0)

    with pytest.raises(ValueError, match="does not divide 1.0"):
        build_xi_grid(dxi=0.3, xi_max=6.0)

    with pytest.raises(ValueError, match="must be >= 1.0"):
        build_xi_grid(dxi=0.1, xi_max=0.5)


def test_penalty_time_grid():
    T = 1.0
    t_h = 0.9
    M_p = 400
    t_p = build_penalty_time_grid(T=T, t_h=t_h, M_p=M_p)

    assert len(t_p) == M_p + 1
    assert t_p[0] == T
    assert t_p[-1] == t_h

    # Must be strictly decreasing
    diffs = np.diff(t_p)
    assert np.all(diffs < 0), "Penalty time grid must be strictly decreasing."
    # Uniform spacing
    assert np.allclose(diffs, -(T - t_h) / M_p)


def test_front_fixing_time_grid():
    t_h = 0.9
    t_min = 0.001
    M = 200
    t_ff = build_front_fixing_time_grid(t_h=t_h, t_min=t_min, M=M)

    assert len(t_ff) == M + 1
    assert t_ff[0] == t_h
    assert t_ff[-1] == t_min

    # Must be strictly decreasing
    diffs = np.diff(t_ff)
    assert np.all(diffs < 0), "Front-fixing time grid must be strictly decreasing."

    # Formula check at specific k
    # k = 0 -> t_h
    # k = M -> t_min
    # k = M/2 -> t_min + (t_h - t_min) * (0.5)^2
    mid_k = M // 2
    expected_mid = t_min + (t_h - t_min) * 0.25
    assert math.isclose(t_ff[mid_k], expected_mid)


def test_grid_nesting_on_doubling():
    """Verify that doubling interval counts and halving dxi produces nested grids."""
    # 1. Spatial x-grid nesting
    N_coarse = 200
    N_fine = 400
    x_coarse = build_x_grid(N_coarse)
    x_fine = build_x_grid(N_fine)
    assert np.allclose(x_fine[::2], x_coarse), "Refined x-grid every 2nd node must equal coarse x-grid."

    # 2. Penalty spatial xi-grid nesting
    dxi_coarse = 0.01
    dxi_fine = 0.005
    xi_max = 6.0
    xi_coarse = build_xi_grid(dxi=dxi_coarse, xi_max=xi_max)
    xi_fine = build_xi_grid(dxi=dxi_fine, xi_max=xi_max)
    assert np.allclose(xi_fine[::2], xi_coarse), "Refined xi-grid every 2nd node must equal coarse xi-grid."

    # 3. Penalty time grid nesting
    T = 1.0
    t_h = 0.9
    M_p_coarse = 200
    M_p_fine = 400
    t_p_coarse = build_penalty_time_grid(T=T, t_h=t_h, M_p=M_p_coarse)
    t_p_fine = build_penalty_time_grid(T=T, t_h=t_h, M_p=M_p_fine)
    assert np.allclose(t_p_fine[::2], t_p_coarse), "Refined penalty time grid must nest coarse grid."

    # 4. Front-fixing time grid nesting (quadratic clustering)
    t_min = 0.001
    M_coarse = 100
    M_fine = 200
    t_ff_coarse = build_front_fixing_time_grid(t_h=t_h, t_min=t_min, M=M_coarse)
    t_ff_fine = build_front_fixing_time_grid(t_h=t_h, t_min=t_min, M=M_fine)
    # Notice: (1 - 2k/(2M))^2 = (1 - k/M)^2, so every 2nd node of fine equals coarse exactly!
    assert np.allclose(t_ff_fine[::2], t_ff_coarse), "Refined front-fixing time grid must nest coarse grid."


def test_handover_endpoint_consistency():
    """Verify that penalty grid ends at t_h and front-fixing grid starts at t_h."""
    params = GridParams()
    model = ModelParams()
    t_p = build_penalty_time_grid(T=model.T, t_h=params.t_h, M_p=params.M_p)
    t_ff = build_front_fixing_time_grid(t_h=params.t_h, t_min=params.t_min, M=params.M)

    assert t_p[-1] == params.t_h
    assert t_ff[0] == params.t_h
    assert t_p[-1] == t_ff[0]
