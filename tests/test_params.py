"""
Unit tests for ModelParams, GridParams, and AsianParams validation (Milestone 7).
"""

import math
import pytest
from asian_ff.params import AsianParams, GridParams, ModelParams, validate_params


def test_default_model_params():
    m = ModelParams()
    assert m.r == 0.05
    assert m.sigma == 0.30
    assert m.T == 1.0


def test_default_grid_params():
    g = GridParams()
    assert g.t_h == 0.9
    assert g.t_min == 0.001
    assert g.N == 200
    assert g.M == 200
    assert g.dxi == 0.005
    assert g.xi_max == 6.0
    assert g.M_p == 400


def test_default_asian_params():
    p = AsianParams()
    assert p.model.r == 0.05
    assert p.grid.N == 200
    # Cross validation: 0 < t_min < t_h < T
    assert 0 < p.grid.t_min < p.grid.t_h < p.model.T


def test_model_params_zero_interest_rate():
    m = ModelParams(r=0.0)
    assert m.r == 0.0


def test_model_params_invalid_values():
    # Negative r
    with pytest.raises(ValueError, match="r.*non-negative"):
        ModelParams(r=-0.01)

    # Zero or negative sigma
    with pytest.raises(ValueError, match="sigma.*strictly positive"):
        ModelParams(sigma=0.0)
    with pytest.raises(ValueError, match="sigma.*strictly positive"):
        ModelParams(sigma=-0.2)

    # Zero or negative T
    with pytest.raises(ValueError, match="T.*strictly positive"):
        ModelParams(T=0.0)
    with pytest.raises(ValueError, match="T.*strictly positive"):
        ModelParams(T=-1.0)

    # Non-finite inputs
    with pytest.raises(ValueError, match="finite"):
        ModelParams(r=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ModelParams(sigma=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        ModelParams(T=float("-inf"))

    # Type errors (including bool)
    with pytest.raises(TypeError):
        ModelParams(r=True)
    with pytest.raises(TypeError):
        ModelParams(sigma="0.3")


def test_grid_params_time_ordering():
    # t_h <= t_min
    with pytest.raises(ValueError, match="t_h.*strictly greater than.*t_min"):
        GridParams(t_h=0.001, t_min=0.001)
    with pytest.raises(ValueError, match="t_h.*strictly greater than.*t_min"):
        GridParams(t_h=0.0005, t_min=0.001)

    # t_min <= 0
    with pytest.raises(ValueError, match="t_min.*strictly positive"):
        GridParams(t_min=0.0, t_h=0.5)
    with pytest.raises(ValueError, match="t_min.*strictly positive"):
        GridParams(t_min=-0.01, t_h=0.5)


def test_grid_params_integer_interval_counts():
    # Non-integers or <= 0
    with pytest.raises(TypeError):
        GridParams(N=200.5)
    with pytest.raises(TypeError):
        GridParams(N=True)
    with pytest.raises(ValueError, match="strictly positive"):
        GridParams(N=0)
    with pytest.raises(ValueError, match="strictly positive"):
        GridParams(M=-10)
    with pytest.raises(ValueError, match="strictly positive"):
        GridParams(M_p=0)


def test_grid_params_incompatible_dxi_xi_max():
    # xi_max not a multiple of dxi
    with pytest.raises(ValueError, match="Incompatible grid parameters"):
        GridParams(dxi=0.007, xi_max=6.0)

    # dxi does not divide 1.0 (xi = 1 not on grid)
    with pytest.raises(ValueError, match="does not divide 1.0"):
        GridParams(dxi=0.3, xi_max=6.0)

    # xi_max < 1.0
    with pytest.raises(ValueError, match="xi_max.*must be >= 1.0"):
        GridParams(dxi=0.1, xi_max=0.8)


def test_validate_params_cross_condition():
    m = ModelParams(T=1.0)
    # Valid
    g_valid = GridParams(t_h=0.9, t_min=0.001)
    validate_params(m, g_valid)

    # t_h >= T
    g_invalid = GridParams(t_h=1.0, t_min=0.001)
    with pytest.raises(ValueError, match="t_h.*strictly less than.*T"):
        validate_params(m, g_invalid)

    g_invalid2 = GridParams(t_h=1.2, t_min=0.001)
    with pytest.raises(ValueError, match="t_h.*strictly less than.*T"):
        validate_params(m, g_invalid2)


def test_scaled_default_for_T():
    g = GridParams.default_for_T(T=2.0)
    assert math.isclose(g.t_h, 1.8)
    assert math.isclose(g.t_min, 0.002)

    asian = AsianParams.create_default(T=2.0)
    assert asian.model.T == 2.0
    assert math.isclose(asian.grid.t_h, 1.8)
    assert math.isclose(asian.grid.t_min, 0.002)
    assert 0 < asian.grid.t_min < asian.grid.t_h < asian.model.T
