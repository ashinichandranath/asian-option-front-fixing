"""
Unit tests for PutSpec and CallSpec option specifications (Milestone 7).
"""

import math
import warnings
import numpy as np
import pytest
from asian_ff.options import CallSpec, PutSpec


def test_put_payoffs():
    put = PutSpec()
    # Scalar tests
    assert put.payoff(0.0) == 0.0
    assert put.payoff(0.5) == 0.0
    assert put.payoff(1.0) == 0.0
    assert put.payoff(1.5) == 0.5
    assert put.payoff(2.0) == 1.0

    # Array tests
    xi = np.array([0.0, 0.5, 1.0, 1.5, 2.5])
    expected = np.array([0.0, 0.0, 0.0, 0.5, 1.5])
    res = put.payoff(xi)
    assert isinstance(res, np.ndarray)
    assert np.allclose(res, expected)

    # Invalid input
    with pytest.raises(ValueError, match="non-negative"):
        put.payoff(-0.1)
    with pytest.raises(ValueError, match="non-negative"):
        put.payoff(np.array([-0.5, 1.0]))


def test_call_payoffs():
    call = CallSpec()
    # Scalar tests
    assert call.payoff(0.0) == 1.0
    assert call.payoff(0.4) == 0.6
    assert call.payoff(1.0) == 0.0
    assert call.payoff(1.5) == 0.0
    assert call.payoff(2.0) == 0.0

    # Array tests
    xi = np.array([0.0, 0.25, 1.0, 1.5, 2.0])
    expected = np.array([1.0, 0.75, 0.0, 0.0, 0.0])
    res = call.payoff(xi)
    assert isinstance(res, np.ndarray)
    assert np.allclose(res, expected)

    # Invalid input
    with pytest.raises(ValueError, match="non-negative"):
        call.payoff(-0.1)


def test_put_coordinate_mappings_round_trip():
    put = PutSpec()
    B_p = 1.4

    # Finite scalar round trip
    xi_val = 0.7
    x_val = put.xi_to_x(xi_val, B_p)
    assert math.isclose(x_val, 0.7 / 1.4)
    xi_back = put.x_to_xi(x_val, B_p)
    assert math.isclose(xi_back, xi_val)

    # Array round trip
    xi_arr = np.linspace(0.0, 1.4, 50)
    x_arr = put.xi_to_x(xi_arr, B_p)
    assert x_arr[0] == 0.0
    assert math.isclose(x_arr[-1], 1.0)
    xi_arr_back = put.x_to_xi(x_arr, B_p)
    assert np.allclose(xi_arr_back, xi_arr)


def test_call_coordinate_mappings_round_trip():
    call = CallSpec()
    B_c = 0.8

    # Finite scalar round trip on continuation region xi > B_c (x in (0, 1])
    xi_val = 1.6
    x_val = call.xi_to_x(xi_val, B_c)
    assert math.isclose(x_val, 0.8 / 1.6)  # 0.5
    xi_back = call.x_to_xi(x_val, B_c)
    assert math.isclose(xi_back, xi_val)

    # Array round trip on finite nodes x in (0, 1]
    x_arr = np.linspace(0.05, 1.0, 50)
    xi_arr = call.x_to_xi(x_arr, B_c)
    assert np.all(xi_arr >= B_c)
    x_arr_back = call.xi_to_x(xi_arr, B_c)
    assert np.allclose(x_arr_back, x_arr)


def test_call_explicit_endpoint_handling():
    """Verify that x = 0 <-> xi = infinity is handled explicitly without warnings."""
    call = CallSpec()
    B_c = 0.8

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Any RuntimeWarning will fail test

        # Scalar x = 0 -> xi = inf
        xi_inf = call.x_to_xi(0.0, B_c)
        assert math.isinf(xi_inf) and xi_inf > 0

        # Scalar xi = inf -> x = 0
        x_zero = call.xi_to_x(float("inf"), B_c)
        assert x_zero == 0.0

        # Array containing x = 0.0
        x_grid = np.array([0.0, 0.2, 0.5, 1.0])
        xi_mapped = call.x_to_xi(x_grid, B_c)
        assert np.isposinf(xi_mapped[0])
        assert math.isclose(xi_mapped[1], 0.8 / 0.2)
        assert math.isclose(xi_mapped[2], 0.8 / 0.5)
        assert math.isclose(xi_mapped[3], 0.8)

        # Array containing xi = infinity
        xi_grid = np.array([np.inf, 4.0, 1.6, 0.8])
        x_mapped = call.xi_to_x(xi_grid, B_c)
        assert x_mapped[0] == 0.0
        assert math.isclose(x_mapped[1], 0.8 / 4.0)
        assert math.isclose(x_mapped[2], 0.8 / 1.6)
        assert math.isclose(x_mapped[3], 1.0)


def test_call_finite_nodes_filter():
    call = CallSpec()
    x_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    finite_x = call.finite_nodes(x_grid)
    assert len(finite_x) == 4
    assert 0.0 not in finite_x
    assert np.all(finite_x > 0.0)

    # Robustness checks: NaN, inf, negative values
    with pytest.raises(ValueError, match="NaN"):
        call.finite_nodes(np.array([0.0, np.nan, 0.5]))

    with pytest.raises(ValueError, match="positive infinity"):
        call.finite_nodes(np.array([0.0, 0.5, np.inf]))

    with pytest.raises(ValueError, match="negative"):
        call.finite_nodes(np.array([-0.1, 0.0, 0.5]))


def test_scalar_parameter_robustness_validation():
    put = PutSpec()
    call = CallSpec()

    # Reject booleans
    with pytest.raises(TypeError):
        put.value_matching(True)
    with pytest.raises(TypeError):
        call.value_matching(False)
    with pytest.raises(TypeError):
        put.necessary_bound(t=1.0, r=True)
    with pytest.raises(TypeError):
        call.expiry_limit(T=True, r=0.05)

    # Reject NaN and Inappropriate Infinities
    with pytest.raises(ValueError, match="finite"):
        put.value_matching(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        call.value_matching(float("inf"))
    with pytest.raises(ValueError, match="finite"):
        put.necessary_bound(t=float("nan"), r=0.05)
    with pytest.raises(ValueError, match="finite"):
        call.necessary_bound(t=0.5, r=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        put.expiry_limit(T=float("inf"), r=0.05)
    with pytest.raises(ValueError, match="finite"):
        call.expiry_limit(T=1.0, r=float("nan"))

    # Boundary domain bounds
    with pytest.raises(ValueError, match="less than or equal to 1.0"):
        call.value_matching(1.1)
    with pytest.raises(ValueError, match="strictly greater than 0.0"):
        call.value_matching(0.0)
    with pytest.raises(ValueError, match="greater than or equal to 1.0"):
        put.value_matching(0.9)


def test_put_boundary_conditions_and_bounds():
    put = PutSpec()
    B_p = 1.25

    # Value matching: w(1, t) = B_p - 1
    assert math.isclose(put.value_matching(B_p), 0.25)

    # Smooth pasting target: w_x(1, t) = B_p
    assert math.isclose(put.smooth_pasting_target(B_p), 1.25)

    # Necessary lower bound: B_p >= 1.0
    t, r = 0.5, 0.05
    assert put.necessary_bound(t=t, r=r) == 1.0

    # Expiry limit: xi_p*(T-) = 1.0
    assert put.expiry_limit(T=1.0, r=0.05) == 1.0


def test_call_boundary_conditions_and_bounds():
    call = CallSpec()
    B_c = 0.75

    # Value matching: v(1, t) = 1 - B_c
    assert math.isclose(call.value_matching(B_c), 0.25)

    # Smooth pasting target: v_x(1, t) = B_c
    assert math.isclose(call.smooth_pasting_target(B_c), 0.75)

    # Necessary upper bound: B_c <= 1 / (1 + r*t)
    t, r = 0.5, 0.05
    expected_bound = 1.0 / (1.0 + 0.05 * 0.5)  # 1 / 1.025
    assert math.isclose(call.necessary_bound(t=t, r=r), expected_bound)

    # Expiry limit: xi_c*(T-) = 1 / (1 + r*T)
    T, r = 1.0, 0.05
    expected_expiry = 1.0 / (1.0 + 0.05 * 1.0)  # 1 / 1.05
    assert math.isclose(call.expiry_limit(T=T, r=r), expected_expiry)


def test_invalid_boundary_values():
    put = PutSpec()
    call = CallSpec()

    # Put value matching requires B >= 1
    with pytest.raises(ValueError, match="greater than or equal to 1.0"):
        put.value_matching(0.8)

    # Call value matching requires 0 < B <= 1
    with pytest.raises(ValueError, match="less than or equal to 1.0"):
        call.value_matching(1.2)
    with pytest.raises(ValueError, match="strictly greater than 0.0"):
        call.value_matching(0.0)

    # Negative B for coordinate mappings
    with pytest.raises(ValueError, match="strictly greater than 0.0"):
        put.xi_to_x(0.5, B=-1.0)
    with pytest.raises(ValueError, match="strictly greater than 0.0"):
        call.xi_to_x(0.5, B=0.0)
