import math

import numpy as np
import pytest

from axiomml.foundations.calculus.derivatives import (
    backward_difference,
    central_difference,
    forward_difference,
    second_derivative,
)

FIRST = [forward_difference, backward_difference, central_difference]
METHODS = [*FIRST, second_derivative]


@pytest.mark.parametrize("method", FIRST)
def test_linear_slope(method):
    assert method(lambda x: 3 * x - 1, np.float64(2)) == pytest.approx(3)


def test_central_is_more_accurate_on_sine():
    x, h = 0.4, 0.01
    assert abs(central_difference(math.sin, x, h) - math.cos(x)) < 2e-5
    assert abs(forward_difference(math.sin, x, h) - math.cos(x)) > 1e-3
    assert abs(backward_difference(math.sin, x, h) - math.cos(x)) > 1e-3


def test_second_derivative_of_quadratic():
    assert second_derivative(lambda x: 4 * x * x + 2 * x, 1.5) == pytest.approx(
        8, abs=1e-4
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("h", [0, -1, math.inf, math.nan, 1e-30])
def test_invalid_or_unrepresentable_step(method, h):
    with pytest.raises(ValueError, match="h"):
        method(math.sin, 1.0, h)


@pytest.mark.parametrize("method", METHODS)
def test_non_finite_inputs_or_outputs(method):
    with pytest.raises(ValueError, match="x"):
        method(math.sin, math.inf)
    with pytest.raises(ValueError, match="f"):
        method(lambda x: math.nan, 1)


def test_type_validation():
    with pytest.raises(TypeError, match="callable"):
        central_difference(3, 1)
    with pytest.raises(TypeError, match="real"):
        central_difference(math.sin, "1")
    with pytest.raises(TypeError, match="real"):
        central_difference(lambda x: 1j, 1)


def test_central_rejects_overflowing_sample_span():
    with pytest.raises(ValueError, match="h"):
        central_difference(lambda x: 0, 0, 1e308)
