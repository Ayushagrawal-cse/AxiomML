import math

import numpy as np
import pytest

from axiomml.foundations.calculus.derivatives import (
    backward_difference,
    central_difference,
    forward_difference,
    gradient,
    second_derivative,
)

FIRST = [forward_difference, backward_difference, central_difference]
METHODS = [*FIRST, second_derivative]


def test_gradient_of_linear_function():
    result = gradient(lambda x: 3 * x[0] - 2 * x[1] + 4, [2, -1])

    assert result == pytest.approx([3, -2])


def test_gradient_of_quadratic_function():
    result = gradient(lambda x: x[0] ** 2 + 3 * x[1] ** 2, [2, -1])

    assert result == pytest.approx([4, -6], abs=1e-6)


@pytest.mark.parametrize("point", [1.0, [[1.0, 2.0]], []])
def test_gradient_rejects_invalid_dimensions(point):
    with pytest.raises(ValueError):
        gradient(lambda x: float(np.sum(x)), point)


@pytest.mark.parametrize("h", [0, -1, math.inf, math.nan, 1e-30])
def test_gradient_rejects_invalid_or_unrepresentable_step(h):
    with pytest.raises(ValueError, match="h"):
        gradient(lambda x: float(np.sum(x)), [1.0, 2.0], h)


def test_gradient_rejects_non_finite_inputs_or_outputs():
    with pytest.raises(ValueError, match="x"):
        gradient(lambda x: float(np.sum(x)), [math.nan, 1.0])
    with pytest.raises(ValueError, match="f"):
        gradient(lambda x: math.nan, [1.0, 2.0])


def test_gradient_requires_callable_function():
    with pytest.raises(TypeError, match="callable"):
        gradient(3, [1.0, 2.0])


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
