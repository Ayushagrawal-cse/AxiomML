"""Finite differences for real-valued functions of one real variable."""

import math
from collections.abc import Callable
from numbers import Real


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _inputs(f: Callable[[float], float], x: float, h: float) -> tuple[float, float]:
    if not callable(f):
        raise TypeError("f must be callable")
    point = _finite_real(x, "x")
    step = _finite_real(h, "h")
    if step <= 0:
        raise ValueError("h must be positive")
    return point, step


def _span(left: float, right: float) -> float:
    span = right - left
    if not math.isfinite(span) or span <= 0:
        raise ValueError("h must produce distinct finite sample points and span")
    return span


def _sample(f: Callable[[float], float], x: float) -> float:
    return _finite_real(f(x), "f(x)")


def forward_difference(
    f: Callable[[float], float], x: float, h: float = 1e-5
) -> float:
    """Approximate f'(x) by (f(x + h) - f(x)) / h (first-order accuracy).

    f returns a finite real scalar; x is finite and h is a positive finite step.
    The actual floating-point sample spacing is used as the denominator.
    """
    x, h = _inputs(f, x, h)
    right = x + h
    span = _span(x, right)
    return _finite_real((_sample(f, right) - _sample(f, x)) / span, "derivative")


def backward_difference(
    f: Callable[[float], float], x: float, h: float = 1e-5
) -> float:
    """Approximate f'(x) by (f(x) - f(x - h)) / h (first-order accuracy).

    f returns a finite real scalar; x is finite and h is a positive finite step.
    The actual floating-point sample spacing is used as the denominator.
    """
    x, h = _inputs(f, x, h)
    left = x - h
    span = _span(left, x)
    return _finite_real((_sample(f, x) - _sample(f, left)) / span, "derivative")


def central_difference(
    f: Callable[[float], float], x: float, h: float = 1e-5
) -> float:
    """Approximate f'(x) by (f(x + h) - f(x - h)) / (2h).

    This is second-order for a smooth function and symmetric sample points.
    f returns a finite real scalar; x is finite and h is a positive finite step.
    """
    x, h = _inputs(f, x, h)
    left, right = x - h, x + h
    _span(left, x)
    _span(x, right)
    span = _span(left, right)
    return _finite_real((_sample(f, right) - _sample(f, left)) / span, "derivative")


def second_derivative(
    f: Callable[[float], float], x: float, h: float = 1e-5
) -> float:
    """Approximate f''(x) by (f(x + h) - 2f(x) + f(x - h)) / h².

    Compute the difference of the two one-sided slopes using actual spacing,
    then divide by half the full span. This is second-order for a smooth
    function and symmetric sample points. f must return a finite real scalar;
    x is finite and h is a positive finite step.
    """
    x, h = _inputs(f, x, h)
    left, right = x - h, x + h
    left_span, right_span = _span(left, x), _span(x, right)
    half_span = _span(left, right) / 2
    center = _sample(f, x)
    slope_left = (center - _sample(f, left)) / left_span
    slope_right = (_sample(f, right) - center) / right_span
    return _finite_real((slope_right - slope_left) / half_span, "second derivative")
