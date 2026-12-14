# Numerical differentiation

A finite difference estimates a derivative from nearby function values.
For positive step `h` and a smooth scalar function `f`, expanding
`f(x ± h)` around `x` gives:

| Method | Sample formula | Truncation error |
| --- | --- | --- |
| Forward | `(f(x + h) - f(x)) / h` | O(h) |
| Backward | `(f(x) - f(x - h)) / h` | O(h) |
| Central | `(f(x + h) - f(x - h)) / (2h)` | O(h²) |
| Second derivative | `(f(x + h) - 2f(x) + f(x - h)) / h²` | O(h²) |

Subtracting the two expansions cancels their even terms for the central first
derivative; adding them and subtracting twice the center cancels their odd terms
for the second derivative. The implementation uses the actual floating-point
sample spacings, which may differ slightly from the requested step.

```python
import math

from axiomml.foundations.calculus.derivatives import (
    central_difference,
    second_derivative,
)

print(central_difference(math.sin, 0.5))  # approximately math.cos(0.5)
print(second_derivative(lambda x: x**2, 1.5))  # approximately 2.0
```

Forward and backward differences are useful when a function's domain only
permits samples to one side. The step must be positive and move the sample point
in floating-point arithmetic. A smaller step initially reduces truncation
error, but a very small step can amplify rounding error, especially in the
second derivative. Change `h` and compare results when accuracy matters.
