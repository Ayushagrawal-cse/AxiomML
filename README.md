# AxiomML

**Understand. Derive. Implement.**

AxiomML is an educational Python project for exploring the mathematical foundations of machine learning. It builds concepts from small, readable implementations so learners can connect the mathematics to the code.

The project is under active development. The implemented foundations currently include vector and matrix operations and numerical differentiation. The package also has directories for optimization, machine learning, deep learning, probability, and information theory that are intended to grow over time.

## Project goals

- Explain the mathematical ideas behind machine learning methods.
- Implement algorithms in clear, approachable Python.
- Validate behavior with focused tests and examples.
- Grow from mathematical foundations toward optimization, machine learning, and deep learning.

## Requirements

- Python 3.11 or newer
- NumPy, SciPy, and Matplotlib (installed as project dependencies)

## Install

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/PiyushKumar74110/AxiomML.git
cd AxiomML
python -m pip install -e ".[dev]"
```

The `dev` extra installs the development tools, including pytest and Ruff. To install only the package dependencies, use:

```bash
python -m pip install -e .
```

## Quick start

### Vector operations

```python
from axiomml.foundations.linear_algebra.vectors import (
    add_vectors,
    create_vector,
    scalar_multiply,
    subtract_vectors,
)

first = create_vector([2, 3])
second = create_vector([4, 5])

print(add_vectors(first, second))       # [6. 8.]
print(subtract_vectors(first, second))  # [-2. -2.]
print(scalar_multiply(first, 3))        # [6. 9.]
```

### Numerical differentiation

Finite differences approximate derivatives from nearby function values. A central difference often gives a more accurate first derivative than a forward or backward difference for a smooth function.

```python
import math

from axiomml.foundations.calculus.derivatives import (
    central_difference,
    gradient,
    second_derivative,
)

print(central_difference(math.sin, 0.5))  # approximately cos(0.5)
print(second_derivative(lambda x: x**2, 1.5))  # approximately 2.0
print(gradient(lambda x: x[0] ** 2 + 3 * x[1] ** 2, [2, -1]))
```

Available scalar finite-difference functions include `forward_difference`, `backward_difference`, `central_difference`, and `second_derivative`. The `gradient` function estimates the gradient of a scalar-valued function at a vector input. See [the numerical differentiation guide](docs/numerical_differentiation.md) for formulas and guidance on choosing a step size.

## Current contents

| Area | Current contents |
| --- | --- |
| Linear algebra | Vector construction, addition, subtraction, scalar multiplication; matrix addition, subtraction, and scalar multiplication |
| Calculus | Finite-difference first and second derivatives, and numerical gradients |
| Optimization | Package structure in place; implementations are forthcoming |
| Machine learning | Package structure in place; implementations are forthcoming |
| Deep learning | Package structure in place; implementations are forthcoming |
| Probability and information theory | Package structure in place; implementations are forthcoming |

The project structure is organized by topic:

```text
src/axiomml/
├── foundations/
│   ├── calculus/
│   └── linear_algebra/
├── optimization/
├── machine_learning/
├── deep_learning/
└── information_theory/

docs/       Learning and design notes
examples/   Example material
tests/      Automated tests
```

## Run the tests

From the repository root, run:

```bash
python -m pytest
```

To check code style with Ruff:

```bash
ruff check .
```

## Contributing

Contributions are welcome in mathematical foundations, machine learning, optimization, information theory, deep learning, documentation, and visualizations. For a new algorithm, include an explanation of the underlying mathematics, a readable implementation, tests, and an example where practical.

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and contribution standards. The project uses a `src/` package layout and organizes tests by topic under `tests/`.

## License

See [LICENSE](LICENSE) for license terms.
