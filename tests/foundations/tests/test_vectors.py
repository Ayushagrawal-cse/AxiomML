import numpy as np
import pytest

from axiomml.foundations.linear_algebra.vectors import (
    add_vectors,
    create_vector,
    scalar_multiply,
    subtract_vectors,
)


def test_create_vector():
    result = create_vector([2, 3])
    np.testing.assert_array_equal(result, np.array([2.0, 3.0]))


def test_add_vectors():
    result = add_vectors([2, 3], [4, 5])
    np.testing.assert_array_equal(result, np.array([6.0, 8.0]))


def test_subtract_vectors():
    result = subtract_vectors([2, 3], [4, 5])
    np.testing.assert_array_equal(result, np.array([-2.0, -2.0]))


def test_scalar_multiply():
    result = scalar_multiply([2, 3], 3)
    np.testing.assert_array_equal(result, np.array([6.0, 9.0]))


def test_scalar_multiply_handles_negative_and_zero_values():
    result = scalar_multiply([1, 0, -1], -2)
    np.testing.assert_array_equal(result, np.array([-2.0, 0.0, 2.0]))


def test_create_vector_rejects_empty_vector():
    with pytest.raises(ValueError):
        create_vector([])


def test_create_vector_rejects_non_1d_input():
    with pytest.raises(ValueError):
        create_vector([[1, 2], [3, 4]])


def test_add_vectors_rejects_different_dimensions():
    with pytest.raises(ValueError):
        add_vectors([1, 2], [3, 4, 5])
