import numpy as np

from axiomml.foundations.linear_algebra.matrix import (
    add_matrix,
    scalar_multiply,
    sub_matrix,
)


def test_add_matrix():
    """Test element-wise addition of two matrices."""

    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])

    result = add_matrix(A, B)

    np.testing.assert_array_equal(
        result, np.array([[10, 10, 10], [10, 10, 10], [10, 10, 10]])
    )


def test_sub_matrix():
    """Test element-wise subtraction of two matrices."""

    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])

    result = sub_matrix(A, B)

    np.testing.assert_array_equal(
        result, np.array([[-8, -6, -4], [-2, 0, 2], [4, 6, 8]])
    )


def test_scalar_multiply():
    """Test scalar multiplication of a matrix."""
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    result = scalar_multiply(scalar=2, A=A)

    np.testing.assert_array_equal(result, [[2, 4, 6], [8, 10, 12], [14, 16, 18]])
