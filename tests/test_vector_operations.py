import pytest

from axiomml.foundations.linear_algebra.vectors import subtract_vectors


def test_subtract_vectors_rejects_different_dimensions():
    with pytest.raises(ValueError):
        subtract_vectors([1, 2], [3, 4, 5])
