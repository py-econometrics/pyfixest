import numpy as np
from numpy.testing import assert_array_equal

from pyfixest.core import find_collinear_variables


def test_find_collinear_variables(benchmark):
    """Test the find_collinear_variables function with various test cases."""
    # =========================================================================
    # Test Case 1: Simple collinearity
    # =========================================================================
    # Create a matrix with a simple collinearity: last column is sum of first two
    N = 100
    dim = 1000
    X1 = np.random.RandomState(495).randn(dim, N)
    X1 = np.concat([X1, X1[:, [1]] + X1[:, [2]]], axis=1)
    X1 = X1.T @ X1
    # Test with default tolerance
    collinear_flags, n_collinear, all_collinear = benchmark(
        find_collinear_variables, X1
    )

    # Third column should be flagged as collinear
    expected_flags = np.array(N * [False] + [True])
    assert_array_equal(collinear_flags, expected_flags)
    assert n_collinear == 1
    assert not all_collinear
