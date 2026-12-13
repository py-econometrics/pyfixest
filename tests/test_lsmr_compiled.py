"""Tests for compiled-vs-eager LSMR behavior."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from pyfixest.estimation.torch.lsmr_torch import (
    _lsmr_batched,
    _lsmr_compiled,
    _lsmr_compiled_batched,
    _lsmr_eager,
)
from tests._lsmr_test_utils import make_rhs, make_sparse_problem, torch


@pytest.mark.parametrize("m,n", [(200, 100), (500, 300), (1000, 500)])
def test_single_rhs_compiled_matches_eager_on_cpu(m, n):
    """The compiled single-RHS core should match the eager core on CPU."""
    A = make_sparse_problem(m, n, density=0.01)
    b = make_rhs(m, 1).squeeze(1)

    x_eager, istop_eager, itn_eager, *_ = _lsmr_eager(A, b)
    x_comp, istop_comp, itn_comp, *_ = _lsmr_compiled(A, b, use_compile=False)

    assert torch.allclose(x_eager, x_comp, atol=1e-6, rtol=1e-6)
    assert istop_eager == istop_comp
    assert itn_eager == itn_comp


@pytest.mark.parametrize("k", [1, 5, 20])
def test_batched_compiled_matches_eager_on_cpu(k):
    """The compiled batched core should match the eager batched core on CPU."""
    m, n = 300, 150
    A = make_sparse_problem(m, n, seed=77)
    B = make_rhs(m, k, seed=88)

    X_eager, istop_eager, itn_eager, *_ = _lsmr_batched(A, B)
    X_comp, istop_comp, itn_comp, *_ = _lsmr_compiled_batched(A, B, use_compile=False)

    assert torch.allclose(X_eager, X_comp, atol=1e-6, rtol=1e-6)
    assert torch.equal(istop_eager, istop_comp)
    assert itn_eager == itn_comp


@pytest.mark.parametrize(
    ("solver", "rhs_factory", "kwargs"),
    [
        (_lsmr_eager, lambda m: make_rhs(m, 1, seed=321).squeeze(1), {}),
        (
            _lsmr_compiled,
            lambda m: make_rhs(m, 1, seed=321).squeeze(1),
            {"use_compile": False},
        ),
        (_lsmr_batched, lambda m: make_rhs(m, 3, seed=321), {}),
        (
            _lsmr_compiled_batched,
            lambda m: make_rhs(m, 3, seed=321),
            {"use_compile": False},
        ),
    ],
)
def test_compiled_and_eager_paths_reject_invalid_maxiter(solver, rhs_factory, kwargs):
    """All eager/compiled internal solvers should reject non-positive maxiter."""
    A = make_sparse_problem(50, 20)
    rhs = rhs_factory(50)

    with pytest.raises(ValueError, match="maxiter must be a positive integer"):
        solver(A, rhs, maxiter=0, **kwargs)
