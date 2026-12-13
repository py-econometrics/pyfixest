from __future__ import annotations

import math

import torch


def _matvec(A, v: torch.Tensor) -> torch.Tensor:
    """Compute A @ v for both torch.Tensor (dense/sparse) and duck-typed wrappers."""
    if isinstance(A, torch.Tensor):
        return A @ v
    return A.mv(v)


def _rmatvec(At, u: torch.Tensor) -> torch.Tensor:
    """Multiply A^T @ u using a pre-computed transpose."""
    if isinstance(At, torch.Tensor):
        return At @ u
    return At.mv(u)


def _precompute_transpose(A):
    """Pre-compute A^T once to avoid per-iteration reconversion."""
    if not isinstance(A, torch.Tensor):
        return A.t()
    if A.is_sparse_csr:
        return A.t().to_sparse_csr()
    return A.t().contiguous()


def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """
    Stable Givens rotation (SymOrtho).

    Given scalars a and b, compute c, s, r such that:
        [ c  s ] [ a ] = [ r ]
        [-s  c ] [ b ]   [ 0 ]
    """
    if b == 0.0:
        c = 0.0 if a == 0.0 else math.copysign(1.0, a)
        return c, 0.0, abs(a)
    elif a == 0.0:
        return 0.0, math.copysign(1.0, b), abs(b)
    elif abs(b) > abs(a):
        tau = a / b
        s = math.copysign(1.0, b) / math.sqrt(1.0 + tau * tau)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = math.copysign(1.0, a) / math.sqrt(1.0 + tau * tau)
        s = c * tau
        r = a / c
    return c, s, r
