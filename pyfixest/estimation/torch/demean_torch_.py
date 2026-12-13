"""
FWL demeaning via LSMR in pure PyTorch.

Builds a sparse CSR dummy matrix D directly from integer-encoded fixed effects
(no formulaic/pandas dependency), then solves D @ theta = x via LSMR per column
on CPU. Diagonal preconditioning normalizes column norms when group sizes vary.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from pyfixest.estimation.torch._preconditioned_sparse import _PreconditionedSparse
from pyfixest.estimation.torch._sparse_dummy import (
    _build_sparse_dummy,
    _scale_sparse_rows,
)
from pyfixest.estimation.torch.lsmr_torch import lsmr_torch


def _lsmr_istop_is_success(istop: int) -> bool:
    """Treat standard LSMR stopping codes 1-6 as successful termination."""
    return 1 <= int(istop) <= 6


@torch.no_grad()
def _demean_torch_impl(
    x: NDArray[np.float64],
    flist: NDArray[np.uint64] | None,
    weights: NDArray[np.float64] | None,
    tol: float,
    maxiter: int,
    dtype: torch.dtype,
) -> tuple[NDArray[np.float64], bool]:
    """Inner implementation wrapped in torch.no_grad() to skip autograd overhead."""
    if flist is None:
        raise ValueError("flist cannot be None")
    if weights is None:
        weights = np.ones(x.shape[0], dtype=np.float64)

    was_1d = x.ndim == 1
    x_2d = x[:, None] if was_1d else x
    weights_1d = weights.ravel()

    # from_numpy is zero-copy; .to() copies only when dtype changes.
    x_c = x_2d if x_2d.flags["C_CONTIGUOUS"] else np.ascontiguousarray(x_2d)
    w_c = (
        weights_1d
        if weights_1d.flags["C_CONTIGUOUS"]
        else np.ascontiguousarray(weights_1d)
    )
    x_t = torch.from_numpy(x_c).to(dtype=dtype)
    w_t = torch.from_numpy(w_c).to(dtype=dtype)

    flist_2d = flist if flist.ndim == 2 else flist[:, None]

    D_unweighted = _build_sparse_dummy(flist_2d, dtype)
    _, D_cols = D_unweighted.shape
    K = x_t.shape[1]

    sqrt_w = torch.sqrt(w_t)
    x_w = x_t * sqrt_w[:, None]

    D_weighted = _scale_sparse_rows(D_unweighted, sqrt_w)

    # Diagonal preconditioning: M_inv = 1 / sqrt(D_unweighted^T @ w)
    # D_unweighted^T @ w gives the sum of weights per group
    group_weights = D_unweighted.t() @ w_t

    # Guard against zero-weight groups (would produce inf in M_inv)
    zero_weight_mask = group_weights <= 0.0
    if zero_weight_mask.any():
        bad_groups = zero_weight_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        raise ValueError(
            f"Fixed effect groups {bad_groups} have zero total weight. "
            f"Check your weights or fixed effect encoding."
        )

    M_inv = 1.0 / torch.sqrt(group_weights)

    # Build preconditioned operator once (not per column)
    A_precond = _PreconditionedSparse(D_weighted, M_inv)

    theta = torch.zeros(D_cols, K, dtype=dtype)
    success = True
    for k in range(K):
        z, istop, _itn, _normr, _normar, _normA, _condA, _normx = lsmr_torch(
            A_precond,
            x_w[:, k],
            damp=0.0,
            atol=tol,
            btol=tol,
            maxiter=maxiter,
        )
        theta[:, k] = M_inv * z
        success = success and _lsmr_istop_is_success(istop)

    x_demeaned = x_t - D_unweighted @ theta

    result = x_demeaned.numpy()
    if was_1d:
        result = result[:, 0]

    return result, success


def demean_torch(
    x: NDArray[np.float64],
    flist: NDArray[np.uint64] | None = None,
    weights: NDArray[np.float64] | None = None,
    tol: float = 1e-8,
    maxiter: int = 100_000,
    dtype: torch.dtype = torch.float64,
) -> tuple[NDArray[np.float64], bool]:
    """
    Demean x by projecting out fixed effects via FWL + LSMR.

    Runs on CPU.

    Parameters
    ----------
    x : np.ndarray, shape (N,) or (N, K)
        Variables to demean.
    flist : np.ndarray, shape (N, n_factors), dtype uint64
        Integer-encoded fixed effects.
    weights : np.ndarray, shape (N,)
        Observation weights (1.0 for equal weighting).
    tol : float
        Convergence tolerance for LSMR (used as both atol and btol).
    maxiter : int
        Maximum LSMR iterations per column.
    dtype : torch.dtype
        Tensor dtype. Default ``torch.float64`` for full precision.

    Returns
    -------
    x_demeaned : np.ndarray
        Residuals after projecting out fixed effects. Same shape as input x.
    success : bool
        True if LSMR converged for all columns.
    """
    if flist is None:
        raise ValueError(
            "Torch demeaning needs an array of fixed-effect level codes, one row "
            "per observation and one column per fixed effect. flist was None."
        )
    if weights is None:
        weights = np.ones(x.shape[0], dtype=np.float64)

    return _demean_torch_impl(x, flist, weights, tol, maxiter, dtype)
