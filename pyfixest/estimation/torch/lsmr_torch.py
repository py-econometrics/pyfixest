"""
Public PyTorch LSMR API.

``lsmr_torch()`` runs the eager single-RHS solver in ``_lsmr_single.py``;
``_lsmr_helpers.py`` holds the shared sparse and Givens helpers.
"""

from __future__ import annotations

import torch

from pyfixest.estimation.torch._lsmr_single import _lsmr_eager


@torch.no_grad()
def lsmr_torch(
    A,
    b: torch.Tensor,
    damp: float = 0.0,
    atol: float = 1e-8,
    btol: float = 1e-8,
    conlim: float = 1e8,
    maxiter: int | None = None,
) -> tuple[torch.Tensor, int, int, float, float, float, float, float]:
    """LSMR solver for a single right-hand side, on CPU."""
    return _lsmr_eager(
        A,
        b,
        damp=damp,
        atol=atol,
        btol=btol,
        conlim=conlim,
        maxiter=maxiter,
    )


__all__ = ["lsmr_torch"]
