"""
Public PyTorch LSMR API and dispatchers.

Implementation modules:
- ``_lsmr_single.py`` for single-RHS eager/compiled variants
- ``_lsmr_batched.py`` for multi-RHS eager/compiled variants
- ``_lsmr_helpers.py`` for shared sparse/Givens helpers
- ``_lsmr_compiled_core.py`` for packed-state compiled scalar kernels

Public entry points:
- ``lsmr_torch()`` dispatches: CUDA -> compiled, CPU/MPS -> eager
- ``lsmr_torch_batched()`` dispatches: CUDA -> compiled batched,
  CPU/MPS -> eager batched
"""

from __future__ import annotations

import warnings

import torch

from pyfixest.estimation.torch._lsmr_batched import (
    _lsmr_batched,
    _lsmr_compiled_batched,
)
from pyfixest.estimation.torch._lsmr_single import _lsmr_compiled, _lsmr_eager
from pyfixest.utils.dev_utils import _find_stack_level


@torch.no_grad()
def lsmr_torch(
    A,
    b: torch.Tensor,
    damp: float = 0.0,
    atol: float = 1e-8,
    btol: float = 1e-8,
    conlim: float = 1e8,
    maxiter: int | None = None,
    use_compile: bool | None = None,
) -> tuple[torch.Tensor, int, int, float, float, float, float, float]:
    """
    Solve a single right-hand side with PyTorch LSMR.

    Dispatches by device when ``use_compile is None``: CUDA uses the compiled
    kernel (fusing ~60 scalar ops); CPU and MPS use the eager implementation
    (``torch.compile`` is not reliable on MPS for LSMR).
    """
    device = b.device
    if use_compile is None:
        use_compile = device.type == "cuda"
    elif use_compile and device.type == "mps":
        warnings.warn(
            "torch.compile is not supported reliably on MPS for LSMR; "
            "falling back to eager execution.",
            RuntimeWarning,
            stacklevel=_find_stack_level(),
        )
        use_compile = False

    if use_compile:
        return _lsmr_compiled(
            A,
            b,
            damp=damp,
            atol=atol,
            btol=btol,
            conlim=conlim,
            maxiter=maxiter,
            use_compile=True,
        )
    return _lsmr_eager(
        A,
        b,
        damp=damp,
        atol=atol,
        btol=btol,
        conlim=conlim,
        maxiter=maxiter,
    )


@torch.no_grad()
def lsmr_torch_batched(
    A,
    B: torch.Tensor,
    damp: float = 0.0,
    atol: float = 1e-8,
    btol: float = 1e-8,
    conlim: float = 1e8,
    maxiter: int | None = None,
    use_compile: bool | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Solve K right-hand sides simultaneously via batched LSMR with SpMM."""
    device = B.device
    if use_compile is None:
        use_compile = device.type == "cuda"
    elif use_compile and device.type == "mps":
        warnings.warn(
            "torch.compile is not supported reliably on MPS for batched LSMR; "
            "falling back to eager execution.",
            RuntimeWarning,
            stacklevel=_find_stack_level(),
        )
        use_compile = False

    if use_compile:
        return _lsmr_compiled_batched(
            A,
            B,
            damp=damp,
            atol=atol,
            btol=btol,
            conlim=conlim,
            maxiter=maxiter,
            use_compile=True,
        )
    return _lsmr_batched(
        A,
        B,
        damp=damp,
        atol=atol,
        btol=btol,
        conlim=conlim,
        maxiter=maxiter,
    )


__all__ = [
    "_lsmr_batched",
    "_lsmr_compiled",
    "_lsmr_compiled_batched",
    "_lsmr_eager",
    "lsmr_torch",
    "lsmr_torch_batched",
]
