from __future__ import annotations

import math

import torch

from pyfixest.estimation.torch._lsmr_helpers import (
    _matvec,
    _precompute_transpose,
    _rmatvec,
    _sym_ortho,
)

# Guard value for divisions that can be zero (e.g. normb, rho, rhodold).
_DIV_GUARD = 1e-30


def _lsmr_eager(
    A,
    b: torch.Tensor,
    damp: float = 0.0,
    atol: float = 1e-8,
    btol: float = 1e-8,
    conlim: float = 1e8,
    maxiter: int | None = None,
) -> tuple[torch.Tensor, int, int, float, float, float, float, float]:
    """
    LSMR iterative solver for sparse least-squares problems, in pure PyTorch.

    Solves ``min ||b - Ax||_2`` (or the damped variant) where A is a sparse
    CSR tensor and b is a dense vector.
    """
    m, n = A.shape
    device = b.device
    dtype = b.dtype

    if maxiter is None:
        maxiter = min(m, n)
    if maxiter <= 0:
        raise ValueError("maxiter must be a positive integer")

    At = _precompute_transpose(A)

    u = b.clone()
    normb = torch.linalg.norm(b).item()

    x = torch.zeros(n, device=device, dtype=dtype)
    beta = normb

    if beta > 0:
        u = u * (1.0 / beta)
        v = _rmatvec(At, u)
        alpha = torch.linalg.norm(v).item()
    else:
        v = torch.zeros(n, device=device, dtype=dtype)
        alpha = 0.0

    if alpha > 0:
        v = v * (1.0 / alpha)

    itn = 0
    zetabar = alpha * beta
    alphabar = alpha
    rho = 1.0
    rhobar = 1.0
    cbar = 1.0
    sbar = 0.0

    h = v.clone()
    hbar = torch.zeros(n, device=device, dtype=dtype)

    betadd = beta
    betad = 0.0
    rhodold = 1.0
    tautildeold = 0.0
    thetatilde = 0.0
    zeta = 0.0
    d = 0.0

    normA2 = alpha * alpha
    maxrbar = 0.0
    minrbar = 1e100
    normA = math.sqrt(normA2)
    condA = 1.0
    normx = 0.0

    istop = 0
    ctol = 1.0 / conlim if conlim > 0 else 0.0
    normr = beta
    normar = alpha * beta

    if normar == 0.0:
        return x, istop, itn, normr, normar, normA, condA, normx

    if normb == 0.0:
        x.zero_()
        return x, istop, itn, normr, normar, normA, condA, normx

    while itn < maxiter:
        itn += 1

        u = _matvec(A, v) - alpha * u
        beta = torch.linalg.norm(u).item()

        if beta > 0:
            u *= 1.0 / beta
            v = _rmatvec(At, u) - beta * v
            alpha = torch.linalg.norm(v).item()
            if alpha > 0:
                v *= 1.0 / alpha

        chat, shat, alphahat = _sym_ortho(alphabar, damp)

        rhoold = rho
        c, s, rho = _sym_ortho(alphahat, beta)
        thetanew = s * alpha
        alphabar = c * alpha

        rhobarold = rhobar
        zetaold = zeta
        thetabar = sbar * rho
        rhotemp = cbar * rho
        cbar, sbar, rhobar = _sym_ortho(rhotemp, thetanew)
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar

        hbar = h + hbar * (-(thetabar * rho) / max(rhoold * rhobarold, _DIV_GUARD))
        x = x + (zeta / max(rho * rhobar, _DIV_GUARD)) * hbar
        h = v + h * (-(thetanew / max(rho, _DIV_GUARD)))

        betaacute = chat * betadd
        betacheck = -shat * betadd

        betahat = c * betaacute
        betadd = -s * betaacute

        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat

        tautildeold = (zetaold - thetatildeold * tautildeold) / max(
            rhotildeold, _DIV_GUARD
        )
        taud = (zeta - thetatilde * tautildeold) / max(rhodold, _DIV_GUARD)
        d = d + betacheck * betacheck
        normr = math.sqrt(d + (betad - taud) ** 2 + betadd * betadd)

        normA2 = normA2 + beta * beta
        normA = math.sqrt(normA2)
        normA2 = normA2 + alpha * alpha

        maxrbar = max(maxrbar, rhobarold)
        if itn > 1:
            minrbar = min(minrbar, rhobarold)
        condA = max(maxrbar, rhotemp) / max(min(minrbar, rhotemp), _DIV_GUARD)

        normar = abs(zetabar)
        normx = torch.linalg.norm(x).item()

        test1 = normr / normb
        test2 = normar / (normA * normr) if normA * normr != 0 else float("inf")
        test3 = 1.0 / condA
        t1 = test1 / (1.0 + normA * normx / normb)
        rtol = btol + atol * normA * normx / normb

        if itn >= maxiter:
            istop = 7
        if 1.0 + test3 <= 1.0:
            istop = 6
        if 1.0 + test2 <= 1.0:
            istop = 5
        if 1.0 + t1 <= 1.0:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1

        if istop > 0:
            break

    return x, istop, itn, normr, normar, normA, condA, normx
