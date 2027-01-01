from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from pyfixest.core.crv1 import crv1_vcov_qreg_loop
from pyfixest.estimation.internals.literals import QuantregMethodOptions

if TYPE_CHECKING:
    from pyfixest.estimation.quantreg.frisch_newton_ip import QuantregSolution


def _invert_covariance_component(matrix: np.ndarray, *, component: str) -> np.ndarray:
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            f"Quantile regression could not compute the {component} variance-covariance matrix. "
            f"A {matrix.shape[0]} by {matrix.shape[1]} matrix could not be inverted. "
            "Check for redundant regressors or insufficient variation at the fitted quantile."
        ) from exc


def get_hall_sheather_bandwidth(q: float, N: float, alpha: float = 0.05) -> float:
    "Compute the Hall-Sheather bandwidth."
    x0 = norm.ppf(q)
    f0 = norm.pdf(x0)

    h = (
        N ** (-1 / 3)
        * norm.ppf(1 - alpha / 2) ** (2 / 3)
        * ((1.5 * f0**2) / (2 * x0**2 + 1)) ** (1 / 3)
    )

    return h


def _vcov_bandwidth(q: float, N: float) -> float:
    """Return the bandwidth of the quantile variance estimators.

    All of them evaluate the quantiles ``q - h`` and ``q + h``, so both must be
    inside [0, 1].
    """
    h = get_hall_sheather_bandwidth(q=q, N=N)
    if q - h < 0 or q + h > 1:
        raise ValueError(
            "Quantile regression inference needs quantile plus or minus its "
            f"Hall-Sheather bandwidth inside [0, 1], but quantile={q:g} with "
            f"bandwidth {h:.3g} gives [{q - h:.3g}, {q + h:.3g}] for {N} "
            "observations. Use a quantile closer to 0.5 or more observations."
        )
    return h


def _require_finite(vcov: np.ndarray) -> np.ndarray:
    """Reject the non-finite matrix that a kernel density of zero width leaves."""
    if not np.isfinite(vcov).all():
        raise ValueError(
            "Quantile regression could not estimate the variance-covariance matrix "
            "because the residuals near the fitted quantile have no spread, as "
            "with a constant outcome or one that takes the same value for most "
            "observations."
        )
    return vcov


def vcov_iid_qreg(
    X: np.ndarray, Y: np.ndarray, u_hat: np.ndarray, q: float, N: int
) -> np.ndarray:
    "Implement the kernel-based sandwich estimator from Powell (1991)."
    h = _vcov_bandwidth(q=q, N=N)
    # interquartile range of u_hat - this is what both quantreg and statsmodels use
    # (all three logical lines below in fact)
    rq = np.quantile(np.abs(u_hat), 0.75) - np.quantile(np.abs(u_hat), 0.25)
    sigma = np.std(Y)
    hk = np.minimum(sigma, rq / 1.34) * (norm.ppf(q + h) - norm.ppf(q - h))

    f = 1 / (2 * N * hk) * np.sum(np.abs(u_hat) < hk)

    D = X.T @ X
    Dinv = _invert_covariance_component(D, component="iid")

    return _require_finite(1 / (f**2) * q * (1 - q) * Dinv)


def vcov_hetero_qreg(
    X: np.ndarray, Y: np.ndarray, u_hat: np.ndarray, q: float, N: int
) -> np.ndarray:
    """
    Implement R quantreg's heteroskedasticity-robust kernel sandwich.

    For a valid Hall-Sheather bandwidth, use the Gaussian density estimate for
    each residual from ``summary.rq(se="ker")`` in the Powell (1991) sandwich.
    R halves the bandwidth until ``q ± h`` fits inside [0, 1]. PyFixest requires
    the original bandwidth to satisfy this condition for every estimator.
    """
    h = _vcov_bandwidth(q=q, N=N)

    residual_iqr = np.quantile(u_hat, 0.75) - np.quantile(u_hat, 0.25)
    residual_scale = min(np.std(u_hat, ddof=1), residual_iqr / 1.34)
    residual_bandwidth = residual_scale * (norm.ppf(q + h) - norm.ppf(q - h))
    if not np.isfinite(residual_bandwidth) or residual_bandwidth <= 0:
        raise ValueError(
            "The kernel residual bandwidth must be finite and strictly positive. "
            "Check whether the residuals near the fitted quantile have no spread."
        )

    density = norm.pdf(u_hat / residual_bandwidth) / residual_bandwidth
    hessian = X.T @ (density[:, np.newaxis] * X)
    bread = _invert_covariance_component(hessian, component="heteroskedasticity-robust")
    meat = q * (1 - q) * X.T @ X

    return _require_finite(bread @ meat @ bread)


def vcov_nid_qreg(
    X: np.ndarray,
    Y: np.ndarray,
    beta_hat: np.ndarray,
    q: float,
    N: int,
    method: QuantregMethodOptions,
    fit: Callable[..., QuantregSolution],
) -> np.ndarray:
    """
    Compute nonparametric IID (NID) vcov matrix using the Hall-Sheather bandwidth
    as developed in Hendricks and Koenker (1991).

    Note: the estimator is actually heteroskedasticity robust, despite its name.
    'nid' stands for 'non-iid'.
    For details, see page 80 in Koenker's "Quantile Regression" (2005) book.
    """
    h = _vcov_bandwidth(q=q, N=N)
    beta_init = beta_hat if method == "pfn" else None

    beta_hat_plus = fit(X=X, Y=Y, q=q + h, beta_init=beta_init).beta
    beta_hat_minus = fit(X=X, Y=Y, q=q - h, beta_init=beta_init).beta

    # eps: small tolerance parameter to avoid division by zero
    # when di = 0; set to sqrt of machine epsilon in quantreg
    eps = np.finfo(float).eps ** 0.5
    # equation (2)
    di = X @ (beta_hat_plus - beta_hat_minus)
    # equation (3)
    Fplus = np.maximum(0, (2 * h) / (di - eps))

    # general Huber structure, see page 74 in Koenker.
    J = X.T @ X
    XFplus = X * np.sqrt(Fplus[:, np.newaxis])
    H = XFplus.T @ XFplus
    Hinv = _invert_covariance_component(H, component="nid")

    return _require_finite(q * (1 - q) * Hinv @ J @ Hinv)


def vcov_crv1_qreg(
    X: np.ndarray,
    u_hat: np.ndarray,
    q: float,
    clustid: np.ndarray,
    cluster_col: np.ndarray,
) -> np.ndarray:
    """
    Implement cluster robust variance estimator for quantile regression following
    Parente and Santos Silva, 2016.
    """
    N, _ = X.shape

    kappa = np.median(np.abs(u_hat - np.median(u_hat)))
    h_G = _vcov_bandwidth(q=q, N=N)
    delta = kappa * (norm.ppf(q + h_G) - norm.ppf(q - h_G))

    A, B = crv1_vcov_qreg_loop(
        X, clustid.astype(np.uintp), cluster_col.astype(np.uintp), q, u_hat, delta
    )
    B_inv = _invert_covariance_component(B, component="cluster-robust")
    return _require_finite(B_inv @ A @ B_inv)
