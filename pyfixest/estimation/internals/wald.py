"""Shared utilities for Wald tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, f

from pyfixest.estimation.internals.literals import WaldDistributionOptions
from pyfixest.estimation.internals.model_state import WaldTest


def _normalize_q(q: float | np.ndarray | None, n_restrictions: int) -> np.ndarray:
    """Normalize the right-hand side of a Wald restriction."""
    if q is None:
        return np.zeros(n_restrictions)

    q_array = np.asarray(q)
    if q_array.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(
            f"q must be a numeric scalar or array; got dtype {q_array.dtype}."
        )
    q_array = q_array.astype(float, copy=False)
    if not np.isfinite(q_array).all():
        raise ValueError(
            "q must contain finite null values. Check q for missing or infinite values."
        )

    if q_array.ndim == 0:
        return np.full(n_restrictions, float(q_array))
    if q_array.ndim != 1:
        raise ValueError(
            f"q must be a one-dimensional array or a scalar; got shape {q_array.shape}."
        )
    if q_array.shape[0] != n_restrictions:
        raise ValueError(
            f"q must have the same number of rows as R; got {q_array.shape[0]} values "
            f"for {n_restrictions} rows."
        )
    return q_array


# A regular covariance matrix keeps its smallest eigenvalue on the correlation
# scale well above this share of the largest one, and rounding noise in a rank
# deficient one stays well below it.
_SINGULAR_VCOV_RTOL = 1e-12


def _has_full_rank(vcov: np.ndarray) -> bool:
    """Whether a covariance matrix is finite and numerically nonsingular.

    The eigenvalues are taken on the correlation scale, so the answer does not
    depend on the units of the coefficients. Their absolute values are compared
    because multiway clustering can give an indefinite matrix of full rank.
    """
    variances = np.abs(np.diag(vcov))
    if not np.isfinite(vcov).all() or not (variances > 0).all():
        return False
    se = np.sqrt(variances)
    eigenvalues = np.abs(np.linalg.eigvalsh(vcov / np.outer(se, se)))
    return bool(eigenvalues.min() > _SINGULAR_VCOV_RTOL * eigenvalues.max())


def _wald_statistic(
    beta_hat: np.ndarray,
    vcov: np.ndarray,
    R: np.ndarray,
    q: float | np.ndarray | None = None,
) -> tuple[float, int]:
    """Compute a Wald quadratic form and its numerator degrees of freedom.

    The quadratic form is NaN when the covariance matrix of the restrictions is
    singular or not finite.
    """
    beta_hat = np.asarray(beta_hat, dtype=float)
    vcov = np.asarray(vcov, dtype=float)
    R = np.asarray(R, dtype=float)

    if R.ndim == 1:
        R = R.reshape((1, len(R)))

    if R.ndim != 2:
        raise ValueError(
            f"R must be a one- or two-dimensional array; got shape {R.shape}."
        )

    if R.shape[1] != beta_hat.shape[0]:
        raise ValueError(
            "The number of columns of R must be equal to the number of coefficients. "
            f"Got {R.shape[1]} columns for {beta_hat.shape[0]} coefficients. "
            "Order the columns of R as in fit.coef().index."
        )

    if not np.isfinite(R).all():
        raise ValueError(
            "R must contain finite restriction weights. Check its rows for missing or infinite values."
        )
    if R.shape[0] == 0 or np.linalg.matrix_rank(R) != R.shape[0]:
        raise ValueError(
            "R must have full row rank. Supply at least one restriction and remove "
            "rows that are duplicates or linear combinations of other restrictions."
        )

    q_array = _normalize_q(q, R.shape[0])

    bread = R @ beta_hat - q_array
    restriction_vcov = R @ vcov @ R.T
    if not _has_full_rank(restriction_vcov):
        return float("nan"), R.shape[0]
    meat = np.linalg.pinv(restriction_vcov)
    wald_statistic = float(bread.T @ meat @ bread)
    return wald_statistic, R.shape[0]


def wald_test(
    *,
    beta_hat: np.ndarray,
    vcov: np.ndarray,
    R: np.ndarray,
    q: float | np.ndarray | None,
    df2: int | float,
    distribution: WaldDistributionOptions,
    vcov_type: str,
) -> WaldTest:
    """Test the linear hypothesis R @ beta = q.

    Parameters
    ----------
    beta_hat : np.ndarray
        Estimated coefficients, shape (n_coefficients,).
    vcov : np.ndarray
        Variance-covariance matrix for `beta_hat`, shape (n_coefficients,
        n_coefficients).
    R : np.ndarray
        Restriction matrix of full row rank, shape (n_restrictions,
        n_coefficients).
    q : float or np.ndarray or None
        Right-hand side of the restriction. `None` is a vector of zeros.
    df2 : int or float
        Denominator degrees of freedom of the F distribution.
    distribution : {"F", "chi2"}
        Reference distribution used for the p-value.
    vcov_type : str
        Name of the variance estimator, recorded on the result.

    Returns
    -------
    WaldTest
        The statistic of `distribution`, its p-value, both scalings of the
        quadratic form, and the degrees of freedom. The statistics and the
        p-value are NaN when the test is undefined because the covariance
        matrix of the restrictions is singular or not finite.
    """
    W, df1 = _wald_statistic(beta_hat=beta_hat, vcov=vcov, R=R, q=q)
    f_statistic = W / df1

    if distribution == "F":
        stat = f_statistic
        pvalue = 1 - f.cdf(f_statistic, dfn=df1, dfd=df2)
    else:
        stat = W
        pvalue = chi2.sf(W, df1)

    return WaldTest(
        stat=float(stat),
        pvalue=float(pvalue),
        df1=df1,
        df2=df2,
        distribution=distribution,
        vcov_type=vcov_type,
        wald_statistic=W,
        f_statistic=f_statistic,
    )
