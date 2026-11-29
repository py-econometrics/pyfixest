"""
Safe anytime-valid inference (SAVI) formulas for linear models.

This module implements the asymptotic t/g-mixture e-value and confidence
sequence formulas from:

    Lindon, Michael; Ham, Dae Woong; Tingley, Martin; and Bojinov, Iavor
    (2026). "Anytime-Valid Inference in Linear Models with Applications to
    Regression-Adjusted Causal Inference." Journal of the American Statistical
    Association. https://doi.org/10.1080/01621459.2026.2692052

The public pyfixest model methods expose these formulas as SAVI e-values,
sequential p-values, and confidence sequences. They use an asymptotic
time-uniform approximation. Users must prespecify the tested restriction and
mixture precision, and ensure that the sequential sampling units satisfy the
assumptions of the chosen variance estimator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from pyfixest.errors import EmptyVcovError
from pyfixest.utils.dev_utils import _select_coefnames_and_indices

if TYPE_CHECKING:
    from pyfixest.estimation.models.feols_ import Feols

SAVI_REFERENCE = (
    "Lindon, Michael; Ham, Dae Woong; Tingley, Martin; and Bojinov, Iavor "
    '(2026). "Anytime-Valid Inference in Linear Models with Applications to '
    'Regression-Adjusted Causal Inference." Journal of the American '
    "Statistical Association. https://doi.org/10.1080/01621459.2026.2692052"
)

_SAVI_SUPPORTED_VCOV_TYPES = ("iid", "hetero")


def _validate_positive_float(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite; got {value!r}.")
    return value


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be between 0 and 1, exclusive; got {alpha!r}.")
    return alpha


def _savi_e_value(
    f_statistic: float | np.ndarray,
    dfn: float,
    dfd: float,
    nobs: float,
    mixture_precision: float,
) -> np.ndarray:
    """Compute asymptotic SAVI e-values from F statistics.

    The formula is the g-prior/asymptotic t expression from Lindon, Ham,
    Tingley, and Bojinov (2026) for a restriction with numerator dimension
    `dfn` and denominator degrees of freedom `dfd`.
    It For coefficient-wise t tests, pass `t_statistic ** 2` as `f_statistic`
    and `dfn=1`.
    """
    f_statistic = np.asarray(f_statistic, dtype=float)
    g_ratio = mixture_precision / (mixture_precision + nobs)
    stat_ratio = dfn / dfd * f_statistic
    log_e_value = dfn / 2 * np.log(g_ratio) + (dfd + dfn) / 2 * (
        np.log1p(stat_ratio) - np.log1p(g_ratio * stat_ratio)
    )
    return np.exp(log_e_value)


def _savi_confidence_radius(
    alpha: float,
    mixture_precision: float,
    nobs: float,
    dfd: float,
) -> float:
    """Compute the coefficient-wise SAVI confidence-sequence radius."""
    g_ratio = mixture_precision / (mixture_precision + nobs)
    boundary = (alpha**2 * g_ratio) ** (1 / (dfd + 1))
    denominator = boundary - g_ratio
    if denominator <= 0:
        return np.inf
    return float(np.sqrt(dfd * (1 - boundary) / denominator))


def optimal_mixture_precision(
    nobs: float, number_of_coefficients: float, alpha: float
) -> float:
    """
    Choose mixture precision for a SAVI confidence sequence at a planned sample size.

    Call as `pf.optimal_mixture_precision(...)` after `import pyfixest as pf`.
    Choose the precision before observing outcomes or beginning monitoring, then
    use that same value across looks at the accumulating sample.

    Parameters
    ----------
    nobs : float
        Positive target number of observations, greater than
        `number_of_coefficients`. This is the planned sample size, not a signal
        to retune precision after inspecting the fitted results.

    number_of_coefficients : float
        Positive number of estimated coefficients, including the intercept.

    alpha : float
        Significance level between zero and one.

    Returns
    -------
    float
        Mixture precision optimized for the target sample size.

    Examples
    --------
    Plan a model with an intercept and two slopes, then reuse its chosen precision:

    ```{python}
    import pyfixest as pf

    precision = pf.optimal_mixture_precision(
        nobs=1000, number_of_coefficients=3, alpha=0.05
    )
    data = pf.get_data(seed=1234)
    fit = pf.feols("Y ~ X1 + X2", data=data, vcov="hetero")
    fit.confint(inference_type="savi", mixture_precision=precision)
    fit.evalue(mixture_precision=precision)
    fit.pvalue_savi(mixture_precision=precision)
    ```

    Raises
    ------
    ValueError
        If inputs are outside their stated ranges or if no finite optimum exists
        for this sample-size, coefficient-count and significance-level combination.

    Notes
    -----
    SAVI currently supports unweighted OLS without instruments or absorbed fixed
    effects, using iid, hetero, HC1, HC2 or HC3 covariance. Confidence sequences,
    e-values and sequential p-values use an asymptotic construction and are
    coefficient-wise; tuning does not adjust for multiple coefficients.

    See Also
    --------
    [fit.confint()](/reference/estimation.models.feols_.Feols.confint.qmd) computes SAVI confidence sequences.
    [fit.evalue()](/reference/estimation.models.feols_.Feols.evalue.qmd) and
    [fit.pvalue_savi()](/reference/estimation.models.feols_.Feols.pvalue_savi.qmd) test zero-coefficient nulls.
    """
    nobs = _validate_positive_float(nobs, "nobs")
    number_of_coefficients = _validate_positive_float(
        number_of_coefficients, "number_of_coefficients"
    )
    if nobs <= number_of_coefficients:
        raise ValueError(
            f"nobs must be greater than number_of_coefficients; got nobs={nobs:g} "
            f"and number_of_coefficients={number_of_coefficients:g}."
        )
    alpha = _validate_alpha(alpha)

    dfd = nobs - number_of_coefficients
    t_max = alpha ** (2 / dfd)
    upper_bound = nobs * t_max / (1 - t_max)
    if upper_bound <= 1:
        raise ValueError(
            "No finite optimal mixture precision exists for these inputs because "
            f"the optimization upper bound ({upper_bound:g}) is not greater than 1."
        )

    result = minimize_scalar(
        lambda mixture_precision: _savi_confidence_radius(
            alpha=alpha,
            mixture_precision=mixture_precision,
            nobs=nobs,
            dfd=dfd,
        ),
        bounds=(1.0, upper_bound),
        method="bounded",
    )
    return float(result.x)


def _validate_savi_model(*, model: Feols, method: str) -> None:
    """Reject fitted-model configurations not supported by SAVI."""
    model._require_capability(capability="anytime_valid_inference", method=method)
    if model.options.has_weights:
        raise NotImplementedError(
            "SAVI inference does not currently support weighted feols models."
        )
    if model.model.has_fixef:
        raise NotImplementedError(
            "SAVI inference does not currently support feols models with fixed effects."
        )
    if not hasattr(model, "variance_covariance"):
        raise EmptyVcovError()
    vcov_type = model.variance_covariance.spec.vcov_type
    if vcov_type not in _SAVI_SUPPORTED_VCOV_TYPES:
        raise NotImplementedError(
            f"SAVI inference does not support vcov type {vcov_type!r}. "
            "Supported types are iid, hetero, HC1, HC2, and HC3."
        )


def _evalue(
    model: Feols,
    mixture_precision: float = 1.0,
) -> pd.Series:
    """Compute coefficient-wise SAVI e-values for a validated model."""
    mixture_precision = _validate_positive_float(mixture_precision, "mixture_precision")
    values = _savi_e_value(
        model.coeftable.tstat**2,
        dfn=1,
        dfd=model.variance_covariance.df_t,
        nobs=model.sample_info.n_obs,
        mixture_precision=mixture_precision,
    )
    return pd.Series(values, index=model._coefnames, name="e_value")


def _pvalue_savi(
    model: Feols,
    mixture_precision: float = 1.0,
) -> pd.Series:
    """Compute coefficient-wise SAVI sequential p-values for a validated model."""
    e_values = _evalue(model=model, mixture_precision=mixture_precision)
    values = np.minimum(1.0, 1.0 / e_values.to_numpy())
    return pd.Series(values, index=e_values.index, name="Pr(>|t|)")


def _confint(
    model: Feols,
    alpha: float = 0.05,
    mixture_precision: float = 1.0,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool | None = False,
) -> pd.DataFrame:
    """Compute coefficient-wise SAVI confidence sequences for a validated model."""
    alpha = _validate_alpha(alpha)
    mixture_precision = _validate_positive_float(mixture_precision, "mixture_precision")

    coefnames, coef_indices = _select_coefnames_and_indices(
        model._coefnames, keep, drop, exact_match
    )
    critical_value = _savi_confidence_radius(
        alpha=alpha,
        mixture_precision=mixture_precision,
        nobs=model.sample_info.n_obs,
        dfd=model.variance_covariance.df_t,
    )
    standard_errors = model.coeftable.se[coef_indices]
    estimates = model._beta_hat[coef_indices]

    df = pd.DataFrame(
        {
            f"{alpha / 2 * 100:.1f}%": estimates - critical_value * standard_errors,
            f"{(1 - alpha / 2) * 100:.1f}%": estimates
            + critical_value * standard_errors,
        },
        index=coefnames,
    )
    return df
