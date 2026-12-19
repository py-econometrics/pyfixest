from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

from pyfixest.demeaners import AnyDemeaner
from pyfixest.estimation.api.utils import (
    _estimation_input_checks,
    _resolve_ssc,
    _resolve_vcov,
)
from pyfixest.estimation.config import EstimationConfig
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demeaner_options import (
    _resolve_demeaner,
    _warn_if_experimental_torch_demeaner,
)
from pyfixest.estimation.internals.literals import (
    EstimationMethod,
    FamilyOptions,
    FixedRmOptions,
    SolverOptions,
    VcovTypeOptions,
    WeightsTypeOptions,
    _validate_literal_argument,
)
from pyfixest.estimation.internals.model_state import GlmEstimationOptions
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.plan_ import plan_formulas
from pyfixest.estimation.runner import run_estimation
from pyfixest.utils.dev_utils import DataFrameType, _find_stack_level
from pyfixest.utils.utils import Ssc, capture_context

_GLM_METHODS: dict[FamilyOptions, EstimationMethod] = {
    "poisson": "fepois",
    "logit": "feglm-logit",
    "probit": "feglm-probit",
    "gaussian": "feglm-gaussian",
}


def feglm(
    fml: str,
    data: DataFrameType,
    family: FamilyOptions,
    vcov: VcovTypeOptions | dict[str, str] | None = None,
    vcov_kwargs: dict[str, str | int] | None = None,
    weights: str | None = None,
    weights_type: WeightsTypeOptions = "aweights",
    offset: str | None = None,
    ssc: Ssc | Mapping[str, Any] | None = None,
    fixef_rm: FixedRmOptions = "singleton",
    iwls_tol: float = 1e-08,
    iwls_maxiter: int = 25,
    collin_tol: float = 1e-09,
    separation_check: list[str] | None = None,
    solver: SolverOptions = "scipy.linalg.solve",
    demeaner: AnyDemeaner | None = None,
    drop_intercept: bool = False,
    copy_data: bool = True,
    store_data: bool = True,
    lean: bool = False,
    context: int | Mapping[str, Any] | None = None,
    split: str | None = None,
    fsplit: str | None = None,
    accelerate: bool = True,
) -> Feols | Fepois | FixestMulti:
    """
    Estimate generalized linear models with fixed effects.

    Supports `"logit"`, `"probit"`, and `"gaussian"` (returning
    [Feglm](/reference/estimation.models.feglm_.Feglm.qmd) subclasses) as well
    as `"poisson"` (returning
    [Fepois](/reference/estimation.models.fepois_.Fepois.qmd)).

    Parameters
    ----------
    fml : str
        A two-sided formula, e.g. `"Y ~ X1 + X2 | FE1 + FE2"`. The optional
        part after `|` lists the fixed effects. Special syntax includes
        stepwise operators (`sw()`, `sw0()`, `csw()`, `csw0()`, `mvsw()`),
        multiple dependent variables (`sw(Y1, Y2) ~ X`), categorical interactions
        (`i(X1, X2)`), interacted fixed effects (`fe1:fe2`), and varying slopes
        (`fe1[x]`, `fe1[[x]]`). See the
        [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    data : DataFrameType
        A pandas or polars DataFrame containing the variables in the formula.

    family : FamilyOptions
        GLM family: `"gaussian"`, `"logit"`, `"probit"`, or `"poisson"`.
        Passing `"poisson"` matches `pf.fepois()` and returns a `Fepois` fit.

    vcov : VcovTypeOptions | dict[str, str] | None, optional
        Variance estimator for inference. Options include `"iid"` (default when
        `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC),
        `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference,
        e.g. `{"CRV1": "f1"}`. `"HC2"` and `"HC3"` require no fixed effects;
        `"CRV3"` is available only for `family="poisson"`. `"NW"` and `"DK"`
        reject `weights_type="fweights"` and require `"time_id"` in
        `vcov_kwargs`; also include `"panel_id"` for Driscoll-Kraay or panel
        Newey-West, or an explicit `"lag"` for time-series Newey-West.

    vcov_kwargs : dict[str, str | int] | None, optional
        Additional keyword arguments for HAC variance estimators (`"NW"` and
        `"DK"`): `"lag"` (number of lags), `"time_id"` (period column), and
        `"panel_id"` (panel unit column). Consecutive periods are currently
        assumed to be one unit apart.

    weights : str | None, optional
        Name of the column in `data` containing observation weights. Defaults
        to `None` (equal weights). When supplied, IWLS minimizes the weighted
        deviance.

    weights_type : WeightsTypeOptions, optional
        How to interpret `weights`: `"aweights"` (default) for analytic weights
        or `"fweights"` for frequency weights (aggregated identical
        observations). See [this blog post](https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/).

    offset : str | None, optional
        Default is `None`. Formulaic expression that evaluates to one numeric
        column in `data`. The offset is added to the linear predictor with its
        coefficient fixed at 1. Only Poisson models support an offset. This is
        useful for modeling rates when exposure differs across observations, e.g.
        `offset="log(population)"`.

    ssc : Ssc | Mapping[str, Any] | None, optional
        Small-sample correction for inference, created with
        [pf.ssc()](/reference/utils.utils.ssc.qmd). If `None`, uses the
        defaults of `pf.ssc()`.

    fixef_rm : FixedRmOptions, optional
        Use `"singleton"` (default) to drop rows in singleton levels or `"none"`
        to retain them. This can affect standard errors.

    iwls_tol : float, optional
        Tolerance for IWLS convergence, by default `1e-08`.

    iwls_maxiter : int, optional
        Maximum number of iterations for IWLS convergence, by default `25`.

    collin_tol : float, optional
        Tolerance for collinearity check, by default `1e-09`.

    separation_check : list[str] | None, optional
        Separation checks run when fixed effects are present: `"fe"` and/or
        `"ir"`. Runs `["fe"]` by default (when `None`); pass an empty list to
        skip the check. `"fe"` drops fixed-effect levels where the dependent
        variable is always 0 (and, for logit and probit, always 1). `"ir"`
        (iterative rectifier) detects separation by the regressors at zero and
        applies only to Poisson; logit and probit fits warn and skip it.
        Gaussian fits and models without fixed effects skip both checks.

    solver : SolverOptions, optional
        Linear solver used inside IWLS: `"np.linalg.lstsq"`,
        `"np.linalg.solve"`, `"scipy.linalg.solve"` (default), or
        `"scipy.sparse.linalg.lsqr"`.

    demeaner : AnyDemeaner | None, optional
        Demeaner configuration (`MapDemeaner` or `LsmrDemeaner`) controlling
        the demeaner backend, tolerance, and iteration limits. Defaults to
        `LsmrDemeaner()` with backend `"within"`, `preconditioner="auto"`,
        `fixef_atol=1e-8`, `fixef_btol=1e-8`, and `fixef_maxiter=1_000`.
        See [choosing a demeaner backend](/how-to/demeaner-backends.qmd) for
        the optional Numba and PyTorch demeaner backends.

    drop_intercept : bool, optional
        Whether to drop the intercept column after the model matrix is built, by
        default `False`. Categorical regressors such as `C(f)` still omit their
        reference level. To fit a model without an intercept, write `0 +` or
        `- 1` in the formula. This option is mainly used by `did2s()`.

    copy_data : bool, optional
        Whether to copy the data before estimation, by default `True`. If `False`,
        the data is not copied, which can save memory but may lead to unintended
        changes in the input data.

    store_data : bool, optional
        Keep the estimation sample and model matrix on the fitted model
        (default `True`). When `False`, operations that need them raise
        `MissingModelDataError`, though point predictions on `newdata` still
        work when no fixed effects need to be recovered. See
        [data retention](/reference-guide/model-retention.qmd).

    lean : bool, optional
        Drop the estimation sample, large arrays, residuals, fitted values,
        and solver state after fitting (default `False`). Coefficients and
        inference remain available; operations that need dropped state raise
        `MissingModelDataError`. See
        [data retention](/reference-guide/model-retention.qmd).

    context : int | Mapping[str, Any] | None, optional
        Additional context variables to be used by formulaic during the
        creation of the model matrix. This can include custom factorization
        functions, transformations, or any other variables that need to be
        available in the formula environment. An int is a frame offset
        relative to the caller (`0` = the frame that calls `feglm()`); a
        mapping supplies the names directly.

    split : str | None, optional
        Column name for a sample split, e.g. `split="var"`: fits one model per
        distinct value of that column. Use `fsplit` to include the full sample
        as well.

    fsplit : str | None, optional
        Like `split`, but also includes the full sample as the first model.

    accelerate : bool, optional
        Whether to use `ppmlhdfe` acceleration (warm starts and adaptive
        fixed-effect tolerances) for models with fixed effects. Results agree
        with the unaccelerated fit up to convergence tolerance and converge
        faster, so we recommend keeping it set to `True`.

    Returns
    -------
    `Feglm` | `Fepois` | `FixestMulti`
        A family-specific [Feglm](/reference/estimation.models.feglm_.Feglm.qmd)
        fitted model for `"logit"`, `"probit"`, or `"gaussian"`, or
        [Fepois](/reference/estimation.models.fepois_.Fepois.qmd) for `"poisson"`.
        Multiple models or sample splits (`split`/`fsplit`) return a
        [FixestMulti](/reference/estimation.FixestMulti_.FixestMulti.qmd)
        container; use `fits.to_list()` to extract individual fits.

    Notes
    -----
    For the Poisson family, see
    [pf.fepois()](/reference/estimation.api.fepois.fepois.qmd).

    Coefficients and predictions default to the link scale. Pass
    `fit.predict(type="response")` for predictions on the response scale.
    Prediction standard errors and intervals are unsupported (`se_fit=True`
    and `interval="prediction"` raise `NotImplementedError`). See the
    [marginal effects guide](/how-to/marginaleffects.qmd) for response-scale
    effects.

    For post-estimation operations, estimator capabilities, and
    `store_data`/`lean` trade-offs, see
    [working with fitted models](/reference-guide/fitted-models.qmd),
    [model support](/reference-guide/model-support.qmd), and
    [data retention](/reference-guide/model-retention.qmd).

    Varying slopes such as `f1[X2]` and `f1[[X2]]` carry the restrictions
    listed under
    [let slopes vary by fixed-effect level](/how-to/estimation-examples.qmd#let-slopes-vary-by-fixed-effect-level).

    Examples
    --------
    Fit a logit model with fixed effects:

    ```{python}
    import numpy as np
    import pyfixest as pf

    data = pf.get_data()
    data["Y_bin"] = np.where(data["Y"] > 0, 1, 0)
    fit = pf.feglm("Y_bin ~ X1 + X2 | f1", data=data, family="logit")
    fit.tidy()
    ```

    Predict probabilities on the response scale:

    ```{python}
    fit.predict(type="response")[:5]
    ```

    Compare logit and probit models:

    ```{python}
    fit_probit = pf.feglm(
        "Y_bin ~ X1 + X2 | f1", data=data, family="probit"
    )
    pf.etable([fit, fit_probit])
    ```

    See Also
    --------
    [pf.fepois()](/reference/estimation.api.fepois.fepois.qmd) is the Poisson convenience function;
    [pf.feols()](/reference/estimation.api.feols.feols.qmd) fits linear OLS and IV models.

    References
    ----------
    - Bergé, L. (2018). Efficient estimation of maximum likelihood models with
      multiple fixed-effects: the R package FENmlm.
      [CREA Discussion Paper](https://ideas.repec.org/p/luc/wpaper/18-13.html).
    - Correia, S., Guimarães, P., & Zylkin, T. (2020). Fast Poisson estimation
      with high-dimensional fixed effects.
      [The Stata Journal, 20(1), 95-115](https://journals.sagepub.com/doi/pdf/10.1177/1536867X20909691).
    - Stammann, A. (2018). Fast and Feasible Estimation of Generalized Linear
      Models with High-Dimensional k-way Fixed Effects.
      [arXiv:1707.01815](https://arxiv.org/pdf/1707.01815).
    """
    _validate_literal_argument(family, FamilyOptions, name="family")
    if offset is not None and family != "poisson":
        raise ValueError(
            f"The `offset` argument is only supported with `family='poisson'`. "
            f"Got family={family!r}. Omit offset for this family."
        )

    if separation_check is None:
        separation_check = ["fe"]
    ssc = _resolve_ssc(ssc)
    vcov_spec = _resolve_vcov(vcov, vcov_kwargs)

    context = {} if context is None else capture_context(context)
    demeaner = _resolve_demeaner(demeaner)
    _warn_if_experimental_torch_demeaner(demeaner)

    _estimation_input_checks(
        fml=fml,
        data=data,
        vcov=vcov_spec,
        weights=weights,
        ssc=ssc,
        fixef_rm=fixef_rm,
        collin_tol=collin_tol,
        copy_data=copy_data,
        store_data=store_data,
        lean=lean,
        weights_type=weights_type,
        split=split,
        fsplit=fsplit,
        separation_check=separation_check,
    )
    if family in ("logit", "probit") and "ir" in separation_check:
        warnings.warn(
            "separation_check='ir' is not applied to logit and probit models "
            "and is ignored.",
            UserWarning,
            stacklevel=_find_stack_level(),
        )
        separation_check = [method for method in separation_check if method != "ir"]

    options = GlmEstimationOptions(
        ssc=ssc,
        drop_singletons=fixef_rm == "singleton",
        drop_intercept=drop_intercept,
        weights=weights,
        weights_type=weights_type,
        offset=offset,
        collin_tol=collin_tol,
        solver=solver,
        demeaner=demeaner,
        store_data=store_data,
        copy_data=copy_data,
        lean=lean,
        context=context,
        maxiter=iwls_maxiter,
        tol=iwls_tol,
        separation_check=separation_check,
        accelerate=accelerate,
    )
    config = EstimationConfig(
        method=_GLM_METHODS[family],
        data=data,
        formulas=tuple(Formula.parse(fml)),
        options=options,
        vcov=vcov_spec,
        split=split,
        fsplit=fsplit,
    )

    plan = plan_formulas(config)
    if plan.is_iv:
        raise NotImplementedError(
            f"feglm(family={family!r}) does not support an instrument block. "
            "Use feols() if the intended model is linear IV. "
            "See https://pyfixest.org/tutorials/instrumental-variables.html"
        )

    return run_estimation(config, plan, apply_retention=True)
