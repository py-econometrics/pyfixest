from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pyfixest.demeaners import AnyDemeaner
from pyfixest.estimation.api.feglm import feglm
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.internals.literals import (
    FixedRmOptions,
    SolverOptions,
    VcovTypeOptions,
    WeightsTypeOptions,
)
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.utils.dev_utils import DataFrameType
from pyfixest.utils.utils import Ssc, capture_context


def fepois(
    fml: str,
    data: DataFrameType,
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
    Estimate Poisson regression with fixed effects via the `ppmlhdfe` IWLS solver.

    Use this estimation function for count dependent variables; pass `offset`
    to model rates.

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

    vcov : VcovTypeOptions | dict[str, str] | None, optional
        Variance estimator for inference. Options include `"iid"` (default when
        `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC),
        `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference,
        e.g. `{"CRV1": "f1"}` or `{"CRV3": "f1"}`. `"HC2"` and `"HC3"` require
        no fixed effects. `"NW"` and `"DK"` reject `weights_type="fweights"`
        and require `"time_id"` in `vcov_kwargs`; also include `"panel_id"` for
        Driscoll-Kraay or panel Newey-West, or an explicit `"lag"` for
        time-series Newey-West.

    vcov_kwargs : dict[str, str | int] | None, optional
        Additional keyword arguments for HAC variance estimators (`"NW"` and
        `"DK"`): `"lag"` (number of lags), `"time_id"` (period column), and
        `"panel_id"` (panel unit column). Consecutive periods are currently
        assumed to be one unit apart.

    weights : str | None, optional
        Name of the column in `data` containing observation weights. Defaults
        to `None` (equal weights).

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
        Separation checks run when fixed effects are present: `"fe"` (drop
        fixed-effect levels where the dependent variable is always 0) and/or
        `"ir"` (iterative rectifier, which detects separation by the regressors
        at zero). Runs `["fe"]` by default (when `None`); pass an empty list
        to skip the check. Ignored when the model has no fixed effects.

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
        relative to the caller (`0` = the frame that calls `fepois()`); a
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
    `Fepois` | `FixestMulti`
        A [Fepois](/reference/estimation.models.fepois_.Fepois.qmd) fitted
        model for a single model. Multiple models or sample splits
        (`split`/`fsplit`) return a
        [FixestMulti](/reference/estimation.FixestMulti_.FixestMulti.qmd)
        container; use `fits.to_list()` to extract individual fits.

    Notes
    -----
    Prediction defaults to `type="link"` (log expected counts); pass
    `type="response"` for expected counts. Prediction standard errors and
    intervals are unsupported (`se_fit=True` and `interval="prediction"`
    raise `NotImplementedError`).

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
    Fit a count model with cluster-robust inference:

    ```{python}
    import pyfixest as pf

    data = pf.get_data(model="Fepois")
    fit = pf.fepois(
        "Y ~ X1 + X2 | f1 + f2", data=data, vcov={"CRV1": "f1"}
    )
    fit.tidy()
    ```

    Predict expected counts:

    ```{python}
    fit.predict(type="response")[:5]
    ```

    To model rates, keep the dependent variable as a count and put log
    exposure in an offset whose coefficient is fixed at one:

    ```{python}
    import numpy as np

    data["population"] = np.random.default_rng(123).integers(
        50_000, 500_000, size=len(data)
    )
    fit_rate = pf.fepois(
        "Y ~ X1 + X2 | f1 + f2", data=data, offset="log(population)"
    )
    fit_rate.coef()
    ```

    See Also
    --------
    [pf.feglm()](/reference/estimation.api.feglm.feglm.qmd) supports additional GLM families;
    [pf.feols()](/reference/estimation.api.feols.feols.qmd) fits linear OLS and IV models.
    See [choosing a demeaner backend](/how-to/demeaner-backends.qmd) to tune fixed-effect demeaning.
    """
    # Thin wrapper: fepois is exactly feglm(family="poisson"). Capture the
    # context here, as an integer frame offset passed on to feglm would resolve
    # relative to this frame rather than the user's.
    context = {} if context is None else capture_context(context)
    return feglm(
        fml=fml,
        data=data,
        family="poisson",
        vcov=vcov,
        vcov_kwargs=vcov_kwargs,
        weights=weights,
        weights_type=weights_type,
        offset=offset,
        ssc=ssc,
        fixef_rm=fixef_rm,
        iwls_tol=iwls_tol,
        iwls_maxiter=iwls_maxiter,
        collin_tol=collin_tol,
        separation_check=separation_check,
        solver=solver,
        demeaner=demeaner,
        drop_intercept=drop_intercept,
        copy_data=copy_data,
        store_data=store_data,
        lean=lean,
        context=context,
        split=split,
        fsplit=fsplit,
        accelerate=accelerate,
    )
