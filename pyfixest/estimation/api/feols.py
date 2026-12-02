from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pyfixest.demeaners import AnyDemeaner
from pyfixest.estimation.api.utils import (
    _estimation_input_checks,
    _resolve_ssc,
    _resolve_vcov,
    _warn_argument_without_effect,
)
from pyfixest.estimation.config import EstimationConfig
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demeaner_options import (
    _resolve_demeaner,
    _warn_if_experimental_torch_demeaner,
)
from pyfixest.estimation.internals.literals import (
    FixedRmOptions,
    SolverOptions,
    VcovTypeOptions,
    WeightsTypeOptions,
)
from pyfixest.estimation.internals.model_state import EstimationOptions
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.plan_ import plan_formulas
from pyfixest.estimation.runner import run_estimation
from pyfixest.utils.dev_utils import DataFrameType
from pyfixest.utils.utils import Ssc, capture_context


def feols(
    fml: str,
    data: DataFrameType,
    vcov: VcovTypeOptions | dict[str, str] | None = None,
    vcov_kwargs: dict[str, str | int] | None = None,
    weights: str | None = None,
    ssc: Ssc | Mapping[str, Any] | None = None,
    fixef_rm: FixedRmOptions = "singleton",
    collin_tol: float = 1e-09,
    drop_intercept: bool = False,
    copy_data: bool = True,
    store_data: bool = True,
    lean: bool = False,
    weights_type: WeightsTypeOptions = "aweights",
    solver: SolverOptions = "scipy.linalg.solve",
    demeaner: AnyDemeaner | None = None,
    use_compression: bool = False,
    reps: int = 100,
    context: int | Mapping[str, Any] | None = None,
    seed: int | None = None,
    split: str | None = None,
    fsplit: str | None = None,
) -> Feols | FixestMulti:
    """
    Estimate linear OLS or 2SLS models with high-dimensional fixed effects.

    Put fixed effects after `|` and an IV/2SLS instrument block inside
    `[endogenous ~ instruments]`.

    Parameters
    ----------
    fml : str
        A model formula. The part before `|` holds the dependent variable and
        regressors; an optional part after `|` lists the fixed effects, e.g.
        `"Y ~ X1 + X2 | FE1 + FE2"`. Write instrumental variables in brackets
        on the right-hand side, e.g. `"Y ~ X2 + [X1 ~ Z1] | FE1 + FE2"`,
        where `X1` is the endogenous regressor and `Z1` is the instrument.
        Special syntax includes stepwise operators (`sw()`, `sw0()`, `csw()`,
        `csw0()`, `mvsw()`), multiple dependent variables (`sw(Y1, Y2) ~ X1`),
        categorical interactions (`i(X1, X2)`), interacted fixed effects
        (`fe1:fe2`), and varying slopes (`FE1[Z]` for slopes plus level
        intercepts; `FE1[[Z]]` for slopes only). See the
        [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    data : DataFrameType
        A pandas or polars DataFrame containing the variables in the formula.

    vcov : VcovTypeOptions | dict[str, str] | None, optional
        Variance estimator for inference. Options include `"iid"` (default when
        `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC),
        `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference,
        e.g. `{"CRV1": "f1"}` or `{"CRV3": "f1"}`. For multiway clustering,
        join cluster variables with `+`, e.g. `{"CRV1": "f1 + f2"}`.
        `"HC2"` and `"HC3"` require no fixed effects and no instruments;
        `"CRV3"` is unavailable for IV fits and varying slopes; `"NW"` and
        `"DK"` reject `weights_type="fweights"` and require `vcov_kwargs`
        (`"time_id"`, plus `"panel_id"` for panel HAC). `"nid"` is supported
        only by `quantreg()`.

    vcov_kwargs : dict[str, str | int] | None, optional
        Additional keyword arguments for HAC variance estimators (`"NW"` and
        `"DK"`): `"lag"` (number of lags), `"time_id"` (period column), and
        `"panel_id"` (panel unit column). Consecutive periods are currently
        assumed to be one unit apart.

    weights : str | None, optional
        Name of the column in `data` containing observation weights. Defaults
        to `None` (equal weights).

    ssc : Ssc | Mapping[str, Any] | None, optional
        Small-sample correction for inference, created with
        [pf.ssc()](/reference/utils.utils.ssc.qmd). If `None`, uses the
        defaults of `pf.ssc()`.

    fixef_rm : FixedRmOptions, optional
        Use `"singleton"` (default) to drop rows in singleton levels or `"none"`
        to retain them. This can affect standard errors.

    collin_tol : float, optional
        Tolerance for collinearity check, by default `1e-09`.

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

    weights_type : WeightsTypeOptions, optional
        How to interpret `weights`: `"aweights"` (default) for analytic weights
        or `"fweights"` for frequency weights (aggregated identical
        observations). See [this blog post](https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/).

    solver : SolverOptions, optional
        Linear solver: `"np.linalg.lstsq"`, `"np.linalg.solve"`,
        `"scipy.linalg.solve"` (default), or `"scipy.sparse.linalg.lsqr"`.

    demeaner : AnyDemeaner | None, optional
        Demeaner configuration (`MapDemeaner` or `LsmrDemeaner`) controlling
        the demeaner backend, tolerance, and iteration limits. Defaults to
        `LsmrDemeaner()` with backend `"within"`, `preconditioner="auto"`,
        `fixef_atol=1e-8`, `fixef_btol=1e-8`, and `fixef_maxiter=1_000`.
        See [choosing a demeaner backend](/how-to/demeaner-backends.qmd) for
        the optional Numba and PyTorch demeaner backends.

    use_compression : bool, optional
        Deprecated and no longer supported. Passing `use_compression=True`
        raises a `NotImplementedError`. For out-of-memory regression on large
        datasets, consider using the
        [duckreg](https://github.com/py-econometrics/duckreg) package instead.

    reps : int, optional
        Deprecated; has no effect. Passing a value other than 100 emits a
        `PyfixestDeprecationWarning`.

    context : int | Mapping[str, Any] | None, optional
        Additional context variables to be used by formulaic during the
        creation of the model matrix. This can include custom factorization
        functions, transformations, or any other variables that need to be
        available in the formula environment. An int is a frame offset
        relative to the caller (`0` = the frame that calls `feols()`, so
        all names visible there are available); a mapping supplies the names
        directly.

    seed : int | None, optional
        Deprecated; has no effect. Passing a value other than `None` emits a
        `PyfixestDeprecationWarning`.

    split : str | None, optional
        Column name for a sample split, e.g. `split="var"`: fits one model per
        distinct value of that column. Use `fsplit` to include the full sample
        as well.

    fsplit : str | None, optional
        Like `split`, but also includes the full sample as the first model.

    Returns
    -------
    `Feols` | `Feiv` | `FixestMulti`
        A [Feols](/reference/estimation.models.feols_.Feols.qmd) fitted model
        for a single OLS model, or
        [Feiv](/reference/estimation.models.feiv_.Feiv.qmd) for IV/2SLS.
        Multiple models or sample splits (`split`/`fsplit`) return a
        [FixestMulti](/reference/estimation.FixestMulti_.FixestMulti.qmd)
        container; use `fits.to_list()` or `fits.fetch_model(0)` to extract
        individual fits.

    Notes
    -----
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
    Fit a model and inspect its coefficient table:

    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    fit = pf.feols("Y ~ X1 + X2 | f1 + f2", data=data)
    fit.tidy()
    ```

    Cluster standard errors by a column of `data`:

    ```{python}
    fit_cluster = pf.feols(
        "Y ~ X1 + X2 | f1 + f2", data=data, vcov={"CRV1": "f1"}
    )
    fit_cluster.confint()
    ```

    Use an instrument block for IV/2SLS:

    ```{python}
    fit_iv = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1 + f2", data=data)
    fit_iv.coef()
    ```

    Use stepwise syntax for several fits:

    ```{python}
    fits = pf.feols("Y ~ sw(X1, X2) | f1", data=data)
    pf.etable(fits)
    ```

    See Also
    --------
    [pf.fepois()](/reference/estimation.api.fepois.fepois.qmd) fits Poisson models;
    [pf.feglm()](/reference/estimation.api.feglm.feglm.qmd) fits GLMs;
    [pf.quantreg()](/reference/estimation.api.quantreg.quantreg.qmd) fits conditional quantiles.
    See [formula syntax](/tutorials/formula-syntax.qmd) for multiple models and interactions,
    and [estimation examples](/how-to/estimation-examples.qmd) for custom transforms,
    prediction, and post-estimation workflows.
    """
    ssc = _resolve_ssc(ssc)
    vcov_spec = _resolve_vcov(vcov, vcov_kwargs)
    context = {} if context is None else capture_context(context)
    demeaner = _resolve_demeaner(demeaner)
    _warn_if_experimental_torch_demeaner(demeaner)

    if not isinstance(use_compression, bool):
        raise TypeError("The function argument `use_compression` must be of type bool.")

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
        reps=reps,
        seed=seed,
        split=split,
        fsplit=fsplit,
    )

    if use_compression:
        raise NotImplementedError(
            "The `use_compression` argument is deprecated and no longer supported. "
            "The compressed regression and Mundlak implementation has been removed. "
            "For out-of-memory regression on large datasets, consider using the "
            "`duckreg` package (https://github.com/py-econometrics/duckreg) instead."
        )
    if reps != 100:
        _warn_argument_without_effect(function="feols", argument="reps")
    if seed is not None:
        _warn_argument_without_effect(function="feols", argument="seed")

    options = EstimationOptions(
        ssc=ssc,
        drop_singletons=fixef_rm == "singleton",
        drop_intercept=drop_intercept,
        weights=weights,
        weights_type=weights_type,
        offset=None,
        collin_tol=collin_tol,
        solver=solver,
        demeaner=demeaner,
        store_data=store_data,
        copy_data=copy_data,
        lean=lean,
        context=context,
    )
    config = EstimationConfig(
        method="feols",
        data=data,
        formulas=tuple(Formula.parse(fml)),
        options=options,
        vcov=vcov_spec,
        split=split,
        fsplit=fsplit,
    )

    plan = plan_formulas(config)
    return run_estimation(config, plan, apply_retention=True)
