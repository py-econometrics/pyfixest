from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

from pyfixest.demeaners import MapDemeaner
from pyfixest.estimation.api.utils import (
    _estimation_input_checks,
    _resolve_ssc,
    _resolve_vcov,
    _warn_argument_without_effect,
)
from pyfixest.estimation.config import EstimationConfig, QuantileProcess
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.literals import (
    FixedRmOptions,
    QuantregMethodOptions,
    QuantregMultiOptions,
    SolverOptions,
    VcovTypeOptions,
    WeightsTypeOptions,
)
from pyfixest.estimation.internals.model_state import QuantregEstimationOptions
from pyfixest.estimation.plan_ import plan_formulas
from pyfixest.estimation.runner import run_estimation
from pyfixest.utils.dev_utils import DataFrameType
from pyfixest.utils.utils import Ssc, capture_context


def _quantreg_input_checks(
    quantile: float | list[float], tol: float, maxiter: int | None
):
    "Run custom input checks for quantreg."
    quantiles = quantile if isinstance(quantile, list) else [quantile]
    if not quantiles:
        raise ValueError(
            "quantile must include at least one value. For example, pass quantile=0.5 "
            "or quantile=[0.25, 0.5, 0.75]."
        )
    for index, value in enumerate(quantiles):
        option = f"quantile[{index}]" if isinstance(quantile, list) else "quantile"
        if not isinstance(value, float):
            error = ValueError if isinstance(quantile, list) else TypeError
            raise error(f"{option} must be a float; got {value!r}.")
        if not 0.0 < value < 1.0:
            raise ValueError(
                f"{option} must be between 0 and 1, exclusive; got {value!r}."
            )

    if not isinstance(tol, Real):
        raise TypeError(f"tol must be a real number; got {tol!r}.")
    if not 0.0 < tol < 1.0:
        raise ValueError(f"tol must be greater than 0 and less than 1; got {tol!r}.")

    if maxiter is not None:
        if isinstance(maxiter, bool) or not isinstance(maxiter, Integral):
            raise TypeError(
                f"maxiter must be a positive integer or None; got {maxiter!r}."
            )
        if maxiter <= 0:
            raise ValueError(f"maxiter must be greater than 0; got {maxiter!r}.")


def quantreg(
    fml: str,
    data: DataFrameType,
    vcov: VcovTypeOptions | dict[str, str] | None = "nid",
    quantile: float | list[float] = 0.5,
    method: QuantregMethodOptions = "fn",
    multi_method: QuantregMultiOptions = "cfm1",
    tol: float = 1e-06,
    maxiter: int | None = None,
    ssc: Ssc | Mapping[str, Any] | None = None,
    collin_tol: float = 1e-09,
    separation_check: list[str] | None = None,
    drop_intercept: bool = False,
    copy_data: bool = True,
    store_data: bool = True,
    lean: bool = False,
    context: int | Mapping[str, Any] | None = None,
    split: str | None = None,
    fsplit: str | None = None,
    seed: int | None = None,
):
    """
    Estimate conditional quantiles via the Portnoy and Koenker (1997) interior-point solver.

    Defaults to the conditional median (`quantile=0.5`).

    Parameters
    ----------
    fml : str
        A two-sided formula. Fixed-effect syntax (`|`) is not supported.

    data : DataFrameType
        A pandas or polars DataFrame containing the variables in the formula.

    vcov : VcovTypeOptions | dict[str, str] | None, optional
        Variance estimator for inference; defaults to `"nid"`. Supported
        options are `"iid"`, `"hetero"` (`"HC1"`, `"HC2"`, and `"HC3"` alias to
        `"hetero"`), `"nid"`, and one-way cluster-robust inference via a dict
        such as `{"CRV1": "cluster_var"}`. `"hetero"` follows the
        Gaussian-kernel sandwich of R's `quantreg::summary.rq(se="ker")`;
        `"iid"` and `"CRV1"` use a kernel-based variance estimator (Powell 1991;
        Parente and Santos Silva 2016), while `"nid"` uses the robust sandwich
        estimator of Hendricks and Koenker (1992). `"CRV3"`, multiway
        clustering, and HAC (`"NW"`, `"DK"`) are unsupported. Passing `None`
        uses `"iid"`.

    quantile : float | list[float], optional
        Quantile in `(0, 1)` to estimate, or a list of quantiles fitted jointly
        as a quantile regression process. Defaults to `0.5`.

    method : QuantregMethodOptions, optional
        Interior-point solver variant: `"fn"` (default) implements the
        Frisch-Newton solver of Portnoy and Koenker (1997); `"pfn"` adds
        preprocessing that speeds up large samples under independent
        observations (Chernozhukov, Fernández-Val, and Melly 2019).

    multi_method : QuantregMultiOptions, optional
        Solver for fitting multiple quantiles in one call: `"cfm1"` (default,
        Algorithm 2 of Chernozhukov, Fernández-Val, and Melly 2019) or `"cfm2"`
        (Algorithm 3).

    tol : float, optional
        Convergence tolerance on the duality gap. Defaults to `1e-06`.

    maxiter : int | None, optional
        Maximum number of solver iterations. If `None` (default), set to the
        number of observations.

    ssc : Ssc | Mapping[str, Any] | None, optional
        Small-sample correction for inference, created with
        [pf.ssc()](/reference/utils.utils.ssc.qmd). If `None`, uses the
        defaults of `pf.ssc()`.

    collin_tol : float, optional
        Tolerance for collinearity check, by default `1e-09`.

    separation_check : list[str] | None, optional
        Deprecated; has no effect. Passing a value other than `None` emits a
        `PyfixestDeprecationWarning`.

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
        work. See [data retention](/reference-guide/model-retention.qmd).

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
        relative to the caller (`0` = the frame that calls `quantreg()`); a
        mapping supplies the names directly.

    split : str | None, optional
        Column name for a sample split, e.g. `split="var"`: fits one model per
        distinct value of that column. Use `fsplit` to include the full sample
        as well.

    fsplit : str | None, optional
        Like `split`, but also includes the full sample as the first model.

    seed : int | None, optional
        Random seed used by the `"pfn"` solver (default `None`). Ignored by
        `"fn"`, which is deterministic.

    Returns
    -------
    `Quantreg` | `FixestMulti`
        A [Quantreg](/reference/estimation.quantreg.quantreg_.Quantreg.qmd)
        fitted model for a single model and quantile (including a one-element
        quantile list). Multiple quantiles, multiple models, or sample splits
        (`split`/`fsplit`) return a
        [FixestMulti](/reference/estimation.FixestMulti_.FixestMulti.qmd)
        container; use `fits.to_list()` to extract individual fits.

    Notes
    -----
    Because `quantreg()` models conditional quantiles, `predict()` returns
    fitted conditional quantiles rather than conditional means.

    For post-estimation operations, estimator capabilities, and
    `store_data`/`lean` trade-offs, see
    [working with fitted models](/reference-guide/fitted-models.qmd),
    [model support](/reference-guide/model-support.qmd), and
    [data retention](/reference-guide/model-retention.qmd).

    R's `quantreg` and Stata's `qreg2` do not apply small-sample corrections by
    default. To match their behavior, pass
    `ssc=pf.ssc(k_adj=False, G_adj=False)`.

    Examples
    --------
    Fit a conditional median with the default `"nid"` variance estimator:

    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    fit = pf.quantreg("Y ~ X1 + X2", data=data, quantile=0.5)
    fit.tidy()
    ```

    Fit several quantiles and plot their coefficients:

    ```{python}
    fits = pf.quantreg(
        "Y ~ X1 + X2", data=data, quantile=[0.1, 0.5, 0.9]
    )
    figure, axes = pf.qplot(fits)
    ```

    See Also
    --------
    [pf.qplot()](/reference/report.qplot.qmd) plots quantile regression paths;
    [pf.feols()](/reference/estimation.api.feols.feols.qmd) fits conditional means.
    See the [quantile regression tutorial](/tutorials/quantile-regression.qmd)
    for fast fitting, inference, and visualization.
    """
    weights = None
    weights_type: WeightsTypeOptions = "aweights"
    solver: SolverOptions = "np.linalg.solve"
    # fixed effects are rejected for quantile regression; use the feols default
    fixef_rm: FixedRmOptions = "singleton"

    ssc = _resolve_ssc(ssc)

    context = {} if context is None else capture_context(context)

    if isinstance(vcov, str) and vcov in ["HC1", "HC2", "HC3"]:
        vcov = "hetero"
    vcov_spec = _resolve_vcov(vcov, None)

    _quantreg_input_checks(quantile, tol, maxiter)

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
        reps=None,
        seed=None,
        split=split,
        fsplit=fsplit,
        separation_check=separation_check,
    )
    if separation_check is not None:
        _warn_argument_without_effect(function="quantreg", argument="separation_check")

    options = QuantregEstimationOptions(
        ssc=ssc,
        drop_singletons=fixef_rm == "singleton",
        drop_intercept=drop_intercept,
        weights=weights,
        weights_type=weights_type,
        offset=None,
        collin_tol=collin_tol,
        solver=solver,
        demeaner=MapDemeaner(),
        store_data=store_data,
        copy_data=copy_data,
        lean=lean,
        context=context,
        # a quantile process carries its first quantile; each child fit
        # gets its own via `dataclasses.replace`
        quantile=quantile[0] if isinstance(quantile, list) else quantile,
        method=method,
        quantile_tol=tol,
        quantile_maxiter=maxiter,
        seed=seed,
    )
    config = EstimationConfig(
        method="quantreg",
        data=data,
        formulas=tuple(Formula.parse(fml)),
        options=options,
        vcov=vcov_spec,
        split=split,
        fsplit=fsplit,
        quantile_process=QuantileProcess(quantiles=quantile, multi_method=multi_method)
        if isinstance(quantile, list)
        else None,
    )

    plan = plan_formulas(config)
    if plan.is_iv:
        raise NotImplementedError(
            "quantreg() does not support an instrument block. Use feols() if the "
            "intended model is linear IV. See https://pyfixest.org/tutorials/quantile-regression.html"
        )

    return run_estimation(config, plan, apply_retention=True)
