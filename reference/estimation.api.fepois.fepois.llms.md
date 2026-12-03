# pf.fepois()

Access as `pf.fepois(...)` after `import pyfixest as pf`.

``` python
pf.fepois(
    fml,
    data,
    vcov=None,
    vcov_kwargs=None,
    weights=None,
    weights_type='aweights',
    offset=None,
    ssc=None,
    fixef_rm='singleton',
    iwls_tol=1e-08,
    iwls_maxiter=25,
    collin_tol=1e-09,
    separation_check=None,
    solver='scipy.linalg.solve',
    demeaner=None,
    drop_intercept=False,
    copy_data=True,
    store_data=True,
    lean=False,
    context=None,
    split=None,
    fsplit=None,
    accelerate=True,
)
```

Estimate Poisson regression with fixed effects via the `ppmlhdfe` IWLS solver.

Use this estimation function for count dependent variables; pass `offset` to model rates.

## Quick example

Fit a count model with cluster-robust inference:

``` python
import pyfixest as pf

data = pf.get_data(model="Fepois")
fit = pf.fepois(
    "Y ~ X1 + X2 | f1 + f2", data=data, vcov={"CRV1": "f1"}
)
fit.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|) | 2.5%      | 97.5%    |
|-------------|-----------|------------|-----------|-------------|-----------|----------|
| Coefficient |           |            |           |             |           |          |
| X1          | -0.006591 | 0.035301   | -0.186711 | 0.851887    | -0.075780 | 0.062598 |
| X2          | -0.014924 | 0.010467   | -1.425778 | 0.153932    | -0.035439 | 0.005591 |

## Parameters

### Model and data

| Name | Type | Description | Default |
|----|----|----|----|
| fml | str | A two-sided formula, e.g. `"Y ~ X1 + X2 | FE1 + FE2"`. The optional part after `|` lists the fixed effects. Special syntax includes stepwise operators (`sw()`, `sw0()`, `csw()`, `csw0()`, `mvsw()`), multiple dependent variables (`sw(Y1, Y2) ~ X`), categorical interactions (`i(X1, X2)`), interacted fixed effects (`fe1:fe2`), and varying slopes (`fe1[x]`, `fe1[[x]]`). See the [formula syntax tutorial](../tutorials/formula-syntax.llms.md). | *required* |
| data | DataFrameType | A pandas or polars DataFrame containing the variables in the formula. | *required* |
| weights | str \| None | Name of the column in `data` containing observation weights. Defaults to `None` (equal weights). | `None` |
| weights_type | WeightsTypeOptions | How to interpret `weights`: `"aweights"` (default) for analytic weights or `"fweights"` for frequency weights (aggregated identical observations). See [this blog post](https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/). | `'aweights'` |
| offset | str \| None | Default is `None`. Formulaic expression that evaluates to one numeric column in `data`. The offset is added to the linear predictor with its coefficient fixed at 1. Only Poisson models support an offset. This is useful for modeling rates when exposure differs across observations, e.g. `offset="log(population)"`. | `None` |
| drop_intercept | bool | Whether to drop the intercept column after the model matrix is built, by default `False`. Categorical regressors such as `C(f)` still omit their reference level. To fit a model without an intercept, write `0 +` or `- 1` in the formula. This option is mainly used by `did2s()`. | `False` |
| context | int \| Mapping\[str, Any\] \| None | Additional context variables to be used by formulaic during the creation of the model matrix. This can include custom factorization functions, transformations, or any other variables that need to be available in the formula environment. An int is a frame offset relative to the caller (`0` = the frame that calls `fepois()`); a mapping supplies the names directly. | `None` |

### Inference

| Name | Type | Description | Default |
|----|----|----|----|
| vcov | VcovTypeOptions \| dict\[str, str\] \| None | Variance estimator for inference. Options include `"iid"` (default when `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC), `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference, e.g. `{"CRV1": "f1"}` or `{"CRV3": "f1"}`. `"HC2"` and `"HC3"` require no fixed effects; `"NW"` and `"DK"` reject `weights_type="fweights"` and require `vcov_kwargs` (`"time_id"`, plus `"panel_id"` for panel HAC). | `None` |
| vcov_kwargs | dict\[str, str \| int\] \| None | Additional keyword arguments for HAC variance estimators (`"NW"` and `"DK"`): `"lag"` (number of lags), `"time_id"` (period column), and `"panel_id"` (panel unit column). Consecutive periods are currently assumed to be one unit apart. | `None` |
| ssc | Ssc \| Mapping\[str, Any\] \| None | Small-sample correction for inference, created with [pf.ssc()](../reference/utils.utils.ssc.llms.md). If `None`, uses the defaults of `pf.ssc()`. | `None` |

### Multiple estimation

| Name | Type | Description | Default |
|----|----|----|----|
| split | str \| None | Column name for a sample split, e.g. `split="var"`: fits one model per distinct value of that column. Use `fsplit` to include the full sample as well. | `None` |
| fsplit | str \| None | Like `split`, but also includes the full sample as the first model. | `None` |

### Computation

| Name | Type | Description | Default |
|----|----|----|----|
| fixef_rm | FixedRmOptions | Use `"singleton"` (default) to drop rows in singleton levels or `"none"` to retain them. This can affect standard errors. | `'singleton'` |
| iwls_tol | float | Tolerance for IWLS convergence, by default `1e-08`. | `1e-08` |
| iwls_maxiter | int | Maximum number of iterations for IWLS convergence, by default `25`. | `25` |
| collin_tol | float | Tolerance for collinearity check, by default `1e-09`. | `1e-09` |
| separation_check | list\[str\] \| None | Separation checks run when fixed effects are present: `"fe"` (drop fixed-effect levels where the dependent variable is always 0) and/or `"ir"` (iterative rectifier, which detects separation by the regressors at zero). Runs `["fe"]` by default (when `None`); pass an empty list to skip the check. Ignored when the model has no fixed effects. | `None` |
| solver | SolverOptions | Linear solver used inside IWLS: `"np.linalg.lstsq"`, `"np.linalg.solve"`, `"scipy.linalg.solve"` (default), or `"scipy.sparse.linalg.lsqr"`. | `'scipy.linalg.solve'` |
| demeaner | AnyDemeaner \| None | Demeaner configuration (`MapDemeaner` or `LsmrDemeaner`) controlling the demeaner backend, tolerance, and iteration limits. Defaults to `LsmrDemeaner()` with backend `"within"`, `preconditioner="auto"`, `fixef_atol=1e-8`, `fixef_btol=1e-8`, and `fixef_maxiter=1_000`. See [choosing a demeaner backend](../how-to/demeaner-backends.llms.md) for the optional Numba and PyTorch demeaner backends. | `None` |
| accelerate | bool | Whether to use `ppmlhdfe` acceleration (warm starts and adaptive fixed-effect tolerances) for models with fixed effects. Results agree with the unaccelerated fit up to convergence tolerance and converge faster, so we recommend keeping it set to `True`. | `True` |

### Data and retention

| Name | Type | Description | Default |
|----|----|----|----|
| copy_data | bool | Whether to copy the data before estimation, by default `True`. If `False`, the data is not copied, which can save memory but may lead to unintended changes in the input data. | `True` |
| store_data | bool | Keep the estimation sample and model matrix on the fitted model (default `True`). When `False`, operations that need them raise `MissingModelDataError`, though point predictions on `newdata` still work when no fixed effects need to be recovered. See [data retention](../reference-guide/model-retention.llms.md). | `True` |
| lean | bool | Drop the estimation sample, large arrays, residuals, fitted values, and solver state after fitting (default `False`). Coefficients and inference remain available; operations that need dropped state raise `MissingModelDataError`. See [data retention](../reference-guide/model-retention.llms.md). | `False` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | `Fepois` \| `FixestMulti` | A [Fepois](../reference/estimation.models.fepois_.Fepois.llms.md) fitted model for a single model. Multiple models or sample splits (`split`/`fsplit`) return a [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md) container; use `fits.to_list()` to extract individual fits. |

## Notes

Prediction defaults to `type="link"` (log expected counts); pass `type="response"` for expected counts. Prediction standard errors and intervals are unsupported (`se_fit=True` and `interval="prediction"` raise `NotImplementedError`).

For post-estimation operations, estimator capabilities, and `store_data`/`lean` trade-offs, see [working with fitted models](../reference-guide/fitted-models.llms.md), [model support](../reference-guide/model-support.llms.md), and [data retention](../reference-guide/model-retention.llms.md).

Varying slopes such as `f1[X2]` and `f1[[X2]]` carry the restrictions listed under [let slopes vary by fixed-effect level](../how-to/estimation-examples.llms.md#let-slopes-vary-by-fixed-effect-level).

## Examples

Predict expected counts:

``` python
fit.predict(type="response")[:5]
```

    array([1.1983935 , 1.00268695, 1.20086025, 1.1265039 , 1.08268073])

To model rates, keep the dependent variable as a count and put log exposure in an offset whose coefficient is fixed at one:

``` python
import numpy as np

data["population"] = np.random.default_rng(123).integers(
    50_000, 500_000, size=len(data)
)
fit_rate = pf.fepois(
    "Y ~ X1 + X2 | f1 + f2", data=data, offset="log(population)"
)
fit_rate.coef()
```

    Coefficient
    X1   -0.003015
    X2   -0.018169
    Name: Estimate, dtype: float64

## See Also

[pf.feglm()](../reference/estimation.api.feglm.feglm.llms.md) supports additional GLM families; [pf.feols()](../reference/estimation.api.feols.feols.llms.md) fits linear OLS and IV models. See [choosing a demeaner backend](../how-to/demeaner-backends.llms.md) to tune fixed-effect demeaning.
