# pf.feols()

Access as `pf.feols(...)` after `import pyfixest as pf`.

``` python
pf.feols(
    fml,
    data,
    vcov=None,
    vcov_kwargs=None,
    weights=None,
    ssc=None,
    fixef_rm='singleton',
    collin_tol=1e-09,
    drop_intercept=False,
    copy_data=True,
    store_data=True,
    lean=False,
    weights_type='aweights',
    solver='scipy.linalg.solve',
    demeaner=None,
    use_compression=False,
    reps=100,
    context=None,
    seed=None,
    split=None,
    fsplit=None,
)
```

Estimate linear OLS or 2SLS models with high-dimensional fixed effects.

Put fixed effects after `|` and an IV/2SLS instrument block inside `[endogenous ~ instruments]`.

## Quick example

Fit a model and inspect its coefficient table:

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2 | f1 + f2", data=data)
fit.tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| X1          | -0.924046 | 0.056060   | -16.483063 | 0.0         | -1.034065 | -0.814028 |
| X2          | -0.174107 | 0.014859   | -11.717062 | 0.0         | -0.203269 | -0.144946 |

## Parameters

### Model and data

| Name | Type | Description | Default |
|----|----|----|----|
| fml | str | A model formula. The part before `|` holds the dependent variable and regressors; an optional part after `|` lists the fixed effects, e.g. `"Y ~ X1 + X2 | FE1 + FE2"`. Write instrumental variables in brackets on the right-hand side, e.g. `"Y ~ X2 + [X1 ~ Z1] | FE1 + FE2"`, where `X1` is the endogenous regressor and `Z1` is the instrument. Special syntax includes stepwise operators (`sw()`, `sw0()`, `csw()`, `csw0()`, `mvsw()`), multiple dependent variables (`sw(Y1, Y2) ~ X1`), categorical interactions (`i(X1, X2)`), interacted fixed effects (`fe1:fe2`), and varying slopes (`FE1[Z]` for slopes plus level intercepts; `FE1[[Z]]` for slopes only). See the [formula syntax tutorial](../tutorials/formula-syntax.llms.md). | *required* |
| data | DataFrameType | A pandas or polars DataFrame containing the variables in the formula. | *required* |
| weights | str \| None | Name of the column in `data` containing observation weights. Defaults to `None` (equal weights). | `None` |
| drop_intercept | bool | Whether to drop the intercept column after the model matrix is built, by default `False`. Categorical regressors such as `C(f)` still omit their reference level. To fit a model without an intercept, write `0 +` or `- 1` in the formula. This option is mainly used by `did2s()`. | `False` |
| weights_type | WeightsTypeOptions | How to interpret `weights`: `"aweights"` (default) for analytic weights or `"fweights"` for frequency weights (aggregated identical observations). See [this blog post](https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/). | `'aweights'` |
| context | int \| Mapping\[str, Any\] \| None | Additional context variables to be used by formulaic during the creation of the model matrix. This can include custom factorization functions, transformations, or any other variables that need to be available in the formula environment. An int is a frame offset relative to the caller (`0` = the frame that calls `feols()`, so all names visible there are available); a mapping supplies the names directly. | `None` |

### Inference

| Name | Type | Description | Default |
|----|----|----|----|
| vcov | VcovTypeOptions \| dict\[str, str\] \| None | Variance estimator for inference. Options include `"iid"` (default when `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC), `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference, e.g. `{"CRV1": "f1"}` or `{"CRV3": "f1"}`. For multiway clustering, join cluster variables with `+`, e.g. `{"CRV1": "f1 + f2"}`. `"HC2"` and `"HC3"` require no fixed effects and no instruments; `"CRV3"` is unavailable for IV fits and varying slopes; `"NW"` and `"DK"` reject `weights_type="fweights"` and require `vcov_kwargs` (`"time_id"`, plus `"panel_id"` for panel HAC). `"nid"` is supported only by `quantreg()`. | `None` |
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
| collin_tol | float | Tolerance for collinearity check, by default `1e-09`. | `1e-09` |
| solver | SolverOptions | Linear solver: `"np.linalg.lstsq"`, `"np.linalg.solve"`, `"scipy.linalg.solve"` (default), or `"scipy.sparse.linalg.lsqr"`. | `'scipy.linalg.solve'` |
| demeaner | AnyDemeaner \| None | Demeaner configuration (`MapDemeaner` or `LsmrDemeaner`) controlling the demeaner backend, tolerance, and iteration limits. Defaults to `LsmrDemeaner()` with backend `"within"`, `preconditioner="auto"`, `fixef_atol=1e-8`, `fixef_btol=1e-8`, and `fixef_maxiter=1_000`. See [choosing a demeaner backend](../how-to/demeaner-backends.llms.md) for the optional Numba and PyTorch demeaner backends. | `None` |
| seed | int \| None | Deprecated; has no effect. Passing a value other than `None` emits a `PyfixestDeprecationWarning`. | `None` |

### Data and retention

| Name | Type | Description | Default |
|----|----|----|----|
| copy_data | bool | Whether to copy the data before estimation, by default `True`. If `False`, the data is not copied, which can save memory but may lead to unintended changes in the input data. | `True` |
| store_data | bool | Keep the estimation sample and model matrix on the fitted model (default `True`). When `False`, operations that need them raise `MissingModelDataError`, though point predictions on `newdata` still work when no fixed effects need to be recovered. See [data retention](../reference-guide/model-retention.llms.md). | `True` |
| lean | bool | Drop the estimation sample, large arrays, residuals, fitted values, and solver state after fitting (default `False`). Coefficients and inference remain available; operations that need dropped state raise `MissingModelDataError`. See [data retention](../reference-guide/model-retention.llms.md). | `False` |

### Compatibility options

| Name | Type | Description | Default |
|----|----|----|----|
| use_compression | bool | Deprecated and no longer supported. Passing `use_compression=True` raises a `NotImplementedError`. For out-of-memory regression on large datasets, consider using the [duckreg](https://github.com/py-econometrics/duckreg) package instead. | `False` |
| reps | int | Deprecated; has no effect. Passing a value other than 100 emits a `PyfixestDeprecationWarning`. | `100` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | `Feols` \| `Feiv` \| `FixestMulti` | A [Feols](../reference/estimation.models.feols_.Feols.llms.md) fitted model for a single OLS model, or [Feiv](../reference/estimation.models.feiv_.Feiv.llms.md) for IV/2SLS. Multiple models or sample splits (`split`/`fsplit`) return a [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md) container; use `fits.to_list()` or `fits.fetch_model(0)` to extract individual fits. |

## Notes

For post-estimation operations, estimator capabilities, and `store_data`/`lean` trade-offs, see [working with fitted models](../reference-guide/fitted-models.llms.md), [model support](../reference-guide/model-support.llms.md), and [data retention](../reference-guide/model-retention.llms.md).

Varying slopes such as `f1[X2]` and `f1[[X2]]` carry the restrictions listed under [let slopes vary by fixed-effect level](../how-to/estimation-examples.llms.md#let-slopes-vary-by-fixed-effect-level).

## Examples

Cluster standard errors by a column of `data`:

``` python
fit_cluster = pf.feols(
    "Y ~ X1 + X2 | f1 + f2", data=data, vcov={"CRV1": "f1"}
)
fit_cluster.confint()
```

|     | 2.5%      | 97.5%     |
|-----|-----------|-----------|
| X1  | -1.050593 | -0.797499 |
| X2  | -0.204446 | -0.143769 |

Use an instrument block for IV/2SLS:

``` python
fit_iv = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1 + f2", data=data)
fit_iv.coef()
```

    Coefficient
    X2   -0.174351
    X1   -1.050097
    Name: Estimate, dtype: float64

Use stepwise syntax for several fits:

``` python
fits = pf.feols("Y ~ sw(X1, X2) | f1", data=data)
pf.etable(fits)
```

[TABLE]

## See Also

[pf.fepois()](../reference/estimation.api.fepois.fepois.llms.md) fits Poisson models; [pf.feglm()](../reference/estimation.api.feglm.feglm.llms.md) fits GLMs; [pf.quantreg()](../reference/estimation.api.quantreg.quantreg.llms.md) fits conditional quantiles. See [formula syntax](../tutorials/formula-syntax.llms.md) for multiple models and interactions, and [estimation examples](../how-to/estimation-examples.llms.md) for custom transforms, prediction, and post-estimation workflows.
