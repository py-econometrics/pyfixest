# pf.feglm()

Access as `pf.feglm(...)` after `import pyfixest as pf`.

``` python
pf.feglm(
    fml,
    data,
    family,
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

Estimate generalized linear models with fixed effects.

Supports `"logit"`, `"probit"`, and `"gaussian"` (returning [Feglm](../reference/estimation.models.feglm_.Feglm.llms.md) subclasses) as well as `"poisson"` (returning [Fepois](../reference/estimation.models.fepois_.Fepois.llms.md)).

## Quick example

Fit a logit model with fixed effects:

``` python
import numpy as np
import pyfixest as pf

data = pf.get_data()
data["Y_bin"] = np.where(data["Y"] > 0, 1, 0)
fit = pf.feglm("Y_bin ~ X1 + X2 | f1", data=data, family="logit")
fit.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|--------------|-----------|-----------|
| Coefficient |           |            |           |              |           |           |
| X1          | -1.016344 | 0.109325   | -9.296552 | 0.000000e+00 | -1.230617 | -0.802071 |
| X2          | -0.165899 | 0.028450   | -5.831291 | 5.500026e-09 | -0.221660 | -0.110139 |

## Parameters

### Model and data

| Name | Type | Description | Default |
|----|----|----|----|
| fml | str | A two-sided formula, e.g. `"Y ~ X1 + X2 | FE1 + FE2"`. The optional part after `|` lists the fixed effects. Special syntax includes stepwise operators (`sw()`, `sw0()`, `csw()`, `csw0()`, `mvsw()`), multiple dependent variables (`sw(Y1, Y2) ~ X`), categorical interactions (`i(X1, X2)`), interacted fixed effects (`fe1:fe2`), and varying slopes (`fe1[x]`, `fe1[[x]]`). See the [formula syntax tutorial](../tutorials/formula-syntax.llms.md). | *required* |
| data | DataFrameType | A pandas or polars DataFrame containing the variables in the formula. | *required* |
| family | FamilyOptions | GLM family: `"gaussian"`, `"logit"`, `"probit"`, or `"poisson"`. Passing `"poisson"` matches `pf.fepois()` and returns a `Fepois` fit. | *required* |
| weights | str \| None | Name of the column in `data` containing observation weights. Defaults to `None` (equal weights). When supplied, IWLS minimizes the weighted deviance. | `None` |
| weights_type | WeightsTypeOptions | How to interpret `weights`: `"aweights"` (default) for analytic weights or `"fweights"` for frequency weights (aggregated identical observations). See [this blog post](https://notstatschat.rbind.io/2020/08/04/weights-in-statistics/). | `'aweights'` |
| offset | str \| None | Default is `None`. Formulaic expression that evaluates to one numeric column in `data`. The offset is added to the linear predictor with its coefficient fixed at 1. Only Poisson models support an offset. This is useful for modeling rates when exposure differs across observations, e.g. `offset="log(population)"`. | `None` |
| drop_intercept | bool | Whether to drop the intercept column after the model matrix is built, by default `False`. Categorical regressors such as `C(f)` still omit their reference level. To fit a model without an intercept, write `0 +` or `- 1` in the formula. This option is mainly used by `did2s()`. | `False` |
| context | int \| Mapping\[str, Any\] \| None | Additional context variables to be used by formulaic during the creation of the model matrix. This can include custom factorization functions, transformations, or any other variables that need to be available in the formula environment. An int is a frame offset relative to the caller (`0` = the frame that calls `feglm()`); a mapping supplies the names directly. | `None` |

### Inference

| Name | Type | Description | Default |
|----|----|----|----|
| vcov | VcovTypeOptions \| dict\[str, str\] \| None | Variance estimator for inference. Options include `"iid"` (default when `None`), `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West HAC), `"DK"` (Driscoll-Kraay HAC), or a dict for cluster-robust inference, e.g. `{"CRV1": "f1"}`. `"HC2"` and `"HC3"` require no fixed effects; `"CRV3"` is available only for `family="poisson"`; `"NW"` and `"DK"` reject `weights_type="fweights"` and require `vcov_kwargs` (`"time_id"`, plus `"panel_id"` for panel HAC). | `None` |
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
| separation_check | list\[str\] \| None | Separation checks run when fixed effects are present: `"fe"` and/or `"ir"`. Runs `["fe"]` by default (when `None`); pass an empty list to skip the check. `"fe"` drops fixed-effect levels where the dependent variable is always 0 (and, for logit and probit, always 1). `"ir"` (iterative rectifier) detects separation by the regressors at zero and applies only to Poisson; logit and probit fits warn and skip it. Gaussian fits and models without fixed effects skip both checks. | `None` |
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
|  | `Feglm` \| `Fepois` \| `FixestMulti` | A family-specific [Feglm](../reference/estimation.models.feglm_.Feglm.llms.md) fitted model for `"logit"`, `"probit"`, or `"gaussian"`, or [Fepois](../reference/estimation.models.fepois_.Fepois.llms.md) for `"poisson"`. Multiple models or sample splits (`split`/`fsplit`) return a [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md) container; use `fits.to_list()` to extract individual fits. |

## Notes

For the Poisson family, see [pf.fepois()](../reference/estimation.api.fepois.fepois.llms.md).

Coefficients and predictions default to the link scale. Pass `fit.predict(type="response")` for predictions on the response scale. Prediction standard errors and intervals are unsupported (`se_fit=True` and `interval="prediction"` raise `NotImplementedError`). See the [marginal effects guide](../how-to/marginaleffects.llms.md) for response-scale effects.

For post-estimation operations, estimator capabilities, and `store_data`/`lean` trade-offs, see [working with fitted models](../reference-guide/fitted-models.llms.md), [model support](../reference-guide/model-support.llms.md), and [data retention](../reference-guide/model-retention.llms.md).

Varying slopes such as `f1[X2]` and `f1[[X2]]` carry the restrictions listed under [let slopes vary by fixed-effect level](../how-to/estimation-examples.llms.md#let-slopes-vary-by-fixed-effect-level).

## Examples

Predict probabilities on the response scale:

``` python
fit.predict(type="response")[:5]
```

    array([0.81723087, 0.88176707, 0.4080184 , 0.47891132, 0.13967101])

Compare logit and probit models:

``` python
fit_probit = pf.feglm(
    "Y_bin ~ X1 + X2 | f1", data=data, family="probit"
)
pf.etable([fit, fit_probit])
```

[TABLE]

## See Also

[pf.fepois()](../reference/estimation.api.fepois.fepois.llms.md) is the Poisson convenience function; [pf.feols()](../reference/estimation.api.feols.feols.llms.md) fits linear OLS and IV models.

## References

- Bergé, L. (2018). Efficient estimation of maximum likelihood models with multiple fixed-effects: the R package FENmlm. [CREA Discussion Paper](https://ideas.repec.org/p/luc/wpaper/18-13.html).
- Correia, S., Guimaraes, P., & Zylkin, T. (2019). ppmlhdfe: Fast Poisson Estimation with High-Dimensional Fixed Effects. [The Stata Journal](https://journals.sagepub.com/doi/pdf/10.1177/1536867X20909691).
- Stammann, A. (2018). Fast and Feasible Estimation of Generalized Linear Models with High-Dimensional k-way Fixed Effects. [arXiv:1707.01815](https://arxiv.org/pdf/1707.01815).
