# pf.quantreg()

Access as `pf.quantreg(...)` after `import pyfixest as pf`.

``` python
pf.quantreg(
    fml,
    data,
    vcov='nid',
    quantile=0.5,
    method='fn',
    multi_method='cfm1',
    tol=1e-06,
    maxiter=None,
    ssc=None,
    collin_tol=1e-09,
    separation_check=None,
    drop_intercept=False,
    copy_data=True,
    store_data=True,
    lean=False,
    context=None,
    split=None,
    fsplit=None,
    seed=None,
)
```

Estimate conditional quantiles via the Portnoy and Koenker (1997) interior-point solver.

Defaults to the conditional median (`quantile=0.5`).

## Quick example

Fit a conditional median with the default `"nid"` variance estimator:

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.quantreg("Y ~ X1 + X2", data=data, quantile=0.5)
fit.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|--------------|-----------|-----------|
| Coefficient |           |            |           |              |           |           |
| Intercept   | 0.997881  | 0.172038   | 5.800355  | 8.884297e-09 | 0.660282  | 1.335480  |
| X1          | -1.070846 | 0.122024   | -8.775730 | 0.000000e+00 | -1.310299 | -0.831393 |
| X2          | -0.182325 | 0.031911   | -5.713491 | 1.461492e-08 | -0.244946 | -0.119704 |

## Parameters

### Model and data

| Name | Type | Description | Default |
|----|----|----|----|
| fml | str | A two-sided formula. Fixed-effect syntax (`|`) is not supported. | *required* |
| data | DataFrameType | A pandas or polars DataFrame containing the variables in the formula. | *required* |
| quantile | float \| list\[float\] | Quantile in `(0, 1)` to estimate, or a list of quantiles fitted jointly as a quantile regression process. Defaults to `0.5`. | `0.5` |
| drop_intercept | bool | Whether to drop the intercept column after the model matrix is built, by default `False`. Categorical regressors such as `C(f)` still omit their reference level. To fit a model without an intercept, write `0 +` or `- 1` in the formula. This option is mainly used by `did2s()`. | `False` |
| context | int \| Mapping\[str, Any\] \| None | Additional context variables to be used by formulaic during the creation of the model matrix. This can include custom factorization functions, transformations, or any other variables that need to be available in the formula environment. An int is a frame offset relative to the caller (`0` = the frame that calls `quantreg()`); a mapping supplies the names directly. | `None` |

### Inference

| Name | Type | Description | Default |
|----|----|----|----|
| vcov | VcovTypeOptions \| dict\[str, str\] \| None | Variance estimator for inference; defaults to `"nid"`. Supported options are `"iid"`, `"hetero"` (`"HC1"`, `"HC2"`, and `"HC3"` alias to `"hetero"`), `"nid"`, and one-way cluster-robust inference via a dict such as `{"CRV1": "cluster_var"}`. `"iid"`, `"hetero"`, and `"CRV1"` use a kernel-based variance estimator (Powell 1991; Parente and Santos Silva 2016), while `"nid"` uses the robust sandwich estimator of Hendricks and Koenker (1992). `"CRV3"`, multiway clustering, and HAC (`"NW"`, `"DK"`) are unsupported. Passing `None` uses `"iid"`. | `'nid'` |
| ssc | Ssc \| Mapping\[str, Any\] \| None | Small-sample correction for inference, created with [pf.ssc()](../reference/utils.utils.ssc.llms.md). If `None`, uses the defaults of `pf.ssc()`. | `None` |

### Multiple estimation

| Name | Type | Description | Default |
|----|----|----|----|
| multi_method | QuantregMultiOptions | Solver for fitting multiple quantiles in one call: `"cfm1"` (default, Algorithm 2 of Chernozhukov, Fernández-Val, and Melly 2019) or `"cfm2"` (Algorithm 3). | `'cfm1'` |
| split | str \| None | Column name for a sample split, e.g. `split="var"`: fits one model per distinct value of that column. Use `fsplit` to include the full sample as well. | `None` |
| fsplit | str \| None | Like `split`, but also includes the full sample as the first model. | `None` |

### Computation

| Name | Type | Description | Default |
|----|----|----|----|
| method | QuantregMethodOptions | Interior-point solver variant: `"fn"` (default) implements the Frisch-Newton solver of Portnoy and Koenker (1997); `"pfn"` adds preprocessing that speeds up large samples under independent observations (Chernozhukov, Fernández-Val, and Melly 2019). | `'fn'` |
| tol | float | Convergence tolerance on the duality gap. Defaults to `1e-06`. | `1e-06` |
| maxiter | int \| None | Maximum number of solver iterations. If `None` (default), set to the number of observations. | `None` |
| collin_tol | float | Tolerance for collinearity check, by default `1e-09`. | `1e-09` |
| separation_check | list\[str\] \| None | Deprecated; has no effect. Passing a value other than `None` emits a `PyfixestDeprecationWarning`. | `None` |
| seed | int \| None | Random seed used by the `"pfn"` solver (default `None`). Ignored by `"fn"`, which is deterministic. | `None` |

### Data and retention

| Name | Type | Description | Default |
|----|----|----|----|
| copy_data | bool | Whether to copy the data before estimation, by default `True`. If `False`, the data is not copied, which can save memory but may lead to unintended changes in the input data. | `True` |
| store_data | bool | Keep the estimation sample and model matrix on the fitted model (default `True`). When `False`, operations that need them raise `MissingModelDataError`, though point predictions on `newdata` still work. See [data retention](../reference-guide/model-retention.llms.md). | `True` |
| lean | bool | Drop the estimation sample, large arrays, residuals, fitted values, and solver state after fitting (default `False`). Coefficients and inference remain available; operations that need dropped state raise `MissingModelDataError`. See [data retention](../reference-guide/model-retention.llms.md). | `False` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | `Quantreg` \| `FixestMulti` | A [Quantreg](../reference/estimation.quantreg.quantreg_.Quantreg.llms.md) fitted model for a single model and quantile (including a one-element quantile list). Multiple quantiles, multiple models, or sample splits (`split`/`fsplit`) return a [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md) container; use `fits.to_list()` to extract individual fits. |

## Notes

Because `quantreg()` models conditional quantiles, `predict()` returns fitted conditional quantiles rather than conditional means.

For post-estimation operations, estimator capabilities, and `store_data`/`lean` trade-offs, see [working with fitted models](../reference-guide/fitted-models.llms.md), [model support](../reference-guide/model-support.llms.md), and [data retention](../reference-guide/model-retention.llms.md).

R’s `quantreg` and Stata’s `qreg2` do not apply small-sample corrections by default. To match their behavior, pass `ssc=pf.ssc(k_adj=False, G_adj=False)`.

## Examples

Fit several quantiles and plot their coefficients:

``` python
fits = pf.quantreg(
    "Y ~ X1 + X2", data=data, quantile=[0.1, 0.5, 0.9]
)
figure, axes = pf.qplot(fits)
```

![](estimation.api.quantreg.quantreg_files/figure-html/cell-3-output-1.png)

## See Also

[pf.qplot()](../reference/report.qplot.llms.md) plots quantile regression paths; [pf.feols()](../reference/estimation.api.feols.feols.llms.md) fits conditional means. See the [quantile regression tutorial](../tutorials/quantile-regression.llms.md) for fast fitting, inference, and visualization.
