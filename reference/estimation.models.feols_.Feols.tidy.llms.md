# fit.tidy()

Access as `fit.tidy(...)`.

``` python
fit.tidy(alpha=0.05, inference_type='regular')
```

Tidy model outputs.

Return a pandas `DataFrame` with the point estimates, standard errors, t-statistics, p-values and confidence intervals.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| X1          | -0.949526 | 0.066373   | -14.305943 | 0.0         | -1.079777 | -0.819274 |
| X2          | -0.174225 | 0.017596   | -9.901590  | 0.0         | -0.208755 | -0.139695 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| alpha | float | The significance level for the confidence intervals. Defaults to 0.05, which gives a 95% confidence interval. | `0.05` |
| inference_type | regular | Type of coefficient-wise inference to report. Only `"regular"` is currently available. Defaults to `"regular"`. | `"regular"` |

## Returns

| Name | Type | Description |
|----|----|----|
| tidy_df | pd.DataFrame | A data frame indexed by `Coefficient`, with the columns `Estimate`, `Std. Error`, `t value`, `Pr(>|t|)` and the lower and upper confidence bounds (e.g. `2.5%` and `97.5%` for `alpha=0.05`). Fits estimated with `split` or `fsplit` add a `Sample` column. |

## Examples

Changing the variance estimator changes the standard errors, t-values and p-values reported by `tidy()`.

``` python
fit.vcov("hetero").tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| X1          | -0.949526 | 0.065020   | -14.603584 | 0.0         | -1.077123 | -0.821929 |
| X2          | -0.174225 | 0.018247   | -9.548359  | 0.0         | -0.210033 | -0.138418 |

## Notes

Uses the current variance estimator and refreshes `fit.coeftable` with the requested `alpha`. For simultaneous intervals or SAVI confidence sequences, use `fit.confint(inference_type=...)` instead.

## See Also

[fit.coef()](../reference/estimation.models.feols_.Feols.coef.llms.md) and [fit.se()](../reference/estimation.models.feols_.Feols.se.llms.md) extract individual columns. [fit.vcov()](../reference/estimation.models.feols_.Feols.vcov.llms.md) changes inference; [pf.etable()](../reference/report.etable.llms.md) compares fitted models.
