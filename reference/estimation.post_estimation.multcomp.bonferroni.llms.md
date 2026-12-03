# pf.bonferroni()

Access as `pf.bonferroni(...)` after `import pyfixest as pf`.

``` python
pf.bonferroni(models, param)
```

Compute Bonferroni adjusted p-values for multiple testing.

Tests `param = 0` across all supplied models without resampling.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data().dropna()
fit1 = pf.feols("Y ~ X1", data=data)
fit2 = pf.feols("Y ~ X1 + X2", data=data)
pf.bonferroni([fit1, fit2], param="X1")
```

|                        | est0       | est1       |
|------------------------|------------|------------|
| Estimate               | -1.001930  | -0.995197  |
| Std. Error             | 0.084823   | 0.082194   |
| t value                | -11.811964 | -12.107957 |
| Pr(\>\|t\|)            | 0.000000   | 0.000000   |
| 2.5%                   | -1.168383  | -1.156490  |
| 97.5%                  | -0.835476  | -0.833904  |
| Bonferroni Pr(\>\|t\|) | 0.000000   | 0.000000   |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| models | Feols or FixestMulti or list | A fitted model with ordinary coefficient p-values, a list of such models, or a `FixestMulti` container. Supports OLS, IV, Poisson, other GLM, and quantile fits. | *required* |
| param | str | Coefficient name present in every model. Each hypothesis tests that coefficient against zero; the family contains one test per model. | *required* |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | Statistics as rows and models as columns `est0`, `est1`, … in input order. Includes the ordinary coefficient-table rows and an additional `Bonferroni Pr(>|t|)` row containing Bonferroni adjusted p-values. |

## Notes

Adjusted p-values equal `min(1, number_of_models * pvalue)`. Controls the family-wise error rate under arbitrary dependence between tests, provided each model’s underlying p-value is valid.

## See Also

[pf.rwolf()](../reference/estimation.post_estimation.multcomp.rwolf.llms.md) and [pf.wyoung()](../reference/estimation.post_estimation.multcomp.wyoung.llms.md) provide resampling-based multiple-testing adjustments.
