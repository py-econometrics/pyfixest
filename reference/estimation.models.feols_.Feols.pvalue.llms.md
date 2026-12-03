# fit.pvalue()

Access as `fit.pvalue(...)`.

``` python
fit.pvalue()
```

Coefficient p-values as a pandas `Series`.

Returns the `Pr(>|t|)` column of `tidy()`, for the two-sided null that a coefficient is zero.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.pvalue()
```

    Coefficient
    X1    0.0
    X2    0.0
    Name: Pr(>|t|), dtype: float64

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.Series | p-values, indexed by coefficient name. On a `FixestMulti`, the index has the levels `fml` and `Coefficient`. |

## See Also

[fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md) returns the full coefficient table; [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) returns confidence intervals.
