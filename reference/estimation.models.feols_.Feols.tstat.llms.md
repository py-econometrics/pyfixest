# fit.tstat()

Access as `fit.tstat(...)`.

``` python
fit.tstat()
```

Coefficient t-statistics as a pandas `Series`.

Returns the `t value` column of `tidy()`, i.e. each estimate divided by its standard error.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.tstat()
```

    Coefficient
    X1   -14.305943
    X2    -9.901590
    Name: t value, dtype: float64

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.Series | t-statistics, indexed by coefficient name. On a `FixestMulti`, the index has the levels `fml` and `Coefficient`. |

## See Also

[fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md) returns the full coefficient table; [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) returns confidence intervals.
