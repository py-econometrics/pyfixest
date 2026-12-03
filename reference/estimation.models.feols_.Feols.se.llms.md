# fit.se()

Access as `fit.se(...)`.

``` python
fit.se()
```

Coefficient standard errors as a pandas `Series`.

Returns the `Std. Error` column of `tidy()`. The values depend on the variance estimator of the model, which can be changed via `vcov()`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.se()
```

    Coefficient
    X1    0.066373
    X2    0.017596
    Name: Std. Error, dtype: float64

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.Series | Standard errors, indexed by coefficient name. On a `FixestMulti`, the index has the levels `fml` and `Coefficient`. |

## See Also

[fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md) returns the full coefficient table; [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) returns confidence intervals.
