# fit.coef()

Access as `fit.coef(...)`.

``` python
fit.coef()
```

Estimated coefficients as a pandas `Series`.

Returns the `Estimate` column of `tidy()`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.coef()
```

    Coefficient
    X1   -0.949526
    X2   -0.174225
    Name: Estimate, dtype: float64

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.Series | Point estimates, indexed by coefficient name. On a `FixestMulti`, the index has the levels `fml` and `Coefficient`. |

## See Also

[fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md) returns the full coefficient table; [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) returns confidence intervals.
