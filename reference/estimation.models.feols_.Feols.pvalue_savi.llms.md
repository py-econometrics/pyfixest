# fit.pvalue_savi()

Access as `fit.pvalue_savi(...)`.

``` python
fit.pvalue_savi(mixture_precision=1.0)
```

Compute coefficient-wise asymptotic SAVI sequential p-values.

Returns `min(1, 1 / evalue)` for each two-sided zero-coefficient null. See [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md) for the interpretation and supported-model restrictions.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2", data=data, vcov="HC1")
fit.pvalue_savi()
```

    Intercept    1.614472e-13
    X1           1.879119e-30
    X2           4.056323e-13
    Name: Pr(>|t|), dtype: float64

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| mixture_precision | float | Positive mixture precision fixed before sequential monitoring. Defaults to 1. Use `pf.optimal_mixture_precision()` to minimize confidence-sequence width at a target sample size. | `1.0` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.Series | Sequential p-values indexed by coefficient name, with `Series` name `"Pr(>|t|)"`. There is no adjustment across coefficients. |

## See Also

[fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md) returns the underlying e-values; [fit.pvalue()](../reference/estimation.models.feols_.Feols.pvalue.llms.md) returns ordinary fixed-sample p-values. [pf.optimal_mixture_precision()](../reference/estimation.post_estimation.savi.optimal_mixture_precision.llms.md) shows tuning at a planned sample size.
