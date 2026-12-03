# pf.optimal_mixture_precision()

Access as `pf.optimal_mixture_precision(...)` after `import pyfixest as pf`.

``` python
pf.optimal_mixture_precision(nobs, number_of_coefficients, alpha)
```

Choose mixture precision for a SAVI confidence sequence at a planned sample size.

Pick the precision before looking at the data or starting sequential monitoring, and reuse that same value each time you inspect the accumulating sample.

## Quick example

Plan a model with an intercept and two slopes, then reuse its chosen precision:

``` python
import pyfixest as pf

precision = pf.optimal_mixture_precision(
    nobs=1000, number_of_coefficients=3, alpha=0.05
)
data = pf.get_data(seed=1234)
fit = pf.feols("Y ~ X1 + X2", data=data, vcov="hetero")
fit.confint(inference_type="savi", mixture_precision=precision)
fit.evalue(mixture_precision=precision)
fit.pvalue_savi(mixture_precision=precision)
```

    Intercept    5.916122e-13
    X1           6.842040e-28
    X2           1.338447e-12
    Name: Pr(>|t|), dtype: float64

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| nobs | float | Planned number of observations, strictly greater than `number_of_coefficients`. Choose this before inspecting the data; do not retune it after fitting. | *required* |
| number_of_coefficients | float | Positive number of estimated coefficients, including the intercept. | *required* |
| alpha | float | Significance level between 0 and 1. | *required* |

## Returns

| Name | Type  | Description                                              |
|------|-------|----------------------------------------------------------|
|      | float | Mixture precision optimized for the planned sample size. |

## Raises

| Name | Type | Description |
|----|----|----|
|  | ValueError | If inputs are outside their valid ranges or no finite optimum exists for the given `nobs`, `number_of_coefficients`, and `alpha`. |

## Notes

SAVI supports unweighted OLS without instruments or fixed effects, using `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, or `"HC3"` variance estimators. SAVI confidence sequences, e-values, and sequential p-values are asymptotic and hold per coefficient; they do not adjust for testing multiple coefficients at once.

## See Also

[fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) computes SAVI confidence sequences. [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md) and [fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md) test zero-coefficient nulls.
