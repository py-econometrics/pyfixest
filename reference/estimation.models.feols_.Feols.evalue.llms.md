# fit.evalue()

Access as `fit.evalue(...)`.

``` python
fit.evalue(mixture_precision=1.0)
```

Compute coefficient-wise asymptotic SAVI e-values.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2", data=data, vcov="hetero")
fit.evalue()
```

    Intercept    6.193976e+12
    X1           5.321643e+29
    X2           2.465287e+12
    Name: e_value, dtype: float64

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| mixture_precision | float | Positive mixture precision fixed before sequential monitoring. Defaults to 1. Use `pf.optimal_mixture_precision()` to minimize confidence-sequence width at a target sample size. | `1.0` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.Series | One e-value for each two-sided null that a coefficient equals zero, indexed by coefficient name, with `Series` name `"e_value"`. |

## Notes

SAVI currently supports unweighted, non-IV `feols` models without absorbed fixed effects. The variance estimator must be iid or heteroskedasticity robust (`hetero`, `HC1`, `HC2`, or `HC3`). Note that for `HC2`/`HC3`, pyfixest’s default small-sample correction scales the variance by `n / (n - k)` while the R implementation in `avlm` does not. Inference is coefficient-wise, without multiplicity adjustment. Fix `mixture_precision` before monitoring. Values of at least `1 / alpha` reject the zero-coefficient null at significance level `alpha` under the asymptotic SAVI approximation (not a finite-sample bound).

## See Also

[fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md) reports `min(1, 1 / evalue)`. [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md) supports `inference_type="savi"`. [pf.optimal_mixture_precision()](../reference/estimation.post_estimation.savi.optimal_mixture_precision.llms.md) connects planning, tuning and inference in a working example.
