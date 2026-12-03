# fit.confint()

Access as `fit.confint(...)`.

``` python
fit.confint(
    alpha=0.05,
    keep=None,
    drop=None,
    exact_match=False,
    joint=False,
    seed=None,
    reps=10000,
    *,
    inference_type='regular',
    mixture_precision=1.0,
)
```

Compute pointwise, simultaneous or SAVI confidence intervals.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2", data=data, vcov="hetero")
fit.confint(alpha=0.10)
```

|           | 5.0%      | 95.0%     |
|-----------|-----------|-----------|
| Intercept | 0.711388  | 1.066170  |
| X1        | -1.124360 | -0.861511 |
| X2        | -0.212058 | -0.140626 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| alpha | float | The significance level for confidence intervals. Defaults to 0.05. | `0.05` |
| joint | bool | Deprecated. Use `inference_type="simult"` instead. Whether to compute simultaneous confidence intervals for the joint null of the parameters selected by `keep` and `drop`. Defaults to `False`. See https://www.causalml-book.org/assets/chapters/CausalML_chap_4.pdf, Remark 4.4.1 for details. | `False` |
| keep | str or list of str | The pattern for retaining coefficient names. You can pass a string (one pattern) or a list (multiple patterns). Default is keeping all coefficients. Patterns are regular expressions; see the Notes for examples. Output will be in the order of the patterns. | `None` |
| drop | str or list of str | The pattern for excluding coefficient names. You can pass a string (one pattern) or a list (multiple patterns). Syntax is the same as for `keep`. Default is keeping all coefficients. Parameter `keep` and `drop` can be used simultaneously. | `None` |
| exact_match | bool | Whether to use exact match for `keep` and `drop`. Default is `False`. If `True`, the pattern will be matched exactly to the coefficient name instead of using regular expressions. | `False` |
| reps | int | The number of simulation draws for the simultaneous confidence intervals. Defaults to 10_000. Only used when `inference_type="simult"`. | `10000` |
| seed | int | The seed for the random number generator. Defaults to `None`. Only used when `inference_type="simult"`. | `None` |
| inference_type | (regular, simult, savi) | Type of confidence interval to compute. `regular` returns pointwise intervals; `simult` returns simultaneous intervals for the coefficients selected by `keep` and `drop`; `savi` returns coefficient-wise asymptotic SAVI confidence sequences. Defaults to `regular`. Supersedes the deprecated `joint` argument. | `"regular"` |
| mixture_precision | float | Positive mixture precision for `inference_type="savi"`, fixed before monitoring begins. Defaults to 1. Choose it with `pf.optimal_mixture_precision()` at a planned sample size; do not retune it after inspecting the data. | `1.0` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | Lower and upper bounds, indexed by selected coefficient name. Columns are labeled by the tail probabilities, e.g. `"2.5%"` and `"97.5%"` at `alpha=0.05`. Selected coefficients follow `keep` pattern order; `drop` then excludes matches. Simultaneous coverage is for the selected family, while SAVI is coefficient-wise. |

## Notes

SAVI currently supports unweighted, non-IV `feols` models without absorbed fixed effects. The variance estimator must be iid or heteroskedasticity robust (`hetero`, `HC1`, `HC2`, or `HC3`). With `HC2`/`HC3`, pyfixest’s default small-sample correction scales the variance by `n / (n - k)`. You need to pass `ssc(k_adj=False)` to reproduce `avlm`, which applies no such correction.

`keep` and `drop` take regular expressions, for example:

``` python
"age"  # keeps all coefficients containing "age"

r"^tr"  # keeps all coefficients starting with "tr"
r"\d$"  # keeps all coefficients ending with a digit
```

## Examples

Simultaneous intervals for the two slopes:

``` python
fit.confint(
    keep=["X1", "X2"], exact_match=True, inference_type="simult",
    reps=999, seed=123,
)
```

|     | 2.5%      | 97.5%     |
|-----|-----------|-----------|
| X1  | -1.175992 | -0.809880 |
| X2  | -0.226090 | -0.126595 |

Asymptotic SAVI confidence sequences with a fixed mixture precision:

``` python
fit.confint(inference_type="savi", mixture_precision=1.0)
```

|           | 2.5%      | 97.5%     |
|-----------|-----------|-----------|
| Intercept | 0.500562  | 1.276996  |
| X1        | -1.280555 | -0.705316 |
| X2        | -0.254506 | -0.098178 |

## See Also

[fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md) returns regular inference in one table. [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md) and [fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md) report SAVI tests. [pf.optimal_mixture_precision()](../reference/estimation.post_estimation.savi.optimal_mixture_precision.llms.md) shows how to tune the confidence-sequence width before monitoring.
