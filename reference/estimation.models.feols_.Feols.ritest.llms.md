# fit.ritest()

Access as `fit.ritest(...)`.

``` python
fit.ritest(
    resampvar,
    cluster=None,
    reps=100,
    type='randomization-c',
    rng=None,
    choose_algorithm='auto',
    store_ritest_statistics=False,
    level=0.95,
)
```

Run a randomization inference test for one coefficient.

Supported for unweighted `feols()` fits (without IV, varying slopes, or DiD wrappers) and unweighted `fepois()` fits; unsupported or weighted fits raise `NotImplementedError`.

Each draw permutes the observed values of `resampvar` across observations, or across clusters when `cluster` is given, keeping the number of treated units fixed.

## Quick example

``` python
import numpy as np
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2", data=data)

fit.ritest("X1", reps=99, rng=np.random.default_rng(1))
```

    H0                                      X1=0
    ri-type                      randomization-c
    Estimate                 -0.9929357698186863
    Pr(>|t|)                                 0.0
    Std. Error (Pr(>|t|))                    0.0
    2.5% (Pr(>|t|))                          0.0
    97.5% (Pr(>|t|))                         0.0
    dtype: object

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| resampvar | str | Variable to resample, optionally with a null hypothesis: `"X1"` tests `X1 = 0`, `"X1=0.5"` tests `X1 = 0.5` (two-sided), and `"X1>0"` or `"X1<0"` run one-sided tests. | *required* |
| cluster | str | Cluster variable for cluster random assignment. When provided, `resampvar` must be constant within each cluster and its cluster-level values are permuted across clusters. Defaults to `None`. | `None` |
| reps | int | Number of randomization draws. Defaults to 100. | `100` |
| type | str | Test statistic: `"randomization-c"` (default, faster) or `"randomization-t"` (studentized, recommended by Wu and Ding, JASA 2021). | `'randomization-c'` |
| rng | np.random.Generator | Random number generator. Defaults to `None`. | `None` |
| choose_algorithm | str | Computation path: `"auto"` (default), `"fast"`, or `"slow"`. `"auto"` uses the fast path when `numba` is installed (`pip install pyfixest[numba]`) and the slow path otherwise; `"fast"` without `numba` raises `ImportError`. `"randomization-t"`, `fepois()` fits, and formulas where other terms or the dependent variable reference `resampvar` always use the slow path. | `'auto'` |
| store_ritest_statistics | bool | If `True`, store the permutation draws, centered sample statistic, and p-value on `fit.ritest_statistics` (`RitestStatistics`) for plotting with `plot_ritest()`. Defaults to `False`. | `False` |
| level | float | Confidence level for the confidence interval around the randomization inference p-value. Defaults to `0.95`. | `0.95` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.Series | Null hypothesis (`H0`), test type, estimated coefficient on `resampvar`, randomization p-value, its standard error and confidence interval, and `Cluster` if `cluster` was given. |

## Examples

Use randomization-t instead of randomization-c:

``` python
fit.ritest("X1", reps=99, type="randomization-t", rng=np.random.default_rng(1))
```

    H0                                      X1=0
    ri-type                      randomization-t
    Estimate                 -0.9929357698186863
    Pr(>|t|)                                 0.0
    Std. Error (Pr(>|t|))                    0.0
    2.5% (Pr(>|t|))                          0.0
    97.5% (Pr(>|t|))                         0.0
    dtype: object

Store the statistics for `plot_ritest()`:

``` python
fit.ritest(
    "X1", reps=99, store_ritest_statistics=True, rng=np.random.default_rng(1)
)
fit.ritest_statistics.pvalue
```

    0.0

## Notes

Requires the retained estimation sample (`store_data=True, lean=False`). Leaves the fit’s stored inference unchanged; with `store_ritest_statistics=True`, also saves draws on `fit.ritest_statistics` for `plot_ritest()`.

## See Also

[fit.plot_ritest()](../reference/estimation.models.feols_.Feols.plot_ritest.llms.md).
