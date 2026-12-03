# RitestStatistics

Import with `from pyfixest.estimation.state import RitestStatistics`.

``` python
RitestStatistics(*, statistics, sample_stat, pvalue)
```

Randomization-inference draws, sample statistic, and p-value.

Stored as `fit.ritest_statistics` when `ritest(..., store_ritest_statistics=True)` is called, for inspection or plotting with `plot_ritest()`.

## Quick example

``` python
import numpy as np
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2", pf.get_data())
fit.ritest(
    "X1", reps=100, rng=np.random.default_rng(1), store_ritest_statistics=True
)
fit.ritest_statistics.pvalue
```

    0.0

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| statistics | NDArray\[np.float64\] | Resampled test statistics across the `reps` randomization draws, shape `(reps,)`. | *required* |
| sample_stat | float | Observed statistic, centered at the null hypothesis value. | *required* |
| pvalue | float | Randomization-inference p-value of the test. | *required* |

## See Also

[fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md).
