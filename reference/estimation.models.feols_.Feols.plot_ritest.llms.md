# fit.plot_ritest()

Access as `fit.plot_ritest(...)`.

``` python
fit.plot_ritest(plot_backend='lets_plot')
```

Plot the distribution of stored randomization inference statistics.

## Quick example

``` python
import numpy as np
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2", pf.get_data(N=100))
fit.ritest("X1", reps=99, rng=np.random.default_rng(1),
           store_ritest_statistics=True)
fit.plot_ritest(plot_backend="matplotlib")
```

![](estimation.models.feols_.Feols.plot_ritest_files/figure-html/cell-2-output-1.png)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| plot_backend | str | Plotting backend: `"lets_plot"` (default) or `"matplotlib"`. | `'lets_plot'` |

## Returns

| Name | Type | Description                                            |
|------|------|--------------------------------------------------------|
|      | None | Displays the density plot directly and returns `None`. |

## Notes

Call `ritest(..., store_ritest_statistics=True)` first; otherwise this method raises `ValueError`.

## See Also

[fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md).
