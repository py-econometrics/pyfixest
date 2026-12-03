# MapDemeaner

Access as `pf.MapDemeaner` after `import pyfixest as pf`.

``` python
MapDemeaner(fixef_maxiter=10000, fixef_tol=1e-06, backend='rust')
```

Method of Alternating Projections (MAP) demeaner.

Projects out the fixed effects using the method of alternating projections until convergence. See [Choosing a Demeaner Backend](../how-to/demeaner-backends.llms.md) for when to use which backend.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data(seed=1234)

fit = pf.feols("Y ~ X1 | f1 + f2", data, demeaner=pf.MapDemeaner(fixef_tol=1e-08))
fit.tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%   | 97.5%    |
|-------------|-----------|------------|------------|-------------|--------|----------|
| Coefficient |           |            |            |             |        |          |
| X1          | -0.919255 | 0.059997   | -15.321564 | 0.0         | -1.037 | -0.80151 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| fixef_maxiter | int | Positive maximum number of projection sweeps. Defaults to `10_000`. | `10000` |
| fixef_tol | float | Convergence tolerance, strictly between 0 and 1. Defaults to `1e-6`. | `1e-06` |
| backend | ('rust', 'numba') | Demeaner backend for alternating projections. Defaults to `"rust"`. `"numba"` requires `pip install pyfixest[numba]`. | `"rust"` |

## See Also

[LsmrDemeaner](../reference/demeaners.LsmrDemeaner.llms.md) : Sparse least-squares alternative. [pf.feols()](../reference/estimation.api.feols.feols.llms.md) : Pass the configuration via `demeaner=`. [Choosing a demeaner backend](../how-to/demeaner-backends.llms.md) : Compare demeaner backends.
