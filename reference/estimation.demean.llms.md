# demean()

Import with `from pyfixest.estimation import demean`.

``` python
demean(x, flist, weights, tol=1e-06, maxiter=10000)
```

Demean an array.

Workhorse for demeaning an input array `x` by fixed effects and weights via the method of alternating projections (MAP).

## Quick example

``` python
import numpy as np
from pyfixest.estimation import demean

x = np.array([[1.0, 2.0], [3.0, 4.0], [6.0, 8.0], [10.0, 12.0]])
groups = np.array([[0], [0], [1], [1]], dtype=np.uint64)
centered, converged = demean(x=x, flist=groups, weights=np.ones(4))
converged, centered
```

    (True,
     array([[-1., -1.],
            [ 1.,  1.],
            [-2., -2.],
            [ 2.,  2.]]))

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| x | numpy.ndarray | Finite numeric array of shape `(n_samples, n_features)`, converted to `float64`. | *required* |
| flist | numpy.ndarray | Nonnegative integer fixed-effect level codes, shape `(n_samples, n_fixed_effects)`. Encode categories as integers before calling; missing values are unsupported. | *required* |
| weights | numpy.ndarray | Finite, positive observation weights, shape `(n_samples,)`. Use ones for unweighted demeaning; rows must align with `x` and `flist`. | *required* |
| tol | float | Convergence tolerance. Defaults to `1e-06`. | `1e-06` |
| maxiter | int | Maximum number of iterations. Defaults to `10_000`. | `10000` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | tuple\[numpy.ndarray, bool\] | A tuple containing the demeaned array of shape `(n_samples, n_features)` and a boolean indicating whether the demeaner converged. |

## See Also

[MapDemeaner](../reference/demeaners.MapDemeaner.llms.md) : Configure demeaning inside an estimator. [LsmrDemeaner](../reference/demeaners.LsmrDemeaner.llms.md) : Sparse least-squares demeaning. [Choosing a demeaner](../how-to/demeaner-backends.llms.md) : Select a backend for estimation.
