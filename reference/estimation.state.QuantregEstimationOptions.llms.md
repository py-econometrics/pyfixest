# QuantregEstimationOptions

Import with `from pyfixest.estimation.state import QuantregEstimationOptions`.

``` python
QuantregEstimationOptions(
    *,
    ssc,
    drop_singletons,
    drop_intercept,
    weights,
    weights_type,
    offset,
    collin_tol,
    solver,
    demeaner,
    store_data,
    copy_data,
    lean,
    context,
    quantile,
    method,
    quantile_tol,
    quantile_maxiter,
    seed,
)
```

Estimation options of a quantile-regression fit.

Stored as `fit.options` on `quantreg()` fits, inheriting all fields from `EstimationOptions`.

## Quick example

``` python
import pyfixest as pf

fit = pf.quantreg("Y ~ X1", pf.get_data(), quantile=0.25)
fit.options.quantile, fit.options.method
```

    (0.25, 'fn')

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| quantile | float | The quantile of the conditional distribution that was fitted. | *required* |
| method | str | `"fn"` for Frisch-Newton, or `"pfn"` for its preprocessed variant. | *required* |
| quantile_tol | float | Convergence tolerance of the interior point solver. | *required* |
| quantile_maxiter | int or None | Maximum number of solver iterations; `None` defers to the solver’s sample-size-dependent default. | *required* |
| seed | int or None | Seed of the subsampling draws of the `"pfn"` method. | *required* |

## See Also

[EstimationOptions](../reference/estimation.state.EstimationOptions.llms.md).
