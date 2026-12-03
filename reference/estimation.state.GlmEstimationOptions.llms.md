# GlmEstimationOptions

Import with `from pyfixest.estimation.state import GlmEstimationOptions`.

``` python
GlmEstimationOptions(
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
    maxiter,
    tol,
    separation_check,
    accelerate,
)
```

Estimation options of a GLM fit, including IWLS controls.

Stored as `fit.options` on `feglm()` and `fepois()` fits, inheriting all fields from `EstimationOptions`. The GLM family itself is carried on the model class rather than here.

## Quick example

``` python
import pyfixest as pf

fit = pf.fepois("Y ~ X1 | f1", pf.get_data(model="Fepois"))
fit.options.maxiter, fit.options.tol
```

    (25, 1e-08)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| maxiter | int | Maximum number of IWLS iterations. | *required* |
| tol | float | Convergence tolerance of the IWLS iteration. | *required* |
| separation_check | list\[str\] or None | Separation-detection methods run before estimation, or `None` when the check was skipped. | *required* |
| accelerate | bool | Whether the accelerated demeaning path of Stammann (2018) was used. | *required* |

## See Also

[EstimationOptions](../reference/estimation.state.EstimationOptions.llms.md).
