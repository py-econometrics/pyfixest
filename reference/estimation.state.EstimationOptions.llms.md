# EstimationOptions

Import with `from pyfixest.estimation.state import EstimationOptions`.

``` python
EstimationOptions(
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
)
```

Estimation options a fitted model was built with.

Stored as `fit.options` on every fitted model (GLM and quantile fits use the estimator-specific subclasses below). Survives `store_data=False` and `lean=True`, which it records via `retention`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data(), weights="weights")
fit.options.weights, fit.options.weights_type, fit.options.demeaner
```

    ('weights',
     'aweights',
     LsmrDemeaner(fixef_maxiter=1000, backend='within', precision='float64', device='auto', fixef_atol=1e-08, fixef_btol=1e-08, warn_on_cpu_fallback=True, preconditioner='auto', local_size=None))

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| ssc | Ssc | Small-sample correction options, as built by [ssc()](../reference/utils.utils.ssc.llms.md). | *required* |
| drop_singletons | bool | Whether singleton fixed-effect levels were dropped (`fixef_rm="singleton"`). | *required* |
| drop_intercept | bool | Whether the intercept was removed from the design. | *required* |
| weights | str or None | Name of the observation-weight column, or `None` for an unweighted fit. | *required* |
| weights_type | str or None | Configured weight interpretation: `"aweights"` (analytic) or `"fweights"` (frequency). An unweighted fit can still retain `"aweights"` here; check `weights` or `has_weights` to determine whether observation weights were supplied. | *required* |
| offset | str or None | Offset column name or expression for a GLM fit, or `None`. | *required* |
| collin_tol | float | Tolerance of the rank check that drops collinear columns. | *required* |
| solver | str | Linear solver used for the least-squares steps. | *required* |
| demeaner | MapDemeaner or LsmrDemeaner | Resolved fixed-effect demeaner configuration. | *required* |
| store_data | bool | Whether the estimation data and formula state were retained. | *required* |
| copy_data | bool | Whether input data was copied before fitting. `False` allows estimation to modify the caller’s data. | *required* |
| lean | bool | Whether the large fit products were dropped after estimation. | *required* |
| context | Mapping\[str, Any\] | Variables available to Formulaic when materializing the model matrix, resolved from the public `context` argument. | *required* |

## Attributes

| Name | Description |
|----|----|
| [fit.options.fixef_tol](#pyfixest.estimation.state.EstimationOptions.fixef_tol) | Stopping tolerance of the demeaner. |
| [fit.options.has_weights](#pyfixest.estimation.state.EstimationOptions.has_weights) | Whether the fit used user-supplied observation weights. |
| [fit.options.retention](#pyfixest.estimation.state.EstimationOptions.retention) | Retention policy applied when cleaning up the fitted model. |

### fit.options.fixef_tol

Access as `fit.options.fixef_tol`.

`fixef_tol`

Stopping tolerance of the demeaner.

LSMR takes two tolerances; the backends that expose only one collapse them to their maximum, as `LsmrDemeaner` documents.

### fit.options.has_weights

Access as `fit.options.has_weights`.

`has_weights`

Whether the fit used user-supplied observation weights.

### fit.options.retention

Access as `fit.options.retention`.

`retention`

Retention policy applied when cleaning up the fitted model.
