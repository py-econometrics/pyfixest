# fit.resid()

Access as `fit.resid(...)`.

``` python
fit.resid()
```

Fitted model residuals.

Residuals are stored and returned on the scale of the original dependent variable. Observation weights are applied only where an estimating equation or diagnostic requires them. GLM fits override this method with a `type` argument that selects residuals or working residuals; see [Feglm.resid()](../reference/estimation.models.feglm_.Feglm.resid.llms.md).

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.resid()[:5]
```

    array([ 1.47475887,  0.30548207, -0.74805202, -0.77787528, -0.5459377 ])

## Returns

| Name | Type | Description |
|----|----|----|
|  | np.ndarray | A one-dimensional array of length `fit.sample_info.n_rows`, in estimation-sample order after all dropped rows (missing or infinite values, zero weights, singletons, and GLM separation) are removed. Not padded to the original input length, and not rescaled by observation weights. |

## Notes

Residuals are unavailable with `lean=True`.

## See Also

[fit.predict()](../reference/estimation.models.feols_.Feols.predict.llms.md) returns fitted or new-data predictions. [EstimationSample](../reference/estimation.state.EstimationSample.llms.md) records sample alignment.
