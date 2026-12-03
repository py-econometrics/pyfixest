# FittedValues

Import with `from pyfixest.estimation.state import FittedValues`.

``` python
FittedValues(*, link, response)
```

In-sample fitted values on the link and response scales.

Access as `fit.fitted_values`. Arrays follow the estimation-sample row order.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data())
fit.fitted_values.response[:3]
```

    array([ 2.12216361, -0.84794299,  0.21486527])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| link | NDArray\[np.float64\] | Prediction on the scale of the linear predictor, including the fixed-effect contribution and any offset, shape `(n_rows,)`. | *required* |
| response | NDArray\[np.float64\] | Prediction on the dependent-variable scale, shape `(n_rows,)`. Represents a fitted conditional mean for linear/GLM estimators and a conditional quantile for quantile regression. | *required* |
