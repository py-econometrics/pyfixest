# WithinLinearData

Import with `from pyfixest.estimation.state import WithinLinearData`.

``` python
WithinLinearData(*, response, design)
```

Dependent variable and regressors after demeaning by fixed effects.

Stored as `fit.within_data` on OLS and quantile-regression fits (removed by `lean=True`). Without fixed effects, the arrays keep their original values. When observation weights are supplied, demeaning uses those weights, but the stored arrays are not multiplied by square-root weights.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data())
fit.within_data.design.shape
```

    (997, 1)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| response | NDArray\[np.float64\] | Demeaned dependent variable, shape `(n_rows, 1)`. | *required* |
| design | NDArray\[np.float64\] | Demeaned regressors after removing collinear regressors, shape `(n_rows, n_coefficients)`. | *required* |
