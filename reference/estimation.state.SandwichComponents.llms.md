# SandwichComponents

Import with `from pyfixest.estimation.state import SandwichComponents`.

``` python
SandwichComponents(*, scores, hessian, bread)
```

Components used to compute a sandwich variance-covariance matrix.

Stored as `fit.sandwich`. Absent on quantile-regression and fixed-effects-only OLS fits, and removed by `lean=True`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data())
fit.sandwich.bread
```

    array([[0.00156999]])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| scores | NDArray\[np.float64\] | Weighted scores `W X * u`, shape `(n_rows, n_coefficients)`. | *required* |
| hessian | NDArray\[np.float64\] | Weighted cross-product `X' W X`, shape `(n_coefficients, n_coefficients)`. | *required* |
| bread | NDArray\[np.float64\] | Inverse of `hessian`, shape `(n_coefficients, n_coefficients)`. | *required* |
