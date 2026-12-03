# WithinIvData

Import with `from pyfixest.estimation.state import WithinIvData`.

``` python
WithinIvData(*, response, design, instruments, endogenous)
```

Dependent variable, regressors, and instruments after demeaning.

Stored as `fit.within_data` on IV fits (removed by `lean=True`). `design` is the design matrix including the endogenous regressors; `instruments` is the instrument matrix including the exogenous regressors. Every array is demeaned with observation weights when supplied, without multiplying by square-root weights. Without fixed effects, the arrays keep their original values.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
fit.within_data.instruments.shape
```

    (997, 2)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| response | NDArray\[np.float64\] | Demeaned dependent variable, shape `(n_rows, 1)`. | *required* |
| design | NDArray\[np.float64\] | Demeaned regressors, including endogenous regressors, after removing collinear regressors, shape `(n_rows, n_coefficients)`. | *required* |
| instruments | NDArray\[np.float64\] | Demeaned instrument matrix, including exogenous regressors, after removing collinear columns, shape `(n_rows, n_instruments)`. | *required* |
| endogenous | NDArray\[np.float64\] | Demeaned endogenous regressor, shape `(n_rows, 1)`. | *required* |
