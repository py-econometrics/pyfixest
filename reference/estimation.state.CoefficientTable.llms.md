# CoefficientTable

Import with `from pyfixest.estimation.state import CoefficientTable`.

``` python
CoefficientTable(*, estimate, se, tstat, pvalue, conf_int, alpha)
```

Coefficient estimates with their standard errors, statistics, and bounds.

Stored as `fit.coeftable` and updated during estimation, by `vcov()`, and by `tidy()` from the current `fit.variance_covariance`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data(), vcov="HC1")
table = fit.coeftable
table.estimate, table.se, table.conf_int
```

    (array([-0.94944106]),
     array([0.06736535]),
     array([[-1.08164036],
            [-0.81724176]]))

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| estimate | NDArray\[np.float64\] | Coefficient estimates, shape `(n_coefficients,)`. | *required* |
| se | NDArray\[np.float64\] | Square roots of the diagonal entries in the variance-covariance matrix. | *required* |
| tstat | NDArray\[np.float64\] | `estimate / se`. | *required* |
| pvalue | NDArray\[np.float64\] | Two-sided p-values from the model’s reference distribution with `variance_covariance.df_t` degrees of freedom. | *required* |
| conf_int | NDArray\[np.float64\] | Lower and upper confidence bounds, shape `(2, n_coefficients)`, with coverage `1 - alpha`. | *required* |
| alpha | float | Significance level of the bounds. | *required* |
