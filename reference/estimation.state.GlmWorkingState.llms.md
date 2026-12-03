# GlmWorkingState

Import with `from pyfixest.estimation.state import GlmWorkingState`.

``` python
GlmWorkingState(
    *,
    working_response_within,
    design_within,
    working_weights,
    eta,
    mu,
    response_residuals,
    working_residuals,
)
```

Final demeaned IWLS state of a GLM fit.

Stored as `fit.working_state` on GLM and Poisson fits (removed by `lean=True`). `working_weights` are the IWLS weights of the final iteration, `W_i = w_i / (g'(mu_i)^2 V(mu_i))`, where `w_i` is the observation weight (1 when unweighted), so they already incorporate the observation weights stored in `ObservationWeights`. For the Gaussian family, `W` equals `w`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feglm("Y ~ X1", pf.get_data(), family="gaussian")
fit.working_state.mu[:3]
```

    array([-1.08165392, -0.08156808, -1.08165392])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| working_response_within | NDArray\[np.float64\] | Final demeaned working dependent variable, shape `(n_rows,)`. | *required* |
| design_within | NDArray\[np.float64\] | Demeaned working regressors after removing collinear regressors, shape `(n_rows, n_coefficients)`. | *required* |
| working_weights | NDArray\[np.float64\] | Final IWLS working weights including observation weights, shape `(n_rows,)`. | *required* |
| eta | NDArray\[np.float64\] | Linear predictor including any offset, shape `(n_rows,)`. | *required* |
| mu | NDArray\[np.float64\] | Fitted mean on the response scale, shape `(n_rows,)`. | *required* |
| response_residuals | NDArray\[np.float64\] | Dependent variable minus the fitted mean, shape `(n_rows,)`. | *required* |
| working_residuals | NDArray\[np.float64\] | Demeaned working dependent variable minus design times coefficients, shape `(n_rows,)`. | *required* |
