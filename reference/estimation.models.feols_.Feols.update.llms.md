# fit.update()

Access as `fit.update(...)`.

``` python
fit.update(X_new, y_new, inplace=False)
```

Update coefficients for new observations using Sherman-Morrison formula.

## Quick example

Fit on all but the last observation, then add it:

``` python
import numpy as np
import pyfixest as pf

data = pf.get_data().dropna()
fit = pf.feols("Y ~ X1 + X2", data.iloc[:-1])

last = data.iloc[[-1]]
X_new = np.column_stack(
    [np.ones(1), last["X1"].to_numpy(), last["X2"].to_numpy()]
)
y_new = last["Y"].to_numpy()

fit.update(X_new, y_new)
```

    array([ 0.88955689, -0.99519687, -0.17661729])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| X_new | np.ndarray | Regressor values for new observations, in the fitted design matrix’s column order. | *required* |
| y_new | np.ndarray | Dependent-variable values for new observations. | *required* |
| inplace | bool | Must be `False`. In-place updates are unsupported because appending design rows cannot reconstruct the complete fitted-model state. | `False` |

## Returns

| Name | Type       | Description           |
|------|------------|-----------------------|
|      | np.ndarray | Updated coefficients. |

## Notes

Updates the coefficients in closed form via the Sherman-Morrison identity without mutating the fitted model. Columns of `X_new` must follow `fit.coef().index` order and include the intercept column. Only unweighted OLS fits without fixed effects are supported, and the fit must retain its demeaned data (`lean=False`).
