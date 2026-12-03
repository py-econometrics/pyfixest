# Retaining data in fitted models

Use store_data=False and lean=True to save memory without dropping state your workflow needs.

`store_data=False` drops the estimation sample and model matrix after fitting. `lean=True` also drops large arrays—residuals, fitted values, demeaned data, and solver state. In both modes the fitted model keeps its coefficients, inference, model and sample metadata, and estimation options; omitted attributes are deleted rather than set to `None`.

The table below shows ordinary unweighted OLS **without fixed effects**. Fits with fixed effects, clustering, or other estimators can need more retained state.

``` python
import pandas as pd
import pyfixest as pf
from pyfixest.errors import MissingModelDataError

data = pf.get_data(N=100, seed=1234)
retention_modes = {
    "Default": {},
    "store_data=False": {"store_data": False},
    "lean=True": {"lean": True},
}
rows = []
for name, options in retention_modes.items():
    fit = pf.feols("Y ~ X1 + X2", data, **options)
    operations = {
        "Coefficients": lambda: fit.coef(),
        "Coefficient table": lambda: fit.tidy(),
        "Residuals": lambda: fit.resid(),
        "Fitted values": lambda: fit.predict(),
        "Predictions on newdata": lambda: fit.predict(newdata=data.head()),
    }
    row = {"Retention": name}
    for operation, call in operations.items():
        try:
            call()
            row[operation] = "Available"
        except MissingModelDataError:
            row[operation] = "Requires retained state"
    rows.append(row)
print(pd.DataFrame(rows).set_index("Retention").T.to_markdown())
```

    |                        | Default   | store_data=False   | lean=True               |
    |:-----------------------|:----------|:-------------------|:------------------------|
    | Coefficients           | Available | Available          | Available               |
    | Coefficient table      | Available | Available          | Available               |
    | Residuals              | Available | Available          | Requires retained state |
    | Fitted values          | Available | Available          | Requires retained state |
    | Predictions on newdata | Available | Available          | Available               |

## Practical guidelines

- Keep `lean=False` if you need residuals, fitted values, `fit.fixef()`, or `fit.decompose()`.
- With `lean=True`, `fit.predict(newdata=...)` still works for linear models without fixed effects, using the saved model formula and coefficients.
- Out-of-sample prediction with fixed effects needs `fit.fixef_estimates`, which cannot be recovered after `store_data=False` or `lean=True`; keep both at their defaults if you need fixed-effect predictions.
- Set your final `vcov=` at estimation time when dropping data: `fit.vcov()` and resampling operations require retained data.
- IV first-stage models follow the same retention options as their parent fit.

## When state attributes are populated

Every completed fit exposes `fit.options`, `fit.model`, `fit.sample_info`, `fit.fitstat`, and `fit.capabilities`. Other attributes appear only for certain estimators or after specific calls:

| Attribute | When available |
|----|----|
| `fit.coeftable`, `fit.variance_covariance` | Fits with estimated coefficients and inference (absent on fixed-effects-only OLS fits) |
| `fit.first_stage` | IV fits |
| `fit.fixef_estimates` | After calling `fit.fixef()` |
| `fit.ritest_statistics` | After calling `fit.ritest(..., store_ritest_statistics=True)` |
| `fit.wald` | After calling `fit.wald_test()`; computed automatically for eligible non-IV OLS fits |
| `fit.solution` | Quantile fits (removed by `lean=True`) |

If an operation needs dropped state, PyFixest raises `MissingModelDataError` naming the retention options required on refit. Keeping data only preserves state; it does not enable operations the estimator itself does not support (see [model support](../reference-guide/model-support.llms.md)).

See also [`EstimationOptions`](../reference/estimation.state.EstimationOptions.llms.md) and [`fit.predict()`](../reference/estimation.models.feols_.Feols.predict.llms.md).
