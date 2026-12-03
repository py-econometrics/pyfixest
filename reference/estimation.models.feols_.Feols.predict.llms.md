# fit.predict()

Access as `fit.predict(...)`.

``` python
fit.predict(
    newdata=None,
    atol=1e-06,
    btol=1e-06,
    type='link',
    se_fit=False,
    interval=None,
    alpha=0.05,
)
```

Compute fitted values or out-of-sample predictions.

Without `newdata`, returns fitted values in estimation-sample order. With `newdata`, aligns with its row order and returns `NaN` for rows with missing regressor or fixed-effect values or unseen levels. For GLMs and Poisson fits, see [Feglm.predict()](../reference/estimation.models.feglm_.Feglm.predict.llms.md).

## Quick example

Fitted values on the estimation sample:

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2 | f1", data)
fit.predict()[:5]
```

    array([ 1.84475454, -0.17106206,  0.46970178, -0.74191438, -1.52651336])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| newdata | DataFrameType | A Narwhals-compatible DataFrame (pandas, polars, etc.). Defaults to `None` (fitted values on the estimation sample). | `None` |
| atol | float | Stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |
| btol | float | Second stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |
| type | str | Prediction scale: `"link"` (default) or `"response"`. Both are identical for linear and quantile models; for GLMs, see [Feglm.predict()](../reference/estimation.models.feglm_.Feglm.predict.llms.md). | `'link'` |
| se_fit | bool | If `True`, return prediction standard errors instead of point predictions. Requires unweighted OLS without fixed effects (unsupported for fixed effects, weighted fits, GLMs, and quantile regression). Defaults to `False`. | `False` |
| interval | str | `"prediction"` or `None` (default). Prediction intervals require unweighted OLS without fixed effects (unsupported for fixed effects, weighted fits, GLMs, and quantile regression). | `None` |
| alpha | float | Significance level for prediction intervals (default `0.05`). Only used when `interval="prediction"`. | `0.05` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | np.ndarray \| pd.DataFrame | With `interval="prediction"`, a `DataFrame` with columns `fit`, `se_fit`, `ci_low`, and `ci_high`. Otherwise a flat array of predictions (or prediction standard errors when `se_fit=True`). |

## Examples

Pass `newdata` to predict out of sample (unseen fixed-effect levels return `NaN`):

``` python
fit.predict(newdata=data.head())
```

    array([ 1.80731416,         nan,         nan,  1.84475484, -0.17106194])

## Notes

IV, varying-slope, and DID2S fits do not support prediction. Retention options limit which predictions remain available; see [data retention](../reference-guide/model-retention.llms.md).
