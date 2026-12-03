# fit.predict() (Feglm)

Access as `fit.predict(...)` on `Feglm` and `Fepois` fits.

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

Return predicted values from a fitted GLM.

Unseen fixed-effect or categorical levels in `newdata` produce `NaN` predictions.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
data["Y_bin"] = (data["Y"] > 0).astype(int)
fit = pf.feglm("Y_bin ~ X1 + X2", data, family="logit")
fit.predict(type="response")[:3]
```

    array([0.63871517, 0.26279269, 0.42689696])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| newdata | DataFrameType | A Narwhals-compatible DataFrame for out-of-sample prediction. If `None` (default), returns fitted values on the estimation sample. | `None` |
| atol | float | Stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |
| btol | float | Second stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |
| type | str | Prediction scale: `"link"` (default) or `"response"`. `"link"` returns the linear predictor `X @ beta` (plus fixed effects and offset); `"response"` applies the inverse link to return expected values `E(Y | X)` such as counts or probabilities. | `'link'` |
| se_fit | bool | Prediction standard errors are not supported for GLMs: `True` raises `NotImplementedError`. Defaults to `False`. | `False` |
| interval | str | Prediction intervals are not supported for GLMs: `"prediction"` raises `NotImplementedError`. Defaults to `None`. | `None` |
| alpha | float | Unused, because GLMs do not support prediction intervals. | `0.05` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | np.ndarray | A flat array in estimation-sample order when `newdata` is `None`, or one entry per row of `newdata`. Missing regressor or fixed-effect values and unseen levels yield `NaN`; a missing Poisson offset expression in `newdata` raises `ValueError`. |

## Notes

Retention options limit which predictions remain available; see [data retention](../reference-guide/model-retention.llms.md).
