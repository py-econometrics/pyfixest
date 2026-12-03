# fit.vcov()

Access as `fit.vcov(...)`.

``` python
fit.vcov(vcov, vcov_kwargs=None, data=None)
```

Update a fitted model’s variance-covariance matrix and inference in place.

Returns the same fitted model without refitting coefficients, updating `variance_covariance` and `coeftable`.

## Quick example

Update the variance estimator in place and inspect the new table:

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.vcov("iid").tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| X1          | -0.949526 | 0.066373   | -14.305943 | 0.0         | -1.079777 | -0.819274 |
| X2          | -0.174225 | 0.017596   | -9.901590  | 0.0         | -0.208755 | -0.139695 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| vcov | str or dict\[str, str\] | Variance estimator: `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`, `"NW"` (Newey-West), or `"DK"` (Driscoll-Kraay); quantile regression fits also accept `"nid"`. For cluster-robust inference, pass a dict such as `{"CRV1": "clustervar"}` or `{"CRV3": "clustervar"}` (join multiple cluster variables with `+`, e.g. `{"CRV1": "f1 + f2"}`). Unsupported choices raise an error: `"HC2"` and `"HC3"` reject fixed effects and IV; `"CRV3"` rejects IV, non-Poisson GLMs, varying slopes, and quantile regression; HAC rejects quantile regression, varying slopes, and `weights_type="fweights"`; quantile regression rejects multiway clustering; `did2s()` rejects `vcov()` entirely. See `fit.capabilities`. | *required* |
| vcov_kwargs | dict\[str, str \| int\] | Additional arguments for HAC variance estimators: `"lag"` (number of lags; required for time-series Newey-West), `"time_id"` (required for `"NW"` and `"DK"`), and `"panel_id"` (required for `"DK"` and panel Newey-West). | `None` |
| data | DataFrameType | No longer supported; passing a DataFrame raises `ValueError`. `vcov()` uses the estimation sample retained on the fitted model. This argument will be removed in a future release. | `None` |

## Notes

All `vcov()` updates—including `"iid"` and `"hetero"`—require the retained estimation sample (`store_data=True, lean=False`). Cluster and time variables are read from that sample, so they need not appear in the formula. When fitting with `store_data=False` or `lean=True`, choose `vcov` at estimation time instead.

## Returns

| Name | Type | Description |
|----|----|----|
|  | Feols | The same fitted model (preserving its subclass), with updated inference. |

## Examples

``` python
# switch to cluster-robust inference
fit.vcov({"CRV1": "f1"}).tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|--------------|-----------|-----------|
| Coefficient |           |            |            |              |           |           |
| X1          | -0.949526 | 0.066557   | -14.266314 | 1.221245e-14 | -1.085650 | -0.813401 |
| X2          | -0.174225 | 0.018409   | -9.464130  | 2.267890e-10 | -0.211876 | -0.136575 |

See [Small-sample corrections](../explanation/ssc.llms.md) for how `ssc` interacts with each variance estimator.
