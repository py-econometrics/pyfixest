# fit.ccv()

Access as `fit.ccv(...)`.

``` python
fit.ccv(treatment, cluster=None, seed=None, n_splits=8, pk=1, qk=1)
```

Compute the causal cluster variance following Abadie et al. (QJE 2023).

## Quick example

``` python
import pyfixest as pf
import numpy as np

data = pf.get_data()
rng = np.random.default_rng(123)
data["D"] = rng.choice([0, 1], size=data.shape[0])

fit = pf.feols("Y ~ D", data=data, vcov={"CRV1": "group_id"})
fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=8, seed=123).head()
```

|      | Estimate | Std. Error | t value   | Pr(\>\|t\|) | 2.5%      | 97.5%    |
|------|----------|------------|-----------|-------------|-----------|----------|
| CCV  | -0.12416 | 0.237792   | -0.522135 | 0.607943    | -0.623743 | 0.375423 |
| CRV1 | -0.12416 | 0.158793   | -0.781895 | 0.444440    | -0.457772 | 0.209453 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| treatment | str | Name of the binary (0/1) treatment regressor. | *required* |
| cluster | str | Name of the cluster variable. Defaults to `None`, which uses the fit’s cluster variable. | `None` |
| seed | int | Random seed for cross-fitting splits. Defaults to `None`. | `None` |
| n_splits | int | Number of cross-fitting splits. Defaults to 8. | `8` |
| pk | float | Proportion of population clusters sampled. Defaults to 1. | `1` |
| qk | float | Proportion of observations sampled within each cluster. Defaults to 1. | `1` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | A `DataFrame` with two rows (`CCV` and `CRV1`) comparing causal cluster variance and standard CRV1 estimates, standard errors, test statistics, p-values, and 95% confidence bounds. |

## Notes

Requires an unweighted OLS fit without fixed effects and retained data (`store_data=True, lean=False`). `treatment` must be a binary (0/1) regressor in the model; see [model support](../reference-guide/model-support.llms.md). Leaves the fit’s stored inference unchanged.
