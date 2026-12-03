# fit.wildboottest()

Access as `fit.wildboottest(...)`.

``` python
fit.wildboottest(
    reps,
    cluster=None,
    param=None,
    weights_type='rademacher',
    impose_null=True,
    bootstrap_type='11',
    seed=None,
    k_adj=True,
    G_adj=True,
    parallel=False,
    return_bootstrapped_t_stats=False,
)
```

Run a wild bootstrap test for one coefficient.

Requires the optional `wildboottest` package. Only unweighted OLS fits without varying slopes support the wild bootstrap; IV, GLM, Poisson, quantile regression, varying-slope, `did2s()`, and weighted fits raise `NotImplementedError`.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2 | f1", data)

fit.wildboottest(param="X1", reps=99, seed=822)
```

    param                    X1
    t value          -14.610913
    Pr(>|t|)                0.0
    bootstrap_type           11
    inference                HC
    impose_null            True
    ssc                1.032124
    dtype: object

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| reps | int | Number of bootstrap replications. | *required* |
| cluster | str or list\[str\] | Cluster variable. Defaults to `None`, which uses the fit’s cluster variable (`fit.variance_covariance.spec.clustervar`) if clustered, or runs a heteroskedastic wild bootstrap otherwise. Only one cluster variable is supported. | `None` |
| param | str | Name of the coefficient to test (null: coefficient equals zero). Required; passing `None` raises `ValueError`. | `None` |
| weights_type | str | Bootstrap weights: `"rademacher"` (default), `"mammen"`, `"webb"`, or `"norm"`. The heteroskedastic bootstrap supports only `"rademacher"` and `"norm"`. | `'rademacher'` |
| impose_null | bool | Whether to impose the null hypothesis on the bootstrap DGP. Defaults to `True`. | `True` |
| bootstrap_type | str | Bootstrap type following MacKinnon, Nielsen, and Webb (2023): `"11"` (default) or `"31"`; the heteroskedastic bootstrap also accepts `"21"`. | `'11'` |
| seed | int | Random seed for reproducibility. Defaults to `None`. | `None` |
| k_adj | bool | Whether to apply the small-sample correction for observations and regressors (cluster bootstrap only). Defaults to `True`. | `True` |
| G_adj | bool | Whether to apply the small-sample correction for the number of clusters (cluster bootstrap only). Defaults to `True`. | `True` |
| parallel | bool | Whether to run the bootstrap in parallel. Defaults to `False`. | `False` |
| return_bootstrapped_t_stats | bool | If `True`, return a tuple of the summary `Series` and the bootstrapped t-statistics. Defaults to `False`. | `False` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.Series | A `Series` with entries `param`, `t value` (non-bootstrapped t-statistic), `Pr(>|t|)` (bootstrapped p-value), `bootstrap_type`, `inference` (`"HC"` or `"CRV(<cluster>)"`), `impose_null`, and `ssc`. Returns `(Series, bootstrapped_t_stats)` when `return_bootstrapped_t_stats=True`. |

## Examples

A wild cluster bootstrap with the WCR31 bootstrap type:

``` python
fit.wildboottest(
    param="X1", reps=99, seed=822, cluster="group_id", bootstrap_type="31"
)
```

    param                              X1
    t value           -12.115448847418145
    Pr(>|t|)                          0.0
    bootstrap_type                     31
    inference               CRV(group_id)
    impose_null                      True
    ssc                          1.089465
    dtype: object

## Notes

Install the optional package with `pip install wildboottest`. Leaves the fitted model’s stored inference unchanged.
