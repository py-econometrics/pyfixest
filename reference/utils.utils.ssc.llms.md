# pf.ssc()

Configure small-sample corrections; includes the Ssc options class.

# pf.ssc()

Access as `pf.ssc(...)` after `import pyfixest as pf`.

``` python
pf.ssc(k_adj=True, k_fixef='nonnested', G_adj=True, G_df='min', **kwargs)
```

Choose a small-sample correction for inference.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()

# turn off both the k and the G adjustment
fit = pf.feols("Y ~ X1 | f1", data, vcov={"CRV1": "f1"})
fit_no_adj = pf.feols(
    "Y ~ X1 | f1", data, vcov={"CRV1": "f1"}, ssc=pf.ssc(k_adj=False, G_adj=False)
)

pf.etable([fit, fit_no_adj])
```

[TABLE]

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| k_adj | bool | If `True`, multiply the variance-covariance matrix by `(N - 1) / (N - df_k)`, or by `N / (N - df_k)` for heteroskedasticity-robust errors. `N` is the number of observations (the sum of the weights under frequency weights). `df_k` counts the estimated coefficients plus the fixed-effect parameters described under `k_fixef`. | `True` |
| k_fixef | ('nonnested', 'full', 'none') | Which fixed-effect parameters count toward `df_k`. “none” leaves out the fixed-effect levels, “full” counts them, and “nonnested” reduces the count for fixed effects nested in a cluster variable. See Notes. | `"nonnested"` |
| G_adj | bool | If `True`, multiply cluster-robust and HAC variance-covariance matrices by `G / (G - 1)`. `G` is the number of clusters, or the number of time periods for HAC errors. It has no effect on iid or heteroskedasticity-robust errors. | `True` |
| G_df | ('min', 'conventional') | Which `G` the `G_adj` factor uses under multiway clustering. “min” uses the smallest cluster count for every term, “conventional” uses each term’s own count. It does not change the standard errors under one-way clustering or with `G_adj=False`. | `"min"` |
| \*\*kwargs | Any | Accepts only the deprecated names `adj` (now `k_adj`), `fixef_k` (now `k_fixef`), `cluster_adj` (now `G_adj`) and `cluster_df` (now `G_df`). Each takes the same values as its replacement and emits a `PyfixestDeprecationWarning`. Any other keyword raises a `ValueError`. | `{}` |

## Notes

See [Small-sample corrections](../explanation/ssc.llms.md) for the formulas and the [fixest vignette](https://cran.r-project.org/web/packages/fixest/vignettes/standard_errors.html) for background.

The variance-covariance matrix is multiplied by the product of the `k_adj` and `G_adj` factors. A factor that is turned off or does not apply equals one.

`df_k` is the number of estimated coefficients, excluding fixed effects, plus the following fixed-effect parameters:

- `"full"`: the number of levels summed over all fixed effects, minus one for each fixed effect after the first.
- `"nonnested"`: the same count, but with cluster-robust errors a fixed effect nested in a cluster variable enters the sum as one level. A fixed effect is nested if, within each of its levels, all observations belong to one cluster, as when it is itself the cluster variable. For all other errors, `"nonnested"` equals `"full"`.
- `"none"`: no fixed-effect levels.

Varying-slope coefficients, one per level and slope, count under all three options. A fixed effect with slopes only, such as `f1[[X2]]`, adds no levels to the sum.

Under two-way clustering, the variance-covariance matrix combines the matrices clustered by the first variable, the second variable and their intersection, \\V = V_1 + V_2 - V\_{12}\\. With `G_adj=True` and `G_df="conventional"`, each term \\V_i\\ is multiplied by \\G_i / (G_i - 1)\\, where \\G_i\\ is its own cluster count. With `G_df="min"`, every term is multiplied by \\\min(G) / (\min(G) - 1)\\. Clustering on more variables follows the same pattern.

The degrees of freedom of the t reference distribution are `N - df_k` for iid and heteroskedasticity-robust errors, so `k_fixef` affects them even with `k_adj=False`. They are `G - 1` for cluster-robust and HAC errors, with the smallest `G` under multiway clustering for either `G_df`. Poisson, logit and probit models use the normal distribution instead.

## Returns

| Name | Type | Description |
|----|----|----|
|  | Ssc | The validated options; see [Ssc](../reference/utils.utils.ssc.llms.md#pyfixest.utils.utils.Ssc). |

## See Also

[get_ssc()](../reference/utils.utils.get_ssc.llms.md) : Compute a correction from model counts. [Small-sample corrections](../explanation/ssc.llms.md) : Formulas and defaults.

# Ssc

Import with `from pyfixest.utils.utils import Ssc`.

``` python
Ssc(*, k_adj=True, k_fixef='nonnested', G_adj=True, G_df='min')
```

Small-sample correction options.

## Quick example

``` python
import pyfixest as pf

options = pf.ssc(k_adj=False)
options.k_adj, options.k_fixef, options.G_df
```

    (False, 'nonnested', 'min')

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| k_adj | bool | Apply the `(N - 1) / (N - k)` adjustment (`N / (N - k)` for heteroskedasticity-robust variance estimators). | `True` |
| k_fixef | ('nonnested', 'full', 'none') | Which fixed-effect parameters count toward `k`: `"none"` (no fixed-effect parameters), `"full"` (all fixed-effect levels, minus one for each fixed effect after the first), or `"nonnested"` (as `"full"`, excluding fixed effects nested within a cluster variable). | `"nonnested"` |
| G_adj | bool | Apply the `G / (G - 1)` adjustment for clustered and HAC errors, where `G` is the number of clusters (or periods for HAC). | `True` |
| G_df | ('min', 'conventional') | For multiway clustering: `"min"` adjusts every dimension using the smallest cluster count; `"conventional"` adjusts each dimension using its own cluster count. | `"min"` |

## See Also

[ssc()](../reference/utils.utils.ssc.llms.md) : Configure estimator small-sample corrections. [get_ssc()](../reference/utils.utils.get_ssc.llms.md) : Compute a correction from model counts. [Small-sample corrections](../explanation/ssc.llms.md) : Formulas and defaults.

## Methods

| Method | Purpose |
|----|----|
| [Ssc.from_mapping()](#pyfixest.utils.utils.Ssc.from_mapping) | Build from a legacy `{"k_adj": ..., "k_fixef": ..., ...}` dict. |

### Ssc.from_mapping()

Access as `Ssc.from_mapping(...)`.

``` python
Ssc.from_mapping(mapping)
```

Build from a legacy `{"k_adj": ..., "k_fixef": ..., ...}` dict.
