# fit.decompose()

Access as `fit.decompose(...)`.

``` python
fit.decompose(
    param=None,
    x1_vars=None,
    decomp_var=None,
    type='gelbach',
    cluster=None,
    combine_covariates=None,
    reps=1000,
    seed=None,
    nthreads=None,
    agg_first=None,
    only_coef=False,
    digits=4,
)
```

Implement the Gelbach (2016) decomposition method for mediation analysis.

Compares a short model of the dependent variable on `decomp_var` (and `x1_vars`) with the long model specified in the original `feols()` call.

For details, take a look at “When do covariates matter?” by Gelbach (2016, JoLe). You can find an ungated version of the paper on SSRN under the following link: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1425737 .

Weighted fits are supported only with frequency weights (`weights_type="fweights"`) and only with `only_coef=True`; analytic weights raise a `NotImplementedError`.

## Quick example

``` python
import re
import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

data = gelbach_data(nobs=200)
fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

gb = fit.decompose(decomp_var="x1", reps=10, nthreads=1, seed=1)
gb.tidy()
```

|                    | coefficients | ci_lower | ci_upper | panels                    |
|--------------------|--------------|----------|----------|---------------------------|
| direct_effect      | 4.543596     | 4.404353 | 4.571987 | Levels (units)            |
| full_effect        | 0.970659     | 0.881131 | 1.128399 | Levels (units)            |
| explained_effect   | 3.572937     | 3.275955 | 3.644209 | Levels (units)            |
| unexplained_effect | 0.970659     | 0.881131 | 1.128399 | Levels (units)            |
| x21                | 1.937343     | 1.807727 | 2.084010 | Levels (units)            |
| x22                | 0.454387     | 0.402683 | 0.500646 | Levels (units)            |
| x23                | 1.181207     | 0.995686 | 1.332612 | Levels (units)            |
| direct_effect      | 1.000000     | 1.000000 | 1.000000 | Share of Full Effect      |
| full_effect        | 0.213632     | 0.194710 | 0.256301 | Share of Full Effect      |
| explained_effect   | 0.786368     | 0.743699 | 0.805290 | Share of Full Effect      |
| unexplained_effect | 0.213632     | 0.194710 | 0.256301 | Share of Full Effect      |
| x21                | 0.426390     | 0.395809 | 0.460198 | Share of Full Effect      |
| x22                | 0.100006     | 0.091416 | 0.110338 | Share of Full Effect      |
| x23                | 0.259972     | 0.223016 | 0.292302 | Share of Full Effect      |
| direct_effect      | 1.271670     | 1.241790 | 1.344994 | Share of Explained Effect |
| full_effect        | 0.271670     | 0.241790 | 0.344994 | Share of Explained Effect |
| explained_effect   | 1.000000     | 1.000000 | 1.000000 | Share of Explained Effect |
| unexplained_effect | 0.271670     | 0.241790 | 0.344994 | Share of Explained Effect |
| x21                | 0.542227     | 0.505561 | 0.573983 | Share of Explained Effect |
| x22                | 0.127175     | 0.121115 | 0.140703 | Share of Explained Effect |
| x23                | 0.330598     | 0.286156 | 0.372170 | Share of Explained Effect |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| param | str | Deprecated alias of `decomp_var`; passing it emits a `PyfixestDeprecationWarning`. Use `decomp_var` instead. | `None` |
| x1_vars | list\[str\] or str | Regressors that are included in both the short and the long regression, as a list or as a `"+"`-separated string. | `None` |
| decomp_var | str | The name of the focal regressor whose effect is to be decomposed into direct and indirect components with respect to the rest of the right-hand side. Required unless the deprecated `param` is passed. | `None` |
| type | str | The type of decomposition method to use. Defaults to `gelbach`, which currently is the only supported option. | `'gelbach'` |
| cluster | str | The name of the cluster variable for the bootstrap. If `None`, uses the cluster variable from the model fit. Only one-way clustering is supported; a fit with multiway clustering raises `ValueError` unless a single cluster variable is passed here. Defaults to `None`. | `None` |
| combine_covariates | dict\[str, list\[str\] \| re.Pattern\] | A dictionary that maps group names to the regressors combined into that group, given as a list of names or as a compiled regular expression. See the examples. Defaults to `None`. | `None` |
| reps | int | The number of bootstrap iterations to run. Defaults to 1000. | `1000` |
| seed | int | An integer to set the random seed. Defaults to `None`. | `None` |
| nthreads | int | The number of threads to use for the bootstrap. Defaults to `None`, which uses all available cores. | `None` |
| agg_first | bool | If `True`, use the aggregate-first solver from Gelbach (2016). Defaults to `True` when `combine_covariates` is provided and `False` otherwise. Recommended when combining many regressors. | `None` |
| only_coef | bool | If `True`, skip bootstrap inference and return point estimates only. Defaults to `False`. | `False` |
| digits | int | Currently has no effect; results are not rounded. Defaults to 4. | `4` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | GelbachDecomposition | A `GelbachDecomposition` object with the decomposition results. Use `tidy()` and `etable()` to access the decomposition results. |

## Examples

Keep `x21` in both the short and the long model:

``` python
gb = fit.decompose(decomp_var="x1", x1_vars=["x21"], reps=10, nthreads=1, seed=1)
gb.tidy()
```

|  | coefficients | ci_lower | ci_upper | panels |
|----|----|----|----|----|
| direct_effect | 1.644554 | 0.942528 | 1.941694 | Levels (units) |
| full_effect | 0.970659 | 0.881131 | 1.128399 | Levels (units) |
| explained_effect | 0.673895 | -0.057102 | 0.994240 | Levels (units) |
| unexplained_effect | 0.970659 | 0.881131 | 1.128399 | Levels (units) |
| x22 | 0.217314 | -0.217687 | 0.386134 | Levels (units) |
| x23 | 0.456582 | 0.160585 | 0.613216 | Levels (units) |
| direct_effect | 1.000000 | 1.000000 | 1.000000 | Share of Full Effect |
| full_effect | 0.590226 | 0.490006 | 1.058169 | Share of Full Effect |
| explained_effect | 0.409774 | -0.058169 | 0.509994 | Share of Full Effect |
| unexplained_effect | 0.590226 | 0.490006 | 1.058169 | Share of Full Effect |
| x22 | 0.132141 | -0.216724 | 0.197756 | Share of Full Effect |
| x23 | 0.277633 | 0.158556 | 0.315331 | Share of Full Effect |
| direct_effect | 2.440371 | -65.170953 | 14.706482 | Share of Explained Effect |
| full_effect | 1.440371 | -66.170953 | 13.706482 | Share of Explained Effect |
| explained_effect | 1.000000 | 1.000000 | 1.000000 | Share of Explained Effect |
| unexplained_effect | 1.440371 | -66.170953 | 13.706482 | Share of Explained Effect |
| x22 | 0.322474 | -2.060859 | 11.840770 | Share of Explained Effect |
| x23 | 0.677526 | -10.840770 | 3.060859 | Share of Explained Effect |

Combine regressors into groups, and skip inference:

``` python
gb = fit.decompose(
    decomp_var="x1",
    combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]},
    only_coef=True,
)
gb.etable(type="df")
```

|  |  | Initial Difference | Adjusted Difference | Explained Difference |
|----|----|----|----|----|
| Levels (units) | x1 | 4.544 | 0.971 | 3.573 |
|  | g1 | \- | \- | 2.392 |
|  | g2 | \- | \- | 1.181 |
| Share of Full Effect | x1 | 1.000 | 0.214 | 0.786 |
|  | g1 | \- | \- | 0.526 |
|  | g2 | \- | \- | 0.260 |
| Share of Explained Effect | x1 | \- | \- | 1.000 |
|  | g1 | \- | \- | 0.669 |
|  | g2 | \- | \- | 0.331 |

Groups can also be given as regular expressions:

``` python
gb = fit.decompose(
    decomp_var="x1",
    combine_covariates={"g1": re.compile("x2[1-2]"), "g2": re.compile("x23")},
    reps=10,
    nthreads=1,
    seed=1,
)
gb.tidy()
```

|                    | coefficients | ci_lower | ci_upper | panels                    |
|--------------------|--------------|----------|----------|---------------------------|
| direct_effect      | 4.543596     | 4.404353 | 4.571987 | Levels (units)            |
| full_effect        | 0.970659     | 0.881131 | 1.128399 | Levels (units)            |
| explained_effect   | 3.572937     | 3.275955 | 3.644209 | Levels (units)            |
| unexplained_effect | 0.970659     | 0.881131 | 1.128399 | Levels (units)            |
| g1                 | 2.391730     | 2.240940 | 2.572466 | Levels (units)            |
| g2                 | 1.181207     | 0.995686 | 1.332612 | Levels (units)            |
| direct_effect      | 1.000000     | 1.000000 | 1.000000 | Share of Full Effect      |
| full_effect        | 0.213632     | 0.194710 | 0.256301 | Share of Full Effect      |
| explained_effect   | 0.786368     | 0.743699 | 0.805290 | Share of Full Effect      |
| unexplained_effect | 0.213632     | 0.194710 | 0.256301 | Share of Full Effect      |
| g1                 | 0.526396     | 0.493064 | 0.567890 | Share of Full Effect      |
| g2                 | 0.259972     | 0.223016 | 0.292302 | Share of Full Effect      |
| direct_effect      | 1.271670     | 1.241790 | 1.344994 | Share of Explained Effect |
| full_effect        | 0.271670     | 0.241790 | 0.344994 | Share of Explained Effect |
| explained_effect   | 1.000000     | 1.000000 | 1.000000 | Share of Explained Effect |
| unexplained_effect | 0.271670     | 0.241790 | 0.344994 | Share of Explained Effect |
| g1                 | 0.669402     | 0.627830 | 0.713844 | Share of Explained Effect |
| g2                 | 0.330598     | 0.286156 | 0.372170 | Share of Explained Effect |

## Notes

Requires `lean=False` on all fits, and `store_data=True` when the fit has fixed effects or clustering (including a `cluster` passed here); see [data retention](../reference-guide/model-retention.llms.md). When `combine_covariates` lists only a subset of mediators, unlisted mediators are grouped under `"Other"`. The small bootstrap counts above are for illustration only; use more replications in applied work.

## See Also

[GelbachDecomposition](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md).
