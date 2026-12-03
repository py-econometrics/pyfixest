# pf.wyoung()

Access as `pf.wyoung(...)` after `import pyfixest as pf`.

``` python
pf.wyoung(models, param, reps, seed, sampling_method='wild-bootstrap')
```

Compute Westfall-Young adjusted p-values for multiple testing.

Tests `param = 0` across all supplied models using resampled statistics from `wildboottest()` (`sampling_method="wild-bootstrap"`, default) or `ritest()` (`sampling_method="ri"`). Each model must support the chosen resampling procedure:

- `"wild-bootstrap"`: unweighted `Feols` fits without varying slopes or DiD wrappers (`Feiv`, `Fepois`, `Feglm`, `Quantreg`, varying-slope, `did2s()`, and weighted fits raise `NotImplementedError`).
- `"ri"`: unweighted `Feols` fits (without IV, varying slopes, or DiD wrappers) and unweighted `Fepois` fits (`Feiv`, other `Feglm` fits, `Quantreg`, and weighted fits raise `NotImplementedError`).

## Quick example

``` python
import pyfixest as pf

data = pf.get_data().dropna()
fit1 = pf.feols("Y ~ X1", data=data)
fit2 = pf.feols("Y ~ X1 + X2", data=data)
pf.wyoung([fit1, fit2], param="X1", reps=999, seed=123)
```

|                | est0       | est1       |
|----------------|------------|------------|
| Estimate       | -1.001930  | -0.995197  |
| Std. Error     | 0.084823   | 0.082194   |
| t value        | -11.811964 | -12.107957 |
| Pr(\>\|t\|)    | 0.000000   | 0.000000   |
| 2.5%           | -1.168383  | -1.156490  |
| 97.5%          | -0.835476  | -0.833904  |
| WY Pr(\>\|t\|) | 0.000000   | 0.000000   |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| models | (Feols, Fepois, list or FixestMulti) | A fitted model, a list of fitted models, or a `FixestMulti` container. | *required* |
| param | str | Coefficient name present in every model. Each hypothesis tests that coefficient against zero; the family contains one test per model. | *required* |
| reps | int | Number of bootstrap replications (`"wild-bootstrap"`) or random permutations (`"ri"`). If `reps` exceeds `2 ** n_clusters`, the wild bootstrap enumerates all `2 ** n_clusters` sign vectors and warns. | *required* |
| seed | int | Random seed shared across models to preserve dependence between tests. | *required* |
| sampling_method | str | Resampling procedure: `"wild-bootstrap"` (default) or `"ri"` (randomization inference). | `'wild-bootstrap'` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | Statistics as rows and models as columns `est0`, `est1`, … in input order. Includes the ordinary coefficient-table rows and an additional `WY Pr(>|t|)` row containing Westfall-Young adjusted p-values. |

## Notes

Use compatible observations, row order, and one-way cluster variables across models; `wyoung()` does not align samples automatically. Wild bootstrap requires the optional `wildboottest` package and supports at most one cluster variable. With `sampling_method="ri"`, `param` is the variable permuted by `fit.ritest()`, so that assignment mechanism must match the study design.

Both resampling procedures require retained model data (see [data retention](../reference-guide/model-retention.llms.md)). With `sampling_method="ri"`, permutation draws are stored on each fit’s `ritest_statistics` attribute. Only p-values are adjusted; coefficient estimates and confidence intervals are left unchanged.

## See Also

[pf.bonferroni()](../reference/estimation.post_estimation.multcomp.bonferroni.llms.md) and [pf.rwolf()](../reference/estimation.post_estimation.multcomp.rwolf.llms.md). [fit.wildboottest()](../reference/estimation.models.feols_.Feols.wildboottest.llms.md) and [fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md) document the underlying resampling procedures.
