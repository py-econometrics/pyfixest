# pf.did2s()

Access as `pf.did2s(...)` after `import pyfixest as pf`.

``` python
pf.did2s(data, yname, first_stage, second_stage, treatment, cluster, weights=None)
```

Estimate a difference-in-differences model with Gardner’s two-stage DID2S estimator.

Implements Gardner (2022, [arXiv](https://arxiv.org/abs/2207.05943)): the first stage estimates fixed effects (and any first-stage regressors) on untreated observations, and the second stage regresses the outcome minus those first-stage fitted values on the treatment terms.

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
fit = pf.did2s(
    data, yname="log_earnings",
    first_stage="~ 0 | unit + year",
    second_stage="~ i(rel_year, ref=-1)",
    treatment="treat", cluster="country",
)
fit.tidy().head()
```

|  | Estimate | Std. Error | t value | Pr(\>\|t\|) | 2.5% | 97.5% |
|----|----|----|----|----|----|----|
| Coefficient |  |  |  |  |  |  |
| rel_year::-999 | 6.724466e-09 | 3.080631e-09 | 2.182821 | 0.029286 | 6.790576e-10 | 1.276987e-08 |
| rel_year::-14 | 3.432419e-03 | 3.140417e-02 | 0.109298 | 0.912988 | -5.819489e-02 | 6.505973e-02 |
| rel_year::-13 | -4.366388e-02 | 3.019233e-02 | -1.446191 | 0.148444 | -1.029131e-01 | 1.558532e-02 |
| rel_year::-12 | 1.063816e-02 | 3.039819e-02 | 0.349960 | 0.726444 | -4.901502e-02 | 7.029134e-02 |
| rel_year::-11 | 2.707498e-02 | 3.107107e-02 | 0.871389 | 0.383756 | -3.389864e-02 | 8.804861e-02 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | pd.DataFrame | Panel `DataFrame` containing all variables. | *required* |
| yname | str | Name of the outcome variable. | *required* |
| first_stage | str | First-stage formula starting with `~`, e.g. `"~ 0 | unit + year"`. Must include fixed effects and must not include varying slopes such as `unit[year]`. | *required* |
| second_stage | str | Second-stage formula starting with `~`. Must not contain fixed effects and must not suppress the intercept (`0` or `-1`). | *required* |
| treatment | str | Name of the treatment column, coded as boolean or 0/1 numeric with untreated observations `False` or `0`. The first stage is fitted on untreated observations. | *required* |
| cluster | str | Name of the cluster variable. Inference is fixed at estimation time, and post-estimation `vcov()` updates are rejected. | *required* |
| weights | str | Name of the column in `data` holding analytic observation weights, used in both stages. Defaults to `None` (equal weights). | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | Feols | A fitted [Feols](../reference/estimation.models.feols_.Feols.llms.md) model. |

## Examples

Plot the dynamic effects, or replace the second stage for a pooled effect:

``` python
pf.iplot(fit, coord_flip=False, plot_backend="matplotlib")
pooled = pf.did2s(
    data, yname="log_earnings", first_stage="~ 0 | unit + year",
    second_stage="~ treat", treatment="treat", cluster="country",
)
pooled.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|--------------|-----------|-----------|
| Coefficient |           |            |           |              |           |           |
| treat       | -0.394326 | 0.060052   | -6.566386 | 8.244316e-11 | -0.512168 | -0.276484 |

## See Also

[pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a static or saturated event-study model. [pf.panelview()](../reference/did.visualize.panelview.llms.md) : Inspect treatment timing before fitting. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Compare estimators and event-time plots.
