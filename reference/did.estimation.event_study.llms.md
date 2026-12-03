# pf.event_study()

Access as `pf.event_study(...)` after `import pyfixest as pf`.

``` python
pf.event_study(
    data,
    yname,
    idname,
    tname,
    gname,
    xfml=None,
    cluster=None,
    estimator='twfe',
    att=True,
)
```

Estimate a difference-in-differences or event-study model.

Supports three estimators: `"twfe"` for two-way fixed effects, `"did2s"` for Gardner’s (2022, [arXiv](https://arxiv.org/abs/2207.05943)) two-stage estimator, and `"saturated"` for the cohort-interacted event study of Sun and Abraham (2021, [Journal of Econometrics](https://doi.org/10.1016/j.jeconom.2020.09.006)).

`"twfe"` and `"did2s"` fit a static model with a single `is_treated` coefficient, whereas `"saturated"` fits one coefficient per cohort and event time. For a dynamic DID2S event study, call [pf.did2s()](../reference/did.estimation.did2s.llms.md) directly.

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
fit = pf.event_study(
    data, yname="log_earnings", idname="unit", tname="year", gname="g",
    estimator="twfe",
)
fit.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|--------------|-----------|-----------|
| Coefficient |           |            |           |              |           |           |
| is_treated  | -0.297665 | 0.035607   | -8.359753 | 7.437340e-11 | -0.369296 | -0.226033 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | DataFrame | Panel `DataFrame` containing all variables. | *required* |
| yname | str | Name of the outcome variable. | *required* |
| idname | str | Name of the panel unit column. | *required* |
| tname | str | Name of the calendar period column. | *required* |
| gname | str | Unit-specific first treated period on the same numeric scale as `tname`, with `0` for never-treated units. Use consecutive integer periods (such as calendar years) so that `tname - gname` equals event time. | *required* |
| xfml | str | Formula for additional regressors, e.g. `"X1 + X2"`. Defaults to `None`. Used by every estimator. | `None` |
| cluster | str | Name of the cluster variable. Defaults to `idname` when `None`. With `estimator="did2s"`, inference is fixed at estimation time and post-estimation `vcov()` updates are rejected. | `None` |
| estimator | str | Estimator to use: `"twfe"` (default), `"did2s"`, or `"saturated"`. | `'twfe'` |
| att | bool | Defaults to `True`. Currently has no effect: every estimator ignores it, and `att=False` does not produce an event study with leads and lags. | `True` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | Feols | A fitted [Feols](../reference/estimation.models.feols_.Feols.llms.md) model. With `estimator="saturated"`, the fit also carries [EventStudyDesign](../reference/did.saturated_twfe.EventStudyDesign.llms.md) as `fit.event_study_design` and exposes `aggregate()`, `iplot_aggregate()`, `iplot()`, and `test_treatment_heterogeneity()`. |

## Examples

For cohort-specific event-time curves, choose the saturated estimator:

``` python
fit_saturated = pf.event_study(
    data, yname="log_earnings", idname="unit", tname="year", gname="g",
    estimator="saturated",
)
fit_saturated.aggregate().head()
```

|        | Estimate | Std. Error | t value  | Pr(\>\|t\|) | 2.5%      | 97.5%    |
|--------|----------|------------|----------|-------------|-----------|----------|
| period |          |            |          |             |           |          |
| -14.0  | 0.123087 | 0.085012   | 1.447873 | 0.147653    | -0.043534 | 0.289707 |
| -13.0  | 0.101745 | 0.075387   | 1.349636 | 0.177133    | -0.046011 | 0.249501 |
| -12.0  | 0.19095  | 0.062405   | 3.059834 | 0.002215    | 0.068638  | 0.313262 |
| -11.0  | 0.197096 | 0.058131   | 3.390564 | 0.000697    | 0.083162  | 0.31103  |
| -10.0  | 0.157709 | 0.056643   | 2.784281 | 0.005365    | 0.046691  | 0.268726 |

## See Also

[pf.did2s()](../reference/did.estimation.did2s.llms.md) : Fit a dynamic or pooled two-stage DiD model directly. [pf.panelview()](../reference/did.visualize.panelview.llms.md) : Inspect treatment timing before fitting. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Compare estimators and event-time plots.
