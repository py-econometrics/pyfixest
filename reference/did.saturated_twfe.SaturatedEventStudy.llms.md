# SaturatedEventStudy

Access as `pf.SaturatedEventStudy` after `import pyfixest as pf`.

``` python
SaturatedEventStudy(
    data,
    yname,
    idname,
    tname,
    gname,
    att=True,
    cluster=None,
    xfml=None,
    display_warning=True,
)
```

Saturated event study with cohort-specific effect curves.

Use [event_study()](../reference/did.estimation.event_study.llms.md) with `estimator="saturated"` to obtain a fitted `Feols` model. That fit has `event_study_design` and the additional operations documented here: `aggregate()`, `iplot()`, `iplot_aggregate()`, and `test_treatment_heterogeneity()`.

## Quick example

Fit a saturated event study with `event_study(..., estimator="saturated")` and aggregate the cohort curves by event time:

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)

fit = pf.event_study(
    data,
    yname="log_earnings",
    idname="unit",
    tname="year",
    gname="g",
    estimator="saturated",
)
fit.aggregate().head()
```

|        | Estimate | Std. Error | t value  | Pr(\>\|t\|) | 2.5%      | 97.5%    |
|--------|----------|------------|----------|-------------|-----------|----------|
| period |          |            |          |             |           |          |
| -14.0  | 0.123087 | 0.085012   | 1.447873 | 0.147653    | -0.043534 | 0.289707 |
| -13.0  | 0.101745 | 0.075387   | 1.349636 | 0.177133    | -0.046011 | 0.249501 |
| -12.0  | 0.19095  | 0.062405   | 3.059834 | 0.002215    | 0.068638  | 0.313262 |
| -11.0  | 0.197096 | 0.058131   | 3.390564 | 0.000697    | 0.083162  | 0.31103  |
| -10.0  | 0.157709 | 0.056643   | 2.784281 | 0.005365    | 0.046691  | 0.268726 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | pandas.DataFrame | Panel data; the public `event_study()` entry point documents the columns. | *required* |
| yname | str | Outcome, unit, numeric period, and first-treatment-period columns. Never-treated units use `gname=0`. | *required* |
| idname | str | Outcome, unit, numeric period, and first-treatment-period columns. Never-treated units use `gname=0`. | *required* |
| tname | str | Outcome, unit, numeric period, and first-treatment-period columns. Never-treated units use `gname=0`. | *required* |
| gname | str | Outcome, unit, numeric period, and first-treatment-period columns. Never-treated units use `gname=0`. | *required* |
| att | bool | The `att` argument passed to `event_study()`, recorded in the design. | `True` |
| cluster | str | Clustering variable. `event_study()` defaults this to `idname`. | `None` |
| xfml | str | Formula for additional regressors, e.g. `"X1 + X2"`, added to the saturated event-study regression. | `None` |
| display_warning | bool | Display the beta-status warning. Default is `True`. | `True` |

## Notes

Fits a fully saturated event study that interacts every treatment cohort with every event time. Each cohort has its own set of event time effects, which avoids the comparisons between already-treated units that bias static two-way fixed effects under heterogeneous treatment effects (Sun and Abraham 2021, [Journal of Econometrics](https://doi.org/10.1016/j.jeconom.2020.09.006)).

## Examples

`iplot_aggregate()` plots the aggregated effects.

``` python
fit.iplot_aggregate()
```

![](did.saturated_twfe.SaturatedEventStudy_files/figure-html/cell-3-output-1.png)

## See Also

[pf.event_study()](../reference/did.estimation.event_study.llms.md) : Public estimation function. [EventStudyDesign](../reference/did.saturated_twfe.EventStudyDesign.llms.md) : Design retained by the fitted model. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Cohort curves and aggregation.

## Methods

| Method | Purpose |
|----|----|
| [fit.iplot()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.iplot) | Plot one event-time curve per cohort with pointwise 95% confidence intervals. |
| [fit.tidy()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.tidy) | Return the coefficient table of the underlying saturated `Feols` fit. |
| [fit.summary()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.summary) | Print the model summary of the underlying saturated `Feols` fit. |
| [fit.aggregate()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.aggregate) | Aggregate cohort-specific event-study estimates by event time. |
| [fit.iplot_aggregate()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.iplot_aggregate) | Plot the aggregated event-study estimates. |
| [fit.test_treatment_heterogeneity()](#pyfixest.did.saturated_twfe.SaturatedEventStudy.test_treatment_heterogeneity) | Wald test on post-treatment cohort-specific event-study coefficients. |

### fit.iplot()

Access as `fit.iplot(...)`.

``` python
fit.iplot()
```

Plot one event-time curve per cohort with pointwise 95% confidence intervals.

#### Returns

| Name | Type | Description                                      |
|------|------|--------------------------------------------------|
|      | None | Displays a Matplotlib figure using `plt.show()`. |

#### See Also

[SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md) : Overview and example. [pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a saturated event study with `estimator="saturated"`.

### fit.tidy()

Access as `fit.tidy(...)`.

``` python
fit.tidy()
```

Return the coefficient table of the underlying saturated `Feols` fit.

### fit.summary()

Access as `fit.summary(...)`.

``` python
fit.summary()
```

Print the model summary of the underlying saturated `Feols` fit.

### fit.aggregate()

Access as `fit.aggregate(...)`.

``` python
fit.aggregate(agg='period', weighting='shares')
```

Aggregate cohort-specific event-study estimates by event time.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| agg | str | Aggregation dimension. Only `"period"` (default) is supported, aggregating cohort-specific effects by event time. | `'period'` |
| weighting | str | Weighting scheme. Only `"shares"` (default) is supported: each cohort is weighted by its share of ever-treated observations at that event time (Sun and Abraham 2021). | `'shares'` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | Aggregated estimate per event time, with standard error, t-value, p-value, and 95% confidence interval bounds. |

#### See Also

[SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md) : Overview and example. [pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a saturated event study with `estimator="saturated"`.

### fit.iplot_aggregate()

Access as `fit.iplot_aggregate(...)`.

``` python
fit.iplot_aggregate(agg='period', weighting='shares')
```

Plot the aggregated event-study estimates.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| agg | str | Aggregation dimension. Only `"period"` (default) is supported, aggregating cohort-specific effects by event time. | `'period'` |
| weighting | str | Weighting scheme. Only `"shares"` (default) is supported: each cohort is weighted by its share of ever-treated observations at that event time (Sun and Abraham 2021). | `'shares'` |

#### Returns

| Name | Type | Description                                      |
|------|------|--------------------------------------------------|
|      | None | Displays a Matplotlib figure using `plt.show()`. |

#### See Also

[SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md) : Overview and example. [pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a saturated event study with `estimator="saturated"`.

### fit.test_treatment_heterogeneity()

Access as `fit.test_treatment_heterogeneity(...)`.

``` python
fit.test_treatment_heterogeneity()
```

Wald test on post-treatment cohort-specific event-study coefficients.

Tests the joint null that all cohort-specific coefficients at event times greater than `0` equal zero (event time `0` is excluded). Despite its name, this tests whether post-treatment effects are jointly zero, not whether effects are equal across cohorts (for equal-cohort testing, see Lal 2025, [arXiv](https://arxiv.org/abs/2503.05125)).

#### Returns

| Name | Type     | Description                                              |
|------|----------|----------------------------------------------------------|
|      | WaldTest | Chi-squared statistic of the joint test and its p-value. |

#### See Also

[SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md) : Overview and example. [pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a saturated event study with `estimator="saturated"`.
