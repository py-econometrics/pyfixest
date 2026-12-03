# pf.lpdid()

Access as `pf.lpdid(...)` after `import pyfixest as pf`.

``` python
pf.lpdid(
    data,
    yname,
    idname,
    tname,
    gname,
    vcov=None,
    pre_window=None,
    post_window=None,
    never_treated=0,
    att=True,
    xfml=None,
)
```

Estimate a difference-in-differences or event-study model via local projections.

Implements the local projections approach of Dube, Girardi, Jordà, and Taylor (2023, [NBER Working Paper 31184](https://www.nber.org/papers/w31184)).

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
fit = pf.lpdid(
    data, yname="log_earnings", idname="unit", tname="year", gname="g",
    vcov={"CRV1": "country"}, pre_window=-3, post_window=3, att=False,
)
fit.tidy()
fit.iplot(plot_backend="matplotlib", coord_flip=False)
```

![](did.estimation.lpdid_files/figure-html/cell-2-output-1.png)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | DataFrame | Panel `DataFrame` containing all variables. | *required* |
| yname | str | Name of the outcome variable. | *required* |
| idname | str | Name of the panel unit column. | *required* |
| tname | str | Name of the calendar period column. | *required* |
| gname | str | Unit-specific first treated period. | *required* |
| vcov | (str, dict) | Variance estimator to use. Defaults to `{"CRV1": idname}`. Options include `"iid"`, `"hetero"`, or a cluster dict such as `{"CRV1": idname}`. | `None` |
| pre_window | int | Earliest event time to estimate, as a negative integer (for example, `pre_window=-20` estimates event times `-20` through `-2`, with `-1` as the reference). Must match an observed event time. Defaults to the minimum event time in the data. Unused when `att=True` (still validated against observed event times). | `None` |
| post_window | int | Latest event time to estimate, as a non-negative integer (for example, `post_window=20` estimates event times `0` through `20`, or the pooled ATT over those horizons when `att=True`). Must match an observed event time. Defaults to the maximum event time in the data. | `None` |
| never_treated | int | Value in `gname` marking never-treated units. Defaults to `0`. | `0` |
| att | bool | If `True` (default), estimate a single pooled ATT over event times `0` through `post_window`. If `False`, estimate one coefficient per event time from `pre_window` through `post_window`. | `True` |
| xfml | str | Formula for additional regressors, e.g. `"X1 + X2"`, added to every local projection model. Defaults to `None`. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | LPDID | A fitted [LPDID](../reference/did.lpdid.LPDID.llms.md) model. Call `tidy()` for the coefficient table and `iplot()` to plot the estimates. |

## Examples

For a pooled effect over event times 0 through 3:

``` python
pooled = pf.lpdid(
    data, yname="log_earnings", idname="unit", tname="year", gname="g",
    vcov={"CRV1": "country"}, post_window=3, att=True,
)
pooled.tidy()
```

|            | Estimate  | Std. Error | t value   | Pr(\>\|t\|) | 2.5%     | 97.5%     | N     |
|------------|-----------|------------|-----------|-------------|----------|-----------|-------|
| treat_diff | -0.182152 | 0.052023   | -3.501386 | 0.017259    | -0.31588 | -0.048423 | 441.0 |

## See Also

[pf.event_study()](../reference/did.estimation.event_study.llms.md) : Fit a static or saturated event-study model. [pf.panelview()](../reference/did.visualize.panelview.llms.md) : Inspect treatment timing before fitting. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Compare estimators and event-time plots.
