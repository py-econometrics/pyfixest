# LPDID

Import with `from pyfixest.did.lpdid import LPDID`.

Fitted local-projections difference-in-differences model returned by `pf.lpdid()`.

Unlike `event_study()` and `did2s()`, `lpdid()` does not return a `Feols` fit. Inspect the results with `fit.tidy()`, `fit.summary()`, and `fit.iplot()`; general `Feols` post-estimation methods (predictions, retained-data attributes, and variance-covariance updates) are unavailable, and `fit.vcov()` is an unimplemented stub.

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
fit = pf.lpdid(
    data, yname="log_earnings", idname="unit", tname="year", gname="g",
    pre_window=-3, post_window=3, att=False,
)
fit.tidy()
```

|  | Estimate | Std. Error | t value | Pr(\>\|t\|) | 2.5% | 97.5% | N |
|----|----|----|----|----|----|----|----|
| Coefficient |  |  |  |  |  |  |  |
| time_to_treatment::-3 | 0.036991 | 0.028223 | 1.310663 | 1.963401e-01 | -0.019787 | 0.093769 | 489.0 |
| time_to_treatment::-2 | -0.001960 | 0.024890 | -0.078745 | 9.375694e-01 | -0.052032 | 0.048112 | 537.0 |
| time_to_treatment::0 | -0.091130 | 0.027974 | -3.257673 | 2.089454e-03 | -0.147407 | -0.034854 | 585.0 |
| time_to_treatment::1 | -0.148491 | 0.035202 | -4.218286 | 1.113002e-04 | -0.219307 | -0.077674 | 537.0 |
| time_to_treatment::2 | -0.189818 | 0.031224 | -6.079140 | 2.042724e-07 | -0.252633 | -0.127002 | 489.0 |
| time_to_treatment::3 | -0.272347 | 0.038590 | -7.057515 | 6.686622e-09 | -0.349979 | -0.194714 | 441.0 |

## Notes

The coefficient table contains `Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`, `2.5%`, `97.5%`, and `N` (observations used in each local projection). For a dynamic model, rows are indexed by event time as `time_to_treatment::<h>` with event time `-1` omitted as the reference; a pooled ATT has one row.

## See Also

[pf.lpdid()](../reference/did.estimation.lpdid.llms.md) : Arguments and pooled or dynamic examples. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Estimator selection and interpretation.

## Methods

| Method | Purpose |
|----|----|
| [fit.iplot()](#pyfixest.did.lpdid.LPDID.iplot) | Create coefficient plots. |
| [fit.tidy()](#pyfixest.did.lpdid.LPDID.tidy) | Return the coefficient table as a pandas `DataFrame`. |
| [fit.summary()](#pyfixest.did.lpdid.LPDID.summary) | Return the coefficient table as a pandas `DataFrame`. |

### fit.iplot()

Access as `fit.iplot(...)`.

``` python
fit.iplot(
    alpha=0.05,
    figsize=None,
    yintercept=None,
    xintercept=None,
    rotate_xticks=0,
    title='LPDID Event Study Estimate',
    coord_flip=False,
    plot_backend='lets_plot' if _HAS_LETS_PLOT else 'matplotlib',
)
```

Create coefficient plots.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| alpha | float | Must be `0.05` (the default); the plot reads the stored `2.5%` and `97.5%` columns and other values raise `KeyError`. | `0.05` |
| figsize | tuple\[int, int\] | Figure `(width, height)` in pixels for `"lets_plot"` or inches for `"matplotlib"`. Defaults to `(500, 300)` for `"lets_plot"` and `(10, 6)` for `"matplotlib"`. | `None` |
| yintercept | float | Value at which to draw a horizontal reference line on the y-axis. Defaults to `None`. | `None` |
| xintercept | float | Value at which to draw a vertical reference line on the x-axis. Defaults to `None`. | `None` |
| rotate_xticks | int | Rotation angle for x-axis tick labels. Defaults to 0. | `0` |
| title | str | Title of the plot. | `'LPDID Event Study Estimate'` |
| coord_flip | bool | Whether to flip the coordinates of the plot. Defaults to `False`. | `False` |
| plot_backend | str | `"lets_plot"` if installed, otherwise `"matplotlib"`. | `'lets_plot' if _HAS_LETS_PLOT else 'matplotlib'` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec | Figure for the matplotlib backend or plot specification for lets-plot, showing coefficient estimates with confidence intervals. Save with `fig.savefig(...)` or `lets_plot.ggsave(plot, ...)`, respectively. |

#### See Also

[LPDID](../reference/did.lpdid.LPDID.llms.md) : Fitted coefficient table and example. [iplot()](../reference/report.iplot.llms.md) : Plot `i()` terms from `Feols` fits.

### fit.tidy()

Access as `fit.tidy(...)`.

``` python
fit.tidy()
```

Return the coefficient table as a pandas `DataFrame`.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.DataFrame | Estimates, standard errors, t statistics, p values, 95% confidence limits, and N; dynamic rows are indexed by event time. The stored table itself is returned, so copy it before changing it. |

#### See Also

[LPDID](../reference/did.lpdid.LPDID.llms.md) : Result structure and executable example.

### fit.summary()

Access as `fit.summary(...)`.

``` python
fit.summary()
```

Return the coefficient table as a pandas `DataFrame`.

Unlike `pf.summary()`, this method returns a table rather than printing.

#### Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.DataFrame | The same stored coefficient table returned by `fit.tidy()`. |

#### See Also

[LPDID](../reference/did.lpdid.LPDID.llms.md) : Result structure and executable example.
