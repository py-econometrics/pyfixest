# pf.panelview()

Access as `pf.panelview(...)` after `import pyfixest as pf`.

``` python
pf.panelview(
    data,
    unit,
    time,
    treat,
    outcome=None,
    collapse_to_cohort=False,
    subsamp=None,
    units_to_plot=None,
    sort_by_timing=False,
    xlab=None,
    ylab=None,
    figsize=(11, 3),
    noticks=False,
    title=None,
    legend=False,
    ax=None,
    xlim=None,
    ylim=None,
)
```

Plot panel treatment status or outcome histories across periods for each unit.

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
ax = pf.panelview(
    data, unit="unit", time="year", treat="treat",
    collapse_to_cohort=True, sort_by_timing=True, title="Treatment timing",
)
ax
```

![](did.visualize.panelview_files/figure-html/cell-2-output-1.png)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | pandas.DataFrame | Panel `DataFrame` containing the variables to plot. | *required* |
| unit | str | Column name identifying panel units. | *required* |
| time | str | Column name identifying calendar periods. | *required* |
| treat | str | Column holding binary treatment status (boolean or 0/1), with no missing values. | *required* |
| outcome | str | Column name of an outcome variable. When provided, plots outcome paths instead of the treatment status matrix. | `None` |
| collapse_to_cohort | bool | If `True`, collapse units with identical treatment paths into cohorts. Cannot be combined with `subsamp` or `units_to_plot` (raises `ValueError`). Defaults to `False`. | `False` |
| subsamp | int | Number of units to sample randomly for display. Defaults to `None` (plot all units). When combined with `units_to_plot` on an outcome plot, sampling runs after filtering to `units_to_plot`. | `None` |
| units_to_plot | list | Unit identifiers to include in the outcome plot. Ignored on the treatment plot unless combined with `collapse_to_cohort=True`, which raises `ValueError`. Defaults to `None` (all units, subject to `subsamp`). | `None` |
| sort_by_timing | bool | If `True`, sort rows (units, or cohorts when `collapse_to_cohort=True`) by first treated period, with never-treated rows last. Applies only to the treatment plot; ignored when `outcome` is given. Defaults to `False`. | `False` |
| xlab | str | Label for the x-axis. When `None`, defaults to `time` on the outcome plot and leaves the label blank on the treatment plot. | `None` |
| ylab | str | Label for the y-axis. When `None`, defaults to `outcome` on the outcome plot and leaves the label blank on the treatment plot. | `None` |
| figsize | tuple | Figure `(width, height)` in inches when `ax` is `None`. Defaults to `(11, 3)`. | `(11, 3)` |
| noticks | bool | If `True`, hide axis ticks on the treatment plot (ignored when `outcome` is given). Defaults to `False`. | `False` |
| title | str | Plot title. When `None`, displays `"Outcome over Time with Treatment Effect"` on the outcome plot and no title on the treatment plot. | `None` |
| legend | bool | Whether to display a legend. Defaults to `False`. | `False` |
| ax | matplotlib.pyplot.Axes | Existing Matplotlib axes to draw on. Defaults to `None` (creates a new figure). | `None` |
| xlim | tuple | Limits for the outcome plot x-axis; ignored on the treatment plot. | `None` |
| ylim | tuple | Limits for the outcome plot y-axis; ignored on the treatment plot. | `None` |

## Returns

| Name | Type                   | Description                          |
|------|------------------------|--------------------------------------|
|      | matplotlib.pyplot.Axes | Axes containing the panel view plot. |

## Examples

To plot outcome histories for selected units:

``` python
pf.panelview(
    data, unit="unit", time="year", treat="treat", outcome="log_earnings",
    units_to_plot=[1, 2, 3], title="Outcome histories",
)
```

![](did.visualize.panelview_files/figure-html/cell-3-output-1.png)

## See Also

[event_study()](../reference/did.estimation.event_study.llms.md) : Estimate static or cohort-specific treatment effects. [Example data](../reference-guide/example-data.llms.md) : Choose a panel dataset. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Inspect timing before estimation.
