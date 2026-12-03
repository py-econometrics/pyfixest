# pf.coefplot()

Access as `pf.coefplot(...)` after `import pyfixest as pf`.

``` python
pf.coefplot(
    models,
    alpha=0.05,
    figsize=None,
    yintercept=0,
    xintercept=None,
    rotate_xticks=0,
    title=None,
    coord_flip=True,
    keep=None,
    drop=None,
    exact_match=False,
    plot_backend='lets_plot' if _HAS_LETS_PLOT else 'matplotlib',
    labels=None,
    joint=None,
    seed=None,
    ax=None,
    rename_models=None,
)
```

Plot model coefficients with confidence intervals.

## Quick example

``` python
import io
import pyfixest as pf

data = pf.get_data(seed=1234)
fit1 = pf.feols("Y ~ X1 + X2", data)
fit2 = pf.feols("Y ~ X1 + X2 | f1", data)
fig = pf.coefplot(
    [fit1, fit2],
    keep=["X1", "X2"],
    rename_models={
        fit1.model.model_name: "OLS",
        fit2.model.model_name: "With fixed effects",
    },
    plot_backend="matplotlib",
    figsize=(8, 4),
)
# A file path such as "coefficients.png" can replace this in-memory buffer.
fig.savefig(io.BytesIO(), format="png")
fig
```

![](report.coefplot_files/figure-html/cell-2-output-1.png)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| models | Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list | A fitted model, a list of fitted models, or the `FixestMulti` result of multiple estimation. | *required* |
| figsize | tuple or None | Figure `(width, height)` in pixels for `"lets_plot"` or inches for `"matplotlib"`. Defaults to `(500, 300)` for `"lets_plot"` and `(10, 6)` for `"matplotlib"`. | `None` |
| alpha | float | Significance level; the default `0.05` gives 95% confidence intervals. | `0.05` |
| yintercept | float or None | The value at which to draw a horizontal line on the plot. Default is 0. | `0` |
| xintercept | float or None | The value at which to draw a vertical line on the plot. Default is `None`. | `None` |
| rotate_xticks | float | The angle in degrees to rotate the xticks labels. Default is 0 (no rotation). | `0` |
| title | str | The title of the plot. | `None` |
| coord_flip | bool | Whether to flip the coordinates of the plot. Default is `True`. | `True` |
| keep | str or list of str | Coefficient names or regular-expression patterns to retain, in the requested pattern order. For example, `"X1"` matches names containing `X1` and `"^X"` matches names starting with `X`. `None` retains all coefficients. Set `exact_match=True` to match complete coefficient names. | `None` |
| drop | list \| str \| None | The pattern for excluding coefficient names. You can pass a string (one pattern) or a list (multiple patterns). Syntax is the same as for `keep`. Default is keeping all coefficients. Parameter `keep` and `drop` can be used simultaneously. | `None` |
| exact_match | bool | Whether to use exact match for `keep` and `drop`. Default is `False`. If `True`, the pattern will be matched exactly to the coefficient name instead of using regular expressions. | `False` |
| plot_backend | str | Plotting backend: `"lets_plot"` (default if installed) or `"matplotlib"`. Requesting `"lets_plot"` when it is not installed raises `ImportError`. | `'lets_plot' if _HAS_LETS_PLOT else 'matplotlib'` |
| rename_models | dict | Map original model names (`fit.model.model_name`) to display names. | `None` |
| labels | dict \| None | Dictionary mapping original coefficient names (`fit.coef().index`) to display names, applied after `keep` and `drop`. Interaction terms are also relabeled using the labels of their component variables. | `None` |
| joint | str \| bool \| None | Whether to plot simultaneous confidence intervals instead of pointwise ones. Pass `True` for simultaneous intervals only, `"both"` to overlay simultaneous and pointwise intervals, or `False` / `None` (default) for pointwise intervals only. Simultaneous intervals require a single fitted model (including a one-element list or single-model `FixestMulti`). | `None` |
| seed | int \| None | Random seed used when `joint` is `True` or `"both"`. Defaults to `None`. | `None` |
| ax | matplotlib.axes.Axes | Existing axes for the matplotlib backend; ignored by lets-plot. With `ax`, `figsize` is ignored and the figure that owns `ax` is returned. If `None`, creates a new figure and axes. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec | A matplotlib Figure for `plot_backend="matplotlib"`, or a lets-plot plot specification for `plot_backend="lets_plot"`. Save a matplotlib result with `fig.savefig(...)`; use `lets_plot.ggsave(plot, ...)` for a lets-plot result. |

## Examples

For simultaneous confidence intervals, plot one fitted model and set a seed:

``` python
pf.coefplot(fit1, joint="both", seed=1234, plot_backend="matplotlib")
```

![](report.coefplot_files/figure-html/cell-3-output-1.png)

## See Also

[iplot()](../reference/report.iplot.llms.md) : Plot only coefficients created by `i()`. [qplot()](../reference/report.qplot.llms.md) : Plot coefficient paths across quantiles. [Fitted models](../reference-guide/fitted-models.llms.md) : Inspect and compare fitted models.
