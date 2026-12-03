# pf.qplot()

Access as `pf.qplot(...)` after `import pyfixest as pf`.

``` python
pf.qplot(models, rename_models=None, figsize=None, ncol=None, nrow=None)
```

Plot coefficient estimates and 95% intervals across fitted quantiles.

## Quick example

Plots the coefficients of a quantile regression across quantiles, the counterpart of `coefplot()` for `quantreg()`.

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.quantreg("Y ~ X1 + X2", data, quantile=[0.1, 0.25, 0.5, 0.75, 0.9])

fig, axes = pf.qplot(fit)
axes[0].set_title("Intercept across quantiles")
fig
```

![](report.qplot_files/figure-html/cell-2-output-1.png)

![](report.qplot_files/figure-html/cell-2-output-2.png)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| models | Quantreg, FixestMulti, or list | A fitted quantile regression (`quantreg()`), a list of them, or a `FixestMulti` of quantile fits. Fits from other estimators raise `TypeError`. | *required* |
| figsize | tuple or None | Figure `(width, height)` in inches. Defaults to `(10, 6)`. | `None` |
| rename_models | dict | Mapping of original model names to display names. Currently has no effect on the plot. | `None` |
| ncol | int | Number of columns of subplots. Default is `None`. Note: cannot be set jointly with nrow argument. | `None` |
| nrow | int | Number of rows of subplots. Default is `None`. Note: cannot be set jointly with ncol argument. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | tuple\[matplotlib.figure.Figure, numpy.ndarray\] | The figure and a flat array of matplotlib Axes, one panel per coefficient (including the intercept when estimated). Any unused axes in the requested grid are hidden. Each panel shows estimates and 95% confidence intervals across fitted quantiles. |

## Examples

See the [quantile regression tutorial](../tutorials/quantile-regression.llms.md) for details.

## See Also

[pf.quantreg()](../reference/estimation.api.quantreg.quantreg.llms.md) : Fit conditional quantiles. [pf.coefplot()](../reference/report.coefplot.llms.md) : Compare coefficients across models. [Quantile regression tutorial](../tutorials/quantile-regression.llms.md) : Estimation and inference examples.
