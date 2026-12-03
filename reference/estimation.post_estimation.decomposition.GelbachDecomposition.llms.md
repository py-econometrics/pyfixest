# GelbachDecomposition

Import with `from pyfixest.estimation.post_estimation.decomposition import GelbachDecomposition`.

Fitted Gelbach decomposition returned by `fit.decompose()`.

Construct this object through `fit.decompose(decomp_var="X", ...)` on a supported OLS fit rather than instantiating it directly.

The Gelbach decomposition accounts for the change in a focal coefficient between a short model and the original long model, assigning a contribution to each omitted regressor (or group) so the contributions sum to the short-minus-long difference. This is an algebraic decomposition and does not by itself establish causal mediation. Inspect the results with `gb.tidy()`, `gb.etable()`, or `gb.coefplot()`.

## Quick example

``` python
import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

fit = pf.feols("y ~ x1 + x21 + x22 + x23", gelbach_data(nobs=200))
gb = fit.decompose(decomp_var="x1", only_coef=True)
gb.tidy(panels="levels")
```

|                    | coefficients | panels         |
|--------------------|--------------|----------------|
| effect             |              |                |
| direct_effect      | 4.543596     | Levels (units) |
| full_effect        | 0.970659     | Levels (units) |
| explained_effect   | 3.572937     | Levels (units) |
| unexplained_effect | 0.970659     | Levels (units) |
| x21                | 1.937343     | Levels (units) |
| x22                | 0.454387     | Levels (units) |
| x23                | 1.181207     | Levels (units) |

## Attributes

| Name | Type | Description |
|----|----|----|
| results | GelbachResults | Stored as `gb.results`. `direct_effect` is the short-model coefficient, `full_effect` is the long-model coefficient, and `explained_effect` sums the mediator contributions (equal to short minus long), so `unexplained_effect` equals the long coefficient up to numerical tolerance. These field names are historical. |

## Notes

The `share_full` panel divides by the short-model coefficient despite its label `"Share of Full Effect"`, while `share_explained` divides by `explained_effect`; a zero denominator produces `NaN` shares. Percentile bootstrap intervals are computed when `only_coef=False`.

Follows Gelbach (2016), “When do covariates matter? And which ones, and how much?”, *Journal of Labor Economics* 34(2), 509-543, [doi:10.1086/683668](https://doi.org/10.1086/683668). Initial implementation by [Apoorva Lal](https://gist.github.com/apoorvalal/e7dc9f3e52dcd9d51854b28b3e8a7ba4).

## See Also

[fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md), [regression decomposition guide](../how-to/regression_decomposition.llms.md), [working with fitted models](../reference-guide/fitted-models.llms.md).

## Methods

| Method | Purpose |
|----|----|
| [decomposition.tidy()](#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.tidy) | Return decomposition estimates and optional bootstrap intervals. |
| [decomposition.etable()](#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.etable) | Create a formatted decomposition table with optional share panels. |
| [decomposition.coefplot()](#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.coefplot) | Display a waterfall plot of the coefficient decomposition. |

### decomposition.tidy()

Access as `decomposition.tidy(...)`.

``` python
decomposition.tidy(alpha=0.05, panels='all')
```

Return decomposition estimates and optional bootstrap intervals.

#### Quick example

``` python
import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

fit = pf.feols("y ~ x1 + x21 + x22 + x23", gelbach_data(nobs=200))
gb = fit.decompose(decomp_var="x1", only_coef=True)
gb.tidy(panels="levels")
```

|                    | coefficients | panels         |
|--------------------|--------------|----------------|
| effect             |              |                |
| direct_effect      | 4.543596     | Levels (units) |
| full_effect        | 0.970659     | Levels (units) |
| explained_effect   | 3.572937     | Levels (units) |
| unexplained_effect | 0.970659     | Levels (units) |
| x21                | 1.937343     | Levels (units) |
| x22                | 0.454387     | Levels (units) |
| x23                | 1.181207     | Levels (units) |

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| alpha | float | Significance level for percentile bootstrap intervals (`1 - alpha` coverage), between 0 and 1. Defaults to `0.05` and is ignored when `only_coef=True`. | `0.05` |
| panels | str | `"all"` (default), `"levels"`, `"share_full"`, or `"share_explained"` (full panel labels are also accepted). `"share_full"` divides by the short-model coefficient; `"share_explained"` divides by `explained_effect`. | `'all'` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.DataFrame | A DataFrame indexed by `effect` (the four core effects followed by the mediators) with columns `coefficients` and `panels`, plus `ci_lower` and `ci_upper` when bootstrap inference was run. With `panels="all"`, the three panels are stacked in order (levels, shares of the short-model coefficient, shares of `explained_effect`) and the effect index repeats across panels. Shares are fractions, not percentages. |

#### See Also

[fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md), [regression decomposition guide](../how-to/regression_decomposition.llms.md).

### decomposition.etable()

Access as `decomposition.etable(...)`.

``` python
decomposition.etable(
    panels='all',
    caption=None,
    column_heads=None,
    panel_heads=None,
    rgroup_sep=None,
    add_notes=None,
    **kwargs,
)
```

Create a formatted decomposition table with optional share panels.

#### Quick example

``` python
import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

fit = pf.feols("y ~ x1 + x21 + x22 + x23", gelbach_data(nobs=200))
gb = fit.decompose(decomp_var="x1", only_coef=True)
gb.etable(type="df", panels="levels")
```

|  |  | Initial Difference | Adjusted Difference | Explained Difference |
|----|----|----|----|----|
| Levels (units) | x1 | 4.544 | 0.971 | 3.573 |
|  | x21 | \- | \- | 1.937 |
|  | x22 | \- | \- | 0.454 |
|  | x23 | \- | \- | 1.181 |

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| panels | str or list\[str\] | `"all"` (default), `"levels"`, `"share_full"`, or `"share_explained"`, or a list of those short names. See `tidy()` for the share denominators. | `'all'` |
| caption | str | Table caption; default `None`. | `None` |
| column_heads | list\[str\] | Three display headings for short-model coefficient, long-model coefficient, and explained effect, in that order. `None` uses `"Initial Difference"`, `"Adjusted Difference"`, and `"Explained Difference"`. | `None` |
| panel_heads | list\[str\] | Replacement panel labels, one per displayed panel; default `None`. | `None` |
| rgroup_sep | str | Row-group separator passed to `MTable`. `None` uses `"t"`; choices include `"tb"`, `"t"`, `"b"`, and `""`. | `None` |
| add_notes | str | Text appended to the generated table notes; default `None`. | `None` |
| \*\*kwargs |  | Formatting arguments passed to `maketables.MTable`, such as `digits`. `type` selects output: `"gt"` (default), `"df"`, `"tex"`, `"html"`, or `"md"`. Unrecognized types fall back to `"gt"`. | `{}` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | object | `"gt"` returns a Great Tables object; `"df"` returns a formatted `DataFrame`; `"tex"` and `"html"` return the corresponding `MTable` output; `"md"` prints Markdown and returns `None`. Confidence intervals use the default 95% coverage when bootstrap inference was run. |

#### Examples

``` python
gb.etable(type="df", column_heads=["Short model", "Long model", "Change"])
```

|                           |     | Short model | Long model | Change |
|---------------------------|-----|-------------|------------|--------|
| Levels (units)            | x1  | 4.544       | 0.971      | 3.573  |
|                           | x21 | \-          | \-         | 1.937  |
|                           | x22 | \-          | \-         | 0.454  |
|                           | x23 | \-          | \-         | 1.181  |
| Share of Full Effect      | x1  | 1.000       | 0.214      | 0.786  |
|                           | x21 | \-          | \-         | 0.426  |
|                           | x22 | \-          | \-         | 0.100  |
|                           | x23 | \-          | \-         | 0.260  |
| Share of Explained Effect | x1  | \-          | \-         | 1.000  |
|                           | x21 | \-          | \-         | 0.542  |
|                           | x22 | \-          | \-         | 0.127  |
|                           | x23 | \-          | \-         | 0.331  |

#### See Also

[decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md), [regression decomposition guide](../how-to/regression_decomposition.llms.md).

### decomposition.coefplot()

Access as `decomposition.coefplot(...)`.

``` python
decomposition.coefplot(
    annotate_shares=True,
    title=None,
    figsize=None,
    keep=None,
    drop=None,
    exact_match=False,
    labels=None,
    notes=None,
)
```

Display a waterfall plot of the coefficient decomposition.

Displays the short- and long-model coefficients and the mediator/group contributions; a spanner shows the sum of the displayed contributions.

#### Quick example

``` python
import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

fit = pf.feols("y ~ x1 + x21 + x22 + x23", gelbach_data(nobs=200))
gb = fit.decompose(decomp_var="x1", only_coef=True)
gb.coefplot(labels={"x21": "Education", "x22": "Experience", "x23": "Age"})
```

![](estimation.post_estimation.decomposition.GelbachDecomposition_files/figure-html/cell-6-output-1.png)

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| annotate_shares | bool | Annotate percentage shares of the short-model coefficient and explained effect; default `True`. | `True` |
| title | str | Plot title; `None` builds a title from the dependent variable and `decomp_var`. | `None` |
| figsize | tuple\[int, int\] | Matplotlib figure `(width, height)` in inches; `None` uses `(12, 8)`. | `None` |
| keep | list\[str\] or str | Patterns selecting mediator names before relabeling; default `None` keeps all. Regular expressions are used unless `exact_match=True`. | `None` |
| drop | list\[str\] or str | Patterns excluding mediator names after `keep` and before relabeling; default `None` excludes none. Excluded mediators are omitted from both the bars and the spanner total. | `None` |
| exact_match | bool | Use exact names for `keep` and `drop` instead of regex; default `False`. | `False` |
| labels | dict\[str, str\] | Display names keyed by original mediator names, applied after filtering. | `None` |
| notes | str | Text below the chart. When `None`, adds a share-legend note if `annotate_shares=True` and omits notes otherwise. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | None | Displays the Matplotlib waterfall plot via `plt.show()` and returns `None`. |

#### See Also

[decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md), [regression decomposition guide](../how-to/regression_decomposition.llms.md).
