# CollinearityCheck

Import with `from pyfixest.estimation.state import CollinearityCheck`.

``` python
CollinearityCheck(*, dropped_coef_names, mask, coefnames)
```

Result of one rank check that removes collinear design columns.

Access as `fit.collinearity`. IV fits also expose `fit.collinearity_instruments`.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + f1 | f1", data)
fit.collinearity.dropped_coef_names, fit.collinearity.coefnames
```

    (('f1',), ('X1',))

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| dropped_coef_names | tuple\[str, …\] | Names of the columns removed, in input order. Empty when the design had full rank. | *required* |
| mask | tuple\[bool, …\] | One entry per checked column, `True` where the column was dropped. | *required* |
| coefnames | tuple\[str, …\] | Names of the retained columns, in input order. | *required* |

## Attributes

| Name | Description |
|----|----|
| [fit.collinearity.any_dropped](#pyfixest.estimation.state.CollinearityCheck.any_dropped) | Whether the check removed at least one column. |

### fit.collinearity.any_dropped

Access as `fit.collinearity.any_dropped`.

`any_dropped`

Whether the check removed at least one column.

## Methods

| Method | Purpose |
|----|----|
| [fit.collinearity.select()](#pyfixest.estimation.state.CollinearityCheck.select) | Return `columns` without the columns this check dropped. |

### fit.collinearity.select()

Access as `fit.collinearity.select(...)`.

``` python
fit.collinearity.select(columns)
```

Return `columns` without the columns this check dropped.

The argument must have one column per entry of `mask`, in the same order as the checked matrix. Returns the input unchanged when the design had full rank.
