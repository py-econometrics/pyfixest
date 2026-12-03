# detect_singletons()

Import with `from pyfixest.core.detect_singletons import detect_singletons`.

``` python
detect_singletons(ids)
```

Detect singletons in a dataset.

This function iterates over the columns of a 2D numpy array representing fixed effects to identify singletons. An observation is considered a singleton if it is the only one in its group (fixed effect identifier).

## Quick example

Each row is an observation, each column a fixed effect. Only the last observation is alone in both of its groups.

``` python
import numpy as np
from pyfixest.core.detect_singletons import detect_singletons

ids = np.array([[0, 0], [0, 0], [1, 1], [1, 1], [2, 2]])
detect_singletons(ids)
```

    array([False, False, False, False,  True])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| ids | np.ndarray | A 2D numpy array representing fixed effects, with a shape of `(n_samples, n_features)`. Elements should be non-negative integers representing fixed effect identifiers. | *required* |

## Returns

| Name | Type | Description |
|----|----|----|
|  | numpy.ndarray | A boolean array of shape `(n_samples,)`, indicating which observations have a singleton. |

## Notes

The algorithm iterates over columns to identify fixed effects. After each column is processed, it updates the record of non-singleton rows. This approach accounts for the possibility that removing an observation in one column can lead to the emergence of new singletons in subsequent columns.

Groups are counted in physical rows, also under frequency weights: a row whose weight exceeds one is still a singleton if it is alone in its group.

The wrapper converts integer inputs to a column-major uint32 working array internally. Callers do not need to choose an input memory layout. Use nonnegative identifiers representable as uint32.

## Examples

Dropping a singleton can create new singletons, so detection cascades across columns. Here all observations are singletons.

``` python
detect_singletons(np.array([[0, 0], [0, 1], [1, 2], [2, 2]]))
```

    array([ True,  True,  True,  True])

## See Also

[feols()](../reference/estimation.api.feols.feols.llms.md) : Control singleton removal with `fixef_rm`. [ModelMatrix](../reference/estimation.state.ModelMatrix.llms.md) : Inspect retained rows and dropped-row counts.
