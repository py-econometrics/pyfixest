# GelbachResults

Import with `from pyfixest.estimation.post_estimation.decomposition import GelbachResults`.

``` python
GelbachResults(
    direct_effect,
    full_effect,
    explained_effect,
    unexplained_effect,
    mediator_effects,
)
```

Coefficient decomposition and mediator contributions returned by Gelbach estimation.

Stored on `gb.results` after calling `gb = fit.decompose(...)`. Field names are historical: `direct_effect` is the focal coefficient in the short model, while `full_effect` is its coefficient in the long model.

## Attributes

| Name | Type | Description |
|----|----|----|
| direct_effect | float | Focal coefficient in the short model (including `x1_vars` if supplied). |
| full_effect | float | Focal coefficient in the long model with all regressors. |
| explained_effect | float | Sum of mediator/group contributions, equal to the short-minus-long coefficient change. |
| unexplained_effect | float | `direct_effect - explained_effect`, equal to the long-model coefficient up to numerical tolerance. |
| mediator_effects | dict\[str, float\] | Contributions keyed by regressor or group name. |
| absolute | dict\[str, float\] | The four core effects followed by mediator contributions, in coefficient units. |
| relative_to_explained | dict\[str, float\] | All effects divided by `explained_effect`; all `NaN` when it is zero. |
| relative_to_direct | dict\[str, float\] | All effects divided by the short-model coefficient (`direct_effect`); all `NaN` when it is zero. |
| all_effect_names | list\[str\] | Core effect names followed by mediator names, in dictionary order. |

## See Also

[GelbachDecomposition](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md), [fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md).

## Methods

| Method | Purpose |
|----|----|
| [decomposition.results.to_dict()](#pyfixest.estimation.post_estimation.decomposition.GelbachResults.to_dict) | Return absolute or normalized decomposition effects as a dictionary. |

### decomposition.results.to_dict()

Access as `decomposition.results.to_dict(...)`.

``` python
decomposition.results.to_dict(relative_to=None)
```

Return absolute or normalized decomposition effects as a dictionary.

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| relative_to | str | `None` returns absolute effects. `"explained"` divides by `explained_effect`; `"direct"` divides by the short-model coefficient. Other values raise `ValueError`. | `None` |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | dict\[str, float\] | Core effects and mediator contributions. Division by zero produces `NaN` for every entry. |

#### See Also

[GelbachDecomposition.tidy()](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.tidy).
