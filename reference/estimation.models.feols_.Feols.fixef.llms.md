# fit.fixef()

Access as `fit.fixef(...)`.

``` python
fit.fixef(atol=1e-06, btol=1e-06)
```

Recover fixed-effect estimates for a fitted model.

Stores the result on `fit.fixef_estimates` (`FixedEffectEstimates`), including the per-effect coefficient tables, the dummy-coded solution `alpha`, and the per-observation contribution `sumFE`.

For GLM and Poisson fits, fixed-effect estimates are on the link scale.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fixed_effects = fit.fixef()
fixed_effects.head()
```

|     | variable | code | level | coefficient |
|-----|----------|------|-------|-------------|
| 0   | f1       | 0    | 0.0   | 0.483757    |
| 1   | f1       | 1    | 1.0   | 3.066142    |
| 2   | f1       | 2    | 2.0   | -1.094787   |
| 3   | f1       | 3    | 3.0   | 0.331095    |
| 4   | f1       | 4    | 4.0   | -1.287253   |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| atol | float | Stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |
| btol | float | Second stopping tolerance for `scipy.sparse.linalg.lsqr()`. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html | `1e-6` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | A tidy `DataFrame` with columns `variable`, `code`, `level`, and `coefficient` containing the fixed-effect estimates. |

## Raises

| Name | Type | Description |
|----|----|----|
|  | ValueError | If the model has no fixed effects. |
|  | NotImplementedError | For models that do not support fixed-effect recovery (IV, varying slopes, quantile regression, and DID2S). |
|  | NonConvergenceError | If LSQR reaches its iteration limit or stops on an ill-conditioned system before meeting `atol` and `btol`. |

## Notes

Requires absorbed fixed effects and the retained model matrix (`store_data=True, lean=False`). IV, varying-slope, quantile, and DID2S fits do not support recovery. With two or more fixed effects, the solver sets the smallest observed level of the second and each later fixed effect to zero; individual level estimates depend on this normalization, while their per-row sum `sumFE` does not. See [FixedEffectEstimates](../reference/estimation.state.FixedEffectEstimates.llms.md).
