# fit.resid() (Feglm)

Access as `fit.resid(...)` on `Feglm` and `Fepois` fits.

``` python
fit.resid(type='response')
```

Return residuals from a fitted GLM.

## Quick example

``` python
import pyfixest as pf

fit = pf.fepois("Y ~ X1", pf.get_data(model="Fepois"))
fit.resid(type="response")[:3]
```

    array([ 1.01137741, -0.97953376,  1.01137741])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| type | str | Residual type: `"response"` (default) or `"working"`. | `'response'` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | np.ndarray | A flat array of length `fit.sample_info.n_rows`, in estimation-sample order. `type="response"` returns `Y - mu` (in the dependent variable’s units); `type="working"` returns working residuals from the final IWLS iteration. |

## Notes

Unavailable after `lean=True`.
