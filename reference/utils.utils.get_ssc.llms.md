# pf.get_ssc()

Access as `pf.get_ssc(...)` after `import pyfixest as pf`.

``` python
pf.get_ssc(ssc_options, counts, *, vcov_type)
```

Compute the adjustment factor and the degrees of freedom.

## Quick example

Called internally by the estimation functions. Use it directly to reproduce an adjustment factor by hand.

``` python
import pyfixest as pf
from pyfixest.utils.utils import DegreesOfFreedomCounts, get_ssc

# cluster-robust adjustment: 1000 observations, 3 coefficients, 20 clusters
counts = DegreesOfFreedomCounts(N=1000, k=3, k_fe=0, n_fe=0, G=20)
get_ssc(pf.ssc(), counts, vcov_type="CRV")
```

    SmallSampleCorrection(adj=1.0547431768991185, df_k=3, df_t=19)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| ssc_options | Ssc | The options created via the `ssc()` function. | *required* |
| counts | DegreesOfFreedomCounts | Observation, coefficient, fixed-effect, and cluster counts. | *required* |
| vcov_type | str | Variance estimator kind: `iid`, `hetero`, `HAC`, “HAC-TS”, or `CRV`. “HAC-TS” uses `df_t = N - df_k` without a cluster adjustment. The t distribution uses `df_t = N - df_k` for `iid` and `hetero`, and `df_t = G - 1` for `CRV` (G clusters) and `HAC` (G time periods). | *required* |

## Returns

| Name | Type | Description |
|----|----|----|
|  | SmallSampleCorrection | The factor `adj` that multiplies the variance-covariance matrix, the parameter count `df_k` it used, and the degrees of freedom `df_t` of the t distribution. |

## Examples

Configure the behaviour with [ssc()](../reference/utils.utils.ssc.llms.md). See [Small-sample corrections](../explanation/ssc.llms.md) for the formulas.

## See Also

[ssc()](../reference/utils.utils.ssc.llms.md) : Configure estimator small-sample corrections. [Small-sample corrections](../explanation/ssc.llms.md) : Formulas and defaults.
