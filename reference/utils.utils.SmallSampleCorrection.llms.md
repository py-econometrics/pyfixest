# SmallSampleCorrection

Import with `from pyfixest.utils.utils import SmallSampleCorrection`.

``` python
SmallSampleCorrection(*, adj, df_k, df_t)
```

Result returned by `pf.get_ssc()`.

Exposes `.adj`, `.df_k`, and `.df_t`; you do not need to instantiate this class directly.

## Quick example

``` python
import pyfixest as pf
from pyfixest.utils import DegreesOfFreedomCounts

counts = DegreesOfFreedomCounts(N=100, k=2, k_fe=0, n_fe=0, G=10)
correction = pf.get_ssc(pf.ssc(), counts, vcov_type="CRV")
correction.adj, correction.df_k, correction.df_t
```

    (1.1224489795918366, 2, 9)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| adj | float | Adjustment factor that multiplies the variance-covariance matrix. | *required* |
| df_k | int | Parameters counted by the `k_adj` adjustment. | *required* |
| df_t | int or float | Degrees of freedom of the t reference distribution. | *required* |

## See Also

[ssc()](../reference/utils.utils.ssc.llms.md) : Configure estimator small-sample corrections. [get_ssc()](../reference/utils.utils.get_ssc.llms.md) : Compute a correction from model counts. [Small-sample corrections](../explanation/ssc.llms.md) : Formulas and defaults.
