# fit.IV_Diag()

Access as `fit.IV_Diag(...)`.

``` python
fit.IV_Diag(statistics=None)
```

Compute weak-instrument diagnostics for the first stage.

Recomputes the first-stage F-statistic and the effective F-statistic (Olea and Pflueger, 2013) and stores them in `fit.first_stage.diagnostics`. The method returns `None`.

## Quick example

``` python
import numpy as np
import pandas as pd
import pyfixest as pf

rng = np.random.default_rng(1)
n = 1000

z = rng.binomial(1, 0.5, size=n)
d = 0.5 * z + rng.normal(size=n)
c1 = rng.normal(size=n)
y = 1.0 + 1.5 * d + 0.8 * c1 + rng.normal(size=n)
data = pd.DataFrame({"y": y, "d": d, "z": z, "c1": c1})

fit_iv = pf.feols("y ~ c1 + [d ~ z]", data=data, vcov="hetero")
fit_iv.IV_Diag()
fit_iv.first_stage.diagnostics
```

    FirstStageDiagnostics(f_stat=81.92708661157916, p_value=1.4120084186566611e-19, eff_f=81.92708661157914)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| statistics | list\[str\] | Diagnostic statistics to compute, out of `"f_stat"` and `"effective_f"`; other values raise a `ValueError`. The selection has no effect: both statistics are always computed. | `None` |

## Notes

Unavailable after `lean=True`; see `eff_F()`. The first-stage F-statistic uses the first-stage model’s variance estimator (updating the second stage with `fit.vcov()` does not change the first stage).
