# Migrating code to pyfixest 0.80

Code written for pyfixest 0.70 needs the updates below. If you are upgrading
from 0.60 or earlier, start with `migrating-to-0.70.md`. Full release notes:
https://pyfixest.org/changelog.html

## Two silent behavior changes

These calls still run without raising an error or warning, but return different
values than in 0.70. Check any code that reads `.wald` or `.coeftable`.

```text
fit.wald_test(R=R); fit.wald        ->  test = fit.wald_test(R=R)
fit.tidy(alpha=0.1); fit.coeftable  ->  fit.tidy(alpha=0.1) or fit.confint(alpha=0.1)
```

- `wald_test()` returns its result without modifying the fit. `fit.wald` is
  always the joint test that all coefficients are zero under the current `vcov`.
- `fit.coeftable` always uses the 0.05 significance level. Pass `alpha=` to
  `tidy()` or `confint()` for other levels; neither modifies the fit.

```python
import numpy as np
import pyfixest as pf

data = pf.get_data()
fit = pf.feols("Y ~ X1 + X2 | f1", data, vcov={"CRV1": "f1"})

test = fit.wald_test(R=np.array([[1.0, -1.0]]), distribution="chi2")
test.stat, test.pvalue
fit.wald  # joint test that X1 and X2 are zero
fit.tidy(alpha=0.10)  # 90% intervals; fit.coeftable keeps the 95% ones
fit.confint(alpha=0.10)
```

## Deprecated, removed, or stricter

Deprecated (`PyfixestDeprecationWarning`; no longer modifies `fit.coeftable`):

```text
fit.get_inference(alpha=0.1)  ->  fit.tidy(alpha=0.1) or fit.confint(alpha=0.1)
```

Removed (raises):

```text
pf.feols(..., use_compression=, reps=, seed=)  ->  remove them; they had no effect
pf.get_ssc(...)                                 ->  pf.ssc(...) chooses the correction;
from pyfixest.utils import get_ssc,                 read it from fit.variance_covariance
    DegreesOfFreedomCounts, SmallSampleCorrection
fit.IV_Diag(), fit.IV_weakness_test()           ->  fit.first_stage.diagnostics, fit.eff_F()
fit.first_stage.diagnostics.eff_f               ->  fit.eff_F()
```

```python
fit.variance_covariance.ssc  # applied factor; one entry per clustering term
fit.variance_covariance.df_k, fit.variance_covariance.df_t

iv = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", data)
iv.first_stage.diagnostics.f_stat, iv.first_stage.diagnostics.p_value
iv.eff_F()  # effective F statistic
```

- The removed `feols()` arguments and imports raise `TypeError` or
  `ImportError`. For out-of-memory regression, use the `duckreg` package.
- Removing `use_compression`, `reps`, and `seed` from `feols()` shifted
  `context`, `split`, and `fsplit` earlier in the signature. Pass arguments
  after `demeaner` by keyword.
- `create_model_matrix()` no longer captures names from the caller's scope
  automatically, so referencing a custom function or local variable in a formula
  raises Formulaic's `FactorEvaluationError`. Pass `context=0` for the caller's
  frame or `context={"name": obj}`. `np` and pyfixest's built-in transforms
  remain available.
- `vcov="HC2"` and `"HC3"` now raise `ValueError` when an observation has
  leverage equal to one (such as an indicator that is nonzero for only a single
  row), where 0.70 raised `LinAlgError` or returned NaN. Drop those rows or use
  `"HC1"`.
- `quantreg()` now raises `ValueError` where 0.70 returned NaN standard errors:
  when the residuals have no spread (as with a constant dependent variable), or
  when the quantile plus or minus its bandwidth falls outside `[0, 1]` (0.70
  raised only for `"nid"`). Use a quantile closer to 0.5 or more observations.
- A few bug fixes also change numerical output: `fit.vcov()` now updates
  `fit.wald` and (for IV fits) `fit.first_stage`; `quantreg` `objective_value`
  returns the check loss; `fepois`/`feglm` standard errors change when
  separation leaves a fixed effect with a single level; and `did2s` fits now
  compute `fit.wald` under their two-stage GMM variance-covariance matrix.
