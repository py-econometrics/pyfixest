# FirstStageDiagnostics

Import with `from pyfixest.estimation.state import FirstStageDiagnostics`.

``` python
FirstStageDiagnostics(*, f_stat, p_value, eff_f)
```

Instrument-strength diagnostics of a 2SLS first stage.

Access as `fit.first_stage.diagnostics` on IV fits.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
fit.first_stage.diagnostics
```

    FirstStageDiagnostics(f_stat=647.2703851604911, p_value=8.76497162841603e-143, eff_f=None)

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| f_stat | float | Wald F statistic of the joint null that every instrument has a zero first-stage coefficient. It inherits the first stage’s variance estimator, so it is heteroskedasticity- or cluster-robust whenever the second stage is. | *required* |
| p_value | float | P-value of `f_stat`. | *required* |
| eff_f | float or None | Effective F statistic of [Olea and Pflueger (2013)](https://doi.org/10.1080/00401706.2013.806694), computed with a heteroskedasticity-robust variance-covariance matrix for an `"iid"` fit and with the current first-stage variance-covariance matrix otherwise. `None` until `IV_Diag()` or `eff_F()` computes it. | *required* |

## See Also

[IV_Diag()](../reference/estimation.models.feiv_.Feiv.IV_Diag.llms.md).
