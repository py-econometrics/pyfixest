# `vcov()` is the only operation that changes a fitted model

`fit.vcov()` changes the variance estimator of a fitted model in place and
returns the fit, as fixest users expect from `summary(fit, vcov = ...)`. It
replaces every component that depends on the variance-covariance matrix,
including the coefficient table, the joint Wald test where the fit has one,
and an IV model's first stage, and it does so only after all of them are
computed, so a failed update changes nothing (ADR 0001). Every other method
returns its result and stores nothing on the fit, with one exception: an IV
fit computes its effective F statistic only on request, so `IV_Diag()` and
`eff_F()` return it and also store it with the first-stage diagnostics, and
`vcov()` recomputes a stored one. Post-estimation operations
that need a different variance estimator already compute it on a local refit
(ADR 0007); this decision extends that to every method. Returning a copy from
`vcov()` was rejected: after `fit.vcov("hetero"); fit.summary()` the summary
would silently report the old inference.

## Consequences

- Methods that store results today, such as `wald_test()` and `ritest()`,
  move to returning them. Where users read the stored value, the change ships
  with a warning or a changelog entry.
- Multiple-estimation containers apply `vcov()` to all their fits or to none.
- An estimator returns its complete components, and the fitted model is
  constructed from them in one step; no step runs on a partly built fit.
- One function computes the variance-covariance matrix from the values an
  estimator supplies, and picks the sandwich or the quantile kernels by the
  type of those values. This replaces the per-estimator subclass hooks of
  ADR 0002 for inference: the branch is on two kinds of input, not on
  estimator names.
