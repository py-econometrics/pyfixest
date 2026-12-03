# Feols

Import with `from pyfixest.estimation import Feols`.

Fitted linear model returned by `pf.feols()`.

Multiple models in one call return a `FixestMulti` container instead, and an IV formula returns the `Feiv` subclass.

Use `fit.tidy()` for coefficient inference, `fit.predict()` for predictions, and `fit.fitstat` for fit statistics. The [fitted-model overview](../reference-guide/fitted-models.llms.md) groups common operations by task.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
fit.tidy()
fit.fitstat.r2_within
```

    np.float64(0.23875790489544113)

## Attributes

| Name | Type | Description |
|----|----|----|
| model | ModelDescription | Model formula, estimator, dependent variable, absorbed fixed effects, interaction names, and sample-split metadata. |
| options | EstimationOptions | Estimation options and retention policy. |
| coeftable | CoefficientTable | Coefficient arrays and confidence bounds, updated during estimation, by `vcov()`, and by `tidy()`. Prefer `tidy()` for labeled output. |
| fitstat | FitStatistics | Fit statistics; unavailable measures are `NaN`. |
| sample_info | EstimationSample | Estimation sample counts and dropped row positions/counts. |
| collinearity | CollinearityCheck | Retained coefficient names and collinear regressors dropped during estimation. |
| fixef_counts | FixedEffectCounts | Counts of absorbed fixed-effect levels, intercepts, and varying slopes used in inference. |
| variance_covariance | VarianceCovariance | Current variance-covariance matrix, variance estimator, small-sample correction, and degrees of freedom. Updated by `vcov()`. |
| capabilities | Capabilities | Operations supported by this fit. Individual methods can also require specific weights, fixed effects, or retained data. |
| fitted_values | FittedValues | Fitted values in estimation-sample order. Removed by `lean=True`. |
| model_matrix | ModelMatrix | Formula-derived model matrix. Removed by `store_data=False` or `lean=True`. |
| within_data | WithinLinearData | Demeaned dependent variable and regressors after collinear regressors are dropped (not multiplied by square-root weights). Removed by `lean=True`. |
| observation_weights | ObservationWeights | Observation weights and their interpretation (`aweights` or `fweights`). Removed by `lean=True`. |
| sandwich | SandwichComponents | Scores, Hessian, and bread for the variance-covariance matrix. Absent on fixed-effects-only fits; removed by `lean=True`. |
| wald | WaldTest | Latest Wald test. Non-IV OLS fits with coefficients run the joint test automatically; `wald_test()` updates this attribute. |
| fixef_estimates | FixedEffectEstimates | Populated by `fixef()`: fixed-effect estimates and their per-row contribution `sumFE`. |
| ritest_statistics | RitestStatistics | Populated by `ritest(store_ritest_statistics=True)` for inspection or plotting with `plot_ritest()`. |
| preconditioner | Preconditioner or None | Within-backend preconditioner used in demeaning, when available. Can be reused on a later fit over the same design. |

## Notes

Retention options remove attributes rather than setting them to `None`; see [data retention](../reference-guide/model-retention.llms.md). Subclasses inherit these methods but do not support every operation; see [model support](../reference-guide/model-support.llms.md).

The private attributes of PyFixest 0.60, such as `_se`, `_vcov`, or `_N`, now live on the structured attributes above. Names read by table and marginal-effects integrations remain as compatibility aliases; other 0.60 private attributes raise `AttributeError`; see [Migrating Fitted-Model Attributes](../how-to/migrate-fit-attributes.llms.md).

## See Also

[pf.feols()](../reference/estimation.api.feols.feols.llms.md), [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md).

## Methods

| Method | Purpose |
|----|----|
| [fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md#pyfixest.estimation.models.feols_.Feols.tidy) | Tidy model outputs. |
| [fit.coef()](../reference/estimation.models.feols_.Feols.coef.llms.md#pyfixest.estimation.models.feols_.Feols.coef) | Estimated coefficients as a pandas `Series`. |
| [fit.se()](../reference/estimation.models.feols_.Feols.se.llms.md#pyfixest.estimation.models.feols_.Feols.se) | Coefficient standard errors as a pandas `Series`. |
| [fit.tstat()](../reference/estimation.models.feols_.Feols.tstat.llms.md#pyfixest.estimation.models.feols_.Feols.tstat) | Coefficient t-statistics as a pandas `Series`. |
| [fit.pvalue()](../reference/estimation.models.feols_.Feols.pvalue.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue) | Coefficient p-values as a pandas `Series`. |
| [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md#pyfixest.estimation.models.feols_.Feols.confint) | Compute pointwise, simultaneous or SAVI confidence intervals. |
| [fit.resid()](../reference/estimation.models.feols_.Feols.resid.llms.md#pyfixest.estimation.models.feols_.Feols.resid) | Fitted model residuals. |
| [fit.vcov()](../reference/estimation.models.feols_.Feols.vcov.llms.md#pyfixest.estimation.models.feols_.Feols.vcov) | Update a fitted model’s variance-covariance matrix and inference in place. |
| [fit.wald_test()](../reference/estimation.models.feols_.Feols.wald_test.llms.md#pyfixest.estimation.models.feols_.Feols.wald_test) | Conduct Wald test. |
| [fit.summary()](../reference/estimation.models.feols_.Feols.summary.llms.md#pyfixest.estimation.models.feols_.Feols.summary) | Print a model summary. |
| [fit.etable()](../reference/estimation.models.feols_.Feols.etable.llms.md#pyfixest.estimation.models.feols_.Feols.etable) | Create a regression table. |
| [fit.coefplot()](../reference/estimation.models.feols_.Feols.coefplot.llms.md#pyfixest.estimation.models.feols_.Feols.coefplot) | Plot model coefficients. |
| [fit.iplot()](../reference/estimation.models.feols_.Feols.iplot.llms.md#pyfixest.estimation.models.feols_.Feols.iplot) | Plot coefficients generated by `i()` terms. |
| [fit.predict()](../reference/estimation.models.feols_.Feols.predict.llms.md#pyfixest.estimation.models.feols_.Feols.predict) | Compute fitted values or out-of-sample predictions. |
| [fit.fixef()](../reference/estimation.models.feols_.Feols.fixef.llms.md#pyfixest.estimation.models.feols_.Feols.fixef) | Recover fixed-effect estimates for a fitted model. |
| [fit.wildboottest()](../reference/estimation.models.feols_.Feols.wildboottest.llms.md#pyfixest.estimation.models.feols_.Feols.wildboottest) | Run a wild bootstrap test for one coefficient. |
| [fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md#pyfixest.estimation.models.feols_.Feols.ritest) | Run a randomization inference test for one coefficient. |
| [fit.plot_ritest()](../reference/estimation.models.feols_.Feols.plot_ritest.llms.md#pyfixest.estimation.models.feols_.Feols.plot_ritest) | Plot the distribution of stored randomization inference statistics. |
| [fit.ccv()](../reference/estimation.models.feols_.Feols.ccv.llms.md#pyfixest.estimation.models.feols_.Feols.ccv) | Compute the causal cluster variance following Abadie et al. (QJE 2023). |
| [fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md#pyfixest.estimation.models.feols_.Feols.decompose) | Implement the Gelbach (2016) decomposition method for mediation analysis. |
| [fit.update()](../reference/estimation.models.feols_.Feols.update.llms.md#pyfixest.estimation.models.feols_.Feols.update) | Update coefficients for new observations using Sherman-Morrison formula. |
| [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md#pyfixest.estimation.models.feols_.Feols.evalue) | Compute coefficient-wise asymptotic SAVI e-values. |
| [fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue_savi) | Compute coefficient-wise asymptotic SAVI sequential p-values. |
