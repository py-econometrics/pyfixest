# PyFixest Function Reference

Find an operation by task below, browse the grouped sections, or jump to [all functions and methods](../reference/index.llms.md#all-functions-and-methods) if you already know the name. Examples use `import pyfixest as pf`, `fit` for a single fitted model, and `models` for a `FixestMulti` container.

| I want to | Start here |
|----|----|
| Fit OLS, IV, Poisson, a GLM, or quantile regression | [Choose an estimator](../reference-guide/fitted-models.llms.md#choose-an-estimator) |
| Write fixed effects, instruments, interactions, or stepwise formulas | [Formula syntax](../tutorials/formula-syntax.llms.md); [`i()`](../reference/estimation.formula.transforms.factor_interaction.factor_interaction.llms.md) |
| Inspect coefficients, sample details, or fit statistics | [Working with fitted models](../reference-guide/fitted-models.llms.md) |
| Cluster standard errors or configure small-sample corrections | [`fit.vcov()`](../reference/estimation.models.feols_.Feols.vcov.llms.md); [`pf.ssc()`](../reference/utils.utils.ssc.llms.md) |
| Check which models support an operation | [Model support](../reference-guide/model-support.llms.md) |
| Compute predictions or recover fixed-effect estimates | [`fit.predict()`](../reference/estimation.models.feols_.Feols.predict.llms.md); [`fit.fixef()`](../reference/estimation.models.feols_.Feols.fixef.llms.md) |
| Compare models in a table or save a plot | [Tables and plots](../reference-guide/fitted-models.llms.md#tables-and-plots) |
| Estimate or plot a difference-in-differences design | [DiD tutorial](../tutorials/difference-in-differences.llms.md); [`pf.panelview()`](../reference/did.visualize.panelview.llms.md) |
| Decompose a coefficient difference | [Decomposition guide](../how-to/regression_decomposition.llms.md); [`fit.decompose()`](../reference/estimation.models.feols_.Feols.decompose.llms.md) |
| Monitor evidence sequentially | [Anytime-valid inference](../how-to/anytime-valid-inference.llms.md) |
| Choose a demeaner backend or retain less model data | [Demeaner backends](../how-to/demeaner-backends.llms.md); [data retention](../reference-guide/model-retention.llms.md) |
| Find example data or troubleshoot an error | [Dataset chooser](../reference-guide/example-data.llms.md); [errors and remedies](../reference-guide/errors.llms.md) |

## Estimate models

Estimation functions in the `pf.` namespace. For IV or 2SLS, use `pf.feols()` with an instrument block. See the [estimator chooser](../reference-guide/fitted-models.llms.md#choose-an-estimator).

|  |  |
|----|----|
| [pf.feols()](../reference/estimation.api.feols.feols.llms.md#pyfixest.estimation.api.feols.feols) | Estimate linear OLS or 2SLS models with high-dimensional fixed effects. |
| [pf.fepois()](../reference/estimation.api.fepois.fepois.llms.md#pyfixest.estimation.api.fepois.fepois) | Estimate Poisson regression with fixed effects via the `ppmlhdfe` IWLS solver. |
| [pf.feglm()](../reference/estimation.api.feglm.feglm.llms.md#pyfixest.estimation.api.feglm.feglm) | Estimate generalized linear models with fixed effects. |
| [pf.quantreg()](../reference/estimation.api.quantreg.quantreg.llms.md#pyfixest.estimation.api.quantreg.quantreg) | Estimate conditional quantiles via the Portnoy and Koenker (1997) interior-point solver. |

## Inspect fitted models

Methods called on a fitted model as `fit.method()`. Start with the [fitted model overview](../reference-guide/fitted-models.llms.md).

|  |  |
|----|----|
| [fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md#pyfixest.estimation.models.feols_.Feols.tidy) | Tidy model outputs. |
| [fit.coef()](../reference/estimation.models.feols_.Feols.coef.llms.md#pyfixest.estimation.models.feols_.Feols.coef) | Estimated coefficients as a pandas `Series`. |
| [fit.se()](../reference/estimation.models.feols_.Feols.se.llms.md#pyfixest.estimation.models.feols_.Feols.se) | Coefficient standard errors as a pandas `Series`. |
| [fit.tstat()](../reference/estimation.models.feols_.Feols.tstat.llms.md#pyfixest.estimation.models.feols_.Feols.tstat) | Coefficient t-statistics as a pandas `Series`. |
| [fit.pvalue()](../reference/estimation.models.feols_.Feols.pvalue.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue) | Coefficient p-values as a pandas `Series`. |
| [fit.resid()](../reference/estimation.models.feols_.Feols.resid.llms.md#pyfixest.estimation.models.feols_.Feols.resid) | Fitted model residuals. |
| [fit.resid() (Feglm)](../reference/estimation.models.feglm_.Feglm.resid.llms.md#pyfixest.estimation.models.feglm_.Feglm.resid) | Return residuals from a fitted GLM. |

## Predict and recover fixed effects

Prediction and fixed-effect recovery; check [model support](../reference-guide/model-support.llms.md) and [data retention](../reference-guide/model-retention.llms.md).

|  |  |
|----|----|
| [fit.predict()](../reference/estimation.models.feols_.Feols.predict.llms.md#pyfixest.estimation.models.feols_.Feols.predict) | Compute fitted values or out-of-sample predictions. |
| [fit.predict() (Feglm)](../reference/estimation.models.feglm_.Feglm.predict.llms.md#pyfixest.estimation.models.feglm_.Feglm.predict) | Return predicted values from a fitted GLM. |
| [fit.fixef()](../reference/estimation.models.feols_.Feols.fixef.llms.md#pyfixest.estimation.models.feols_.Feols.fixef) | Recover fixed-effect estimates for a fitted model. |

## Inference and hypothesis tests

Choose a variance estimator, configure small-sample corrections, compute intervals, and test hypotheses. Package functions use `pf.`; methods use `fit.`.

|  |  |
|----|----|
| [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md#pyfixest.estimation.models.feols_.Feols.confint) | Compute pointwise, simultaneous or SAVI confidence intervals. |
| [fit.vcov()](../reference/estimation.models.feols_.Feols.vcov.llms.md#pyfixest.estimation.models.feols_.Feols.vcov) | Update a fitted model’s variance-covariance matrix and inference in place. |
| [fit.wald_test()](../reference/estimation.models.feols_.Feols.wald_test.llms.md#pyfixest.estimation.models.feols_.Feols.wald_test) | Conduct Wald test. |
| [fit.wildboottest()](../reference/estimation.models.feols_.Feols.wildboottest.llms.md#pyfixest.estimation.models.feols_.Feols.wildboottest) | Run a wild bootstrap test for one coefficient. |
| [fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md#pyfixest.estimation.models.feols_.Feols.ritest) | Run a randomization inference test for one coefficient. |
| [fit.plot_ritest()](../reference/estimation.models.feols_.Feols.plot_ritest.llms.md#pyfixest.estimation.models.feols_.Feols.plot_ritest) | Plot the distribution of stored randomization inference statistics. |
| [fit.ccv()](../reference/estimation.models.feols_.Feols.ccv.llms.md#pyfixest.estimation.models.feols_.Feols.ccv) | Compute the causal cluster variance following Abadie et al. (QJE 2023). |
| [pf.ssc()](../reference/utils.utils.ssc.llms.md) | Configure small-sample corrections; includes the Ssc options class. |
| [pf.get_ssc()](../reference/utils.utils.get_ssc.llms.md#pyfixest.utils.utils.get_ssc) | Compute the adjustment factor and the degrees of freedom. |
| [fit.IV_Diag()](../reference/estimation.models.feiv_.Feiv.IV_Diag.llms.md#pyfixest.estimation.models.feiv_.Feiv.IV_Diag) | Compute weak-instrument diagnostics for the first stage. |
| [pf.bonferroni()](../reference/estimation.post_estimation.multcomp.bonferroni.llms.md#pyfixest.estimation.post_estimation.multcomp.bonferroni) | Compute Bonferroni adjusted p-values for multiple testing. |
| [pf.rwolf()](../reference/estimation.post_estimation.multcomp.rwolf.llms.md#pyfixest.estimation.post_estimation.multcomp.rwolf) | Compute Romano-Wolf adjusted p-values for multiple testing. |
| [pf.wyoung()](../reference/estimation.post_estimation.multcomp.wyoung.llms.md#pyfixest.estimation.post_estimation.multcomp.wyoung) | Compute Westfall-Young adjusted p-values for multiple testing. |

## Tables and plots

Choose `coefplot()` for ordinary coefficients, `iplot()` for `i()` terms, and `qplot()` for quantile paths. See [outputs and customization](../reference-guide/fitted-models.llms.md#tables-and-plots).

|  |  |
|----|----|
| [pf.summary()](../reference/report.summary.llms.md#pyfixest.report.summary) | Print a summary for each fitted model. |
| [pf.etable()](../reference/report.etable.llms.md#pyfixest.report.etable) | Generate a table summarizing the results of multiple regression models. |
| [pf.coefplot()](../reference/report.coefplot.llms.md#pyfixest.report.coefplot) | Plot model coefficients with confidence intervals. |
| [pf.iplot()](../reference/report.iplot.llms.md#pyfixest.report.iplot) | Plot coefficients created by `i()` with confidence intervals. |
| [pf.qplot()](../reference/report.qplot.llms.md#pyfixest.report.qplot) | Plot coefficient estimates and 95% intervals across fitted quantiles. |
| [fit.summary()](../reference/estimation.models.feols_.Feols.summary.llms.md#pyfixest.estimation.models.feols_.Feols.summary) | Print a model summary. |
| [fit.etable()](../reference/estimation.models.feols_.Feols.etable.llms.md#pyfixest.estimation.models.feols_.Feols.etable) | Create a regression table. |
| [fit.coefplot()](../reference/estimation.models.feols_.Feols.coefplot.llms.md#pyfixest.estimation.models.feols_.Feols.coefplot) | Plot model coefficients. |
| [fit.iplot()](../reference/estimation.models.feols_.Feols.iplot.llms.md#pyfixest.estimation.models.feols_.Feols.iplot) | Plot coefficients generated by `i()` terms. |

## Difference in differences

Difference-in-differences estimation and panel visualization in the `pf.` namespace, with result methods for local projections and saturated event studies.

|  |  |
|----|----|
| [pf.event_study()](../reference/did.estimation.event_study.llms.md#pyfixest.did.estimation.event_study) | Estimate a difference-in-differences or event-study model. |
| [pf.did2s()](../reference/did.estimation.did2s.llms.md#pyfixest.did.estimation.did2s) | Estimate a difference-in-differences model with Gardner’s two-stage DID2S estimator. |
| [pf.lpdid()](../reference/did.estimation.lpdid.llms.md#pyfixest.did.estimation.lpdid) | Estimate a difference-in-differences or event-study model via local projections. |
| [pf.panelview()](../reference/did.visualize.panelview.llms.md#pyfixest.did.visualize.panelview) | Plot panel treatment status or outcome histories across periods for each unit. |
| [SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy) | Saturated event study with cohort-specific effect curves. |
| [LPDID](../reference/did.lpdid.LPDID.llms.md#pyfixest.did.lpdid.LPDID) | Fitted local-projections difference-in-differences model returned by `pf.lpdid()`. |

## Decomposition

Decompose coefficient differences and inspect, tabulate, or plot the returned decomposition.

|  |  |
|----|----|
| [fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md#pyfixest.estimation.models.feols_.Feols.decompose) | Implement the Gelbach (2016) decomposition method for mediation analysis. |
| [GelbachDecomposition](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition) | Fitted Gelbach decomposition returned by `fit.decompose()`. |
| [GelbachResults](../reference/estimation.post_estimation.decomposition.GelbachResults.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachResults) | Coefficient decomposition and mediator contributions returned by Gelbach estimation. |

## Sequential inference

Safe anytime-valid inference for supported unweighted OLS fits. Read the [inference guide](../how-to/anytime-valid-inference.llms.md) before tuning or monitoring.

|  |  |
|----|----|
| [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md#pyfixest.estimation.models.feols_.Feols.evalue) | Compute coefficient-wise asymptotic SAVI e-values. |
| [fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue_savi) | Compute coefficient-wise asymptotic SAVI sequential p-values. |
| [pf.optimal_mixture_precision()](../reference/estimation.post_estimation.savi.optimal_mixture_precision.llms.md#pyfixest.estimation.post_estimation.savi.optimal_mixture_precision) | Choose mixture precision for a SAVI confidence sequence at a planned sample size. |

## Computation and retention

Configure demeaning with `demeaner=pf.MapDemeaner(...)` or `demeaner=pf.LsmrDemeaner(...)`. See the [demeaner backend guide](../how-to/demeaner-backends.llms.md) and [data retention](../reference-guide/model-retention.llms.md).

|  |  |
|----|----|
| [MapDemeaner](../reference/demeaners.MapDemeaner.llms.md#pyfixest.demeaners.MapDemeaner) | Method of Alternating Projections (MAP) demeaner. |
| [LsmrDemeaner](../reference/demeaners.LsmrDemeaner.llms.md#pyfixest.demeaners.LsmrDemeaner) | Configure sparse LSMR demeaning of fixed effects. |
| [fit.update()](../reference/estimation.models.feols_.Feols.update.llms.md#pyfixest.estimation.models.feols_.Feols.update) | Update coefficients for new observations using Sherman-Morrison formula. |

## Example data

Simulated data generators in the `pf.` namespace. The [dataset chooser](../reference-guide/example-data.llms.md) explains applications and key variables.

|  |  |
|----|----|
| [pf.get_data()](../reference/utils.utils.get_data.llms.md#pyfixest.utils.utils.get_data) | Create a random example data set. |
| [pf.get_ivf_data()](../reference/utils.dgps.get_ivf_data.llms.md#pyfixest.utils.dgps.get_ivf_data) | Synthetic data for the motherhood penalty IV application (IVF instrument). |
| [pf.get_bartik_data()](../reference/utils.dgps.get_bartik_data.llms.md#pyfixest.utils.dgps.get_bartik_data) | Synthetic data for a Bartik (shift-share) IV application on immigration and wages. |
| [pf.get_encouragement_data()](../reference/utils.dgps.get_encouragement_data.llms.md#pyfixest.utils.dgps.get_encouragement_data) | Synthetic data for an A/B encouragement design IV application. |
| [pf.get_twin_data()](../reference/utils.dgps.get_twin_data.llms.md#pyfixest.utils.dgps.get_twin_data) | Generate twin study data for returns to education. |
| [pf.get_worker_panel()](../reference/utils.dgps.get_worker_panel.llms.md#pyfixest.utils.dgps.get_worker_panel) | Generate a worker-firm panel dataset with two-way fixed effects. |
| [pf.get_motherhood_event_study_data()](../reference/utils.dgps.get_motherhood_event_study_data.llms.md#pyfixest.utils.dgps.get_motherhood_event_study_data) | Generate a fertility-timing panel for motherhood-penalty event studies. |

## Fitted models

Returned by estimation functions; obtain them through estimation functions rather than constructing them directly. Methods shared across classes link to their main reference page.

|  |  |
|----|----|
| [Feols](../reference/estimation.models.feols_.Feols.llms.md#pyfixest.estimation.models.feols_.Feols) | Fitted linear model returned by `pf.feols()`. |
| [Feiv](../reference/estimation.models.feiv_.Feiv.llms.md#pyfixest.estimation.models.feiv_.Feiv) | Fitted instrumental-variables model returned by `pf.feols()`. |
| [Fepois](../reference/estimation.models.fepois_.Fepois.llms.md#pyfixest.estimation.models.fepois_.Fepois) | Fitted Poisson model returned by `pf.fepois()`. |
| [Feglm](../reference/estimation.models.feglm_.Feglm.llms.md#pyfixest.estimation.models.feglm_.Feglm) | Fitted generalized linear model returned by `pf.feglm()`. |
| [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti) | Fitted-model container returned by a multiple-estimation call. |
| [Quantreg](../reference/estimation.quantreg.quantreg_.Quantreg.llms.md#pyfixest.estimation.quantreg.quantreg_.Quantreg) | Fitted quantile regression model returned by `pf.quantreg()`. |

## Fitted state

Structured attributes exposed on a fitted model (such as `fit.options` and `fit.fitstat`). Access them through the fitted model rather than instantiating them; most classes can be imported from `pyfixest.estimation.state` for type annotations. See [when state attributes are populated](../reference-guide/model-retention.llms.md#when-state-attributes-are-populated).

|  |  |
|----|----|
| [EstimationOptions](../reference/estimation.state.EstimationOptions.llms.md#pyfixest.estimation.state.EstimationOptions) | Estimation options a fitted model was built with. |
| [GlmEstimationOptions](../reference/estimation.state.GlmEstimationOptions.llms.md#pyfixest.estimation.state.GlmEstimationOptions) | Estimation options of a GLM fit, including IWLS controls. |
| [QuantregEstimationOptions](../reference/estimation.state.QuantregEstimationOptions.llms.md#pyfixest.estimation.state.QuantregEstimationOptions) | Estimation options of a quantile-regression fit. |
| [ModelDescription](../reference/estimation.state.ModelDescription.llms.md#pyfixest.estimation.state.ModelDescription) | What a fitted model estimates: its formula, estimator, and design names. |
| [ModelMatrix](../reference/estimation.state.ModelMatrix.llms.md#pyfixest.estimation.state.ModelMatrix) | Filter and organize the model matrix produced by Formulaic by input role. |
| [ObservationWeights](../reference/estimation.state.ObservationWeights.llms.md#pyfixest.estimation.state.ObservationWeights) | Canonical observation weights retained by a fitted model. |
| [EstimationSample](../reference/estimation.state.EstimationSample.llms.md#pyfixest.estimation.state.EstimationSample) | Summary of the sample used to fit a model. |
| [DroppedRowCounts](../reference/estimation.state.DroppedRowCounts.llms.md#pyfixest.estimation.state.DroppedRowCounts) | Counts of rows removed at each sample-filtering stage. |
| [FixedEffectCounts](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts) | Level counts of the absorbed fixed effects in the estimation sample. |
| [WithinLinearData](../reference/estimation.state.WithinLinearData.llms.md#pyfixest.estimation.state.WithinLinearData) | Dependent variable and regressors after demeaning by fixed effects. |
| [WithinIvData](../reference/estimation.state.WithinIvData.llms.md#pyfixest.estimation.state.WithinIvData) | Dependent variable, regressors, and instruments after demeaning. |
| [CollinearityCheck](../reference/estimation.state.CollinearityCheck.llms.md#pyfixest.estimation.state.CollinearityCheck) | Result of one rank check that removes collinear design columns. |
| [GlmWorkingState](../reference/estimation.state.GlmWorkingState.llms.md#pyfixest.estimation.state.GlmWorkingState) | Final demeaned IWLS state of a GLM fit. |
| [FitStatistics](../reference/estimation.state.FitStatistics.llms.md#pyfixest.estimation.state.FitStatistics) | Goodness-of-fit measures of a fitted model. |
| [FittedValues](../reference/estimation.state.FittedValues.llms.md#pyfixest.estimation.state.FittedValues) | In-sample fitted values on the link and response scales. |
| [SandwichComponents](../reference/estimation.state.SandwichComponents.llms.md#pyfixest.estimation.state.SandwichComponents) | Components used to compute a sandwich variance-covariance matrix. |
| [VarianceCovariance](../reference/estimation.state.VarianceCovariance.llms.md#pyfixest.estimation.state.VarianceCovariance) | Variance-covariance estimate of the coefficients and its building blocks. |
| [WaldTest](../reference/estimation.state.WaldTest.llms.md#pyfixest.estimation.state.WaldTest) | Wald test of a linear hypothesis `R @ beta = q`. |
| [FirstStage](../reference/estimation.state.FirstStage.llms.md#pyfixest.estimation.state.FirstStage) | First-stage regression retained by a fitted 2SLS model. |
| [FirstStageDiagnostics](../reference/estimation.state.FirstStageDiagnostics.llms.md#pyfixest.estimation.state.FirstStageDiagnostics) | Instrument-strength diagnostics of a 2SLS first stage. |
| [QuantregSolution](../reference/estimation.state.QuantregSolution.llms.md#pyfixest.estimation.state.QuantregSolution) | Solution of the Frisch-Newton interior point solver. |
| [VcovSpec](../reference/estimation.state.VcovSpec.llms.md#pyfixest.estimation.state.VcovSpec) | The requested variance estimator, parsed from the `vcov` argument. |
| [FixedEffectEstimates](../reference/estimation.state.FixedEffectEstimates.llms.md#pyfixest.estimation.state.FixedEffectEstimates) | Fixed-effect estimates recovered by `fixef()`. |
| [FixedEffect](../reference/estimation.state.FixedEffect.llms.md#pyfixest.estimation.state.FixedEffect) | Columnar coefficient data belonging to one fixed effect. |
| [RitestStatistics](../reference/estimation.state.RitestStatistics.llms.md#pyfixest.estimation.state.RitestStatistics) | Randomization-inference draws, sample statistic, and p-value. |
| [CoefficientTable](../reference/estimation.state.CoefficientTable.llms.md#pyfixest.estimation.state.CoefficientTable) | Coefficient estimates with their standard errors, statistics, and bounds. |
| [Capabilities](../reference/estimation.state.Capabilities.llms.md#pyfixest.estimation.state.Capabilities) | Inference and post-estimation features a fitted model supports. |
| [EventStudyDesign](../reference/did.saturated_twfe.EventStudyDesign.llms.md#pyfixest.did.saturated_twfe.EventStudyDesign) | Event-study design a fitted event study was estimated on. |
| [DegreesOfFreedomCounts](../reference/utils.utils.DegreesOfFreedomCounts.llms.md#pyfixest.utils.utils.DegreesOfFreedomCounts) | Model counts that enter the small-sample correction. |
| [SmallSampleCorrection](../reference/utils.utils.SmallSampleCorrection.llms.md#pyfixest.utils.utils.SmallSampleCorrection) | Result returned by `pf.get_ssc()`. |

## Advanced formula and numerical APIs

Lower-level building blocks for custom workflows. For standard formulas, see the [formula tutorial](../tutorials/formula-syntax.llms.md); to configure demeaning, pass `MapDemeaner` or `LsmrDemeaner` via `demeaner=`.

|  |  |
|----|----|
| [Formula](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula) | A formulaic-compliant formula. |
| [create_model_matrix()](../reference/estimation.formula.model_matrix.create_model_matrix.llms.md#pyfixest.estimation.formula.model_matrix.create_model_matrix) | Create a `ModelMatrix` from a formula and data. |
| [i()](../reference/estimation.formula.transforms.factor_interaction.factor_interaction.llms.md#pyfixest.estimation.formula.transforms.factor_interaction.factor_interaction) | Encode categorical regressors and interactions with `i()` in a model formula. |
| [demean()](../reference/estimation.demean.llms.md#pyfixest.estimation.demean) | Demean an array. |
| [BaseDemeaner](../reference/demeaners.BaseDemeaner.llms.md#pyfixest.demeaners.BaseDemeaner) | Base configuration shared by all fixed-effects demeaners. |
| [Preconditioner](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner) | A pre-built preconditioner; pass it back to skip the factorisation. |
| [detect_singletons()](../reference/core.detect_singletons.detect_singletons.llms.md#pyfixest.core.detect_singletons.detect_singletons) | Detect singletons in a dataset. |

## All functions and methods

| Name | Purpose |
|----|----|
| [BaseDemeaner](../reference/demeaners.BaseDemeaner.llms.md#pyfixest.demeaners.BaseDemeaner) | Base configuration shared by all fixed-effects demeaners. |
| [Capabilities](../reference/estimation.state.Capabilities.llms.md#pyfixest.estimation.state.Capabilities) | Inference and post-estimation features a fitted model supports. |
| [CoefficientTable](../reference/estimation.state.CoefficientTable.llms.md#pyfixest.estimation.state.CoefficientTable) | Coefficient estimates with their standard errors, statistics, and bounds. |
| [CollinearityCheck](../reference/estimation.state.CollinearityCheck.llms.md#pyfixest.estimation.state.CollinearityCheck) | Result of one rank check that removes collinear design columns. |
| [create_model_matrix()](../reference/estimation.formula.model_matrix.create_model_matrix.llms.md#pyfixest.estimation.formula.model_matrix.create_model_matrix) | Create a `ModelMatrix` from a formula and data. |
| [decomposition.coefplot() (GelbachDecomposition)](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.coefplot) | Display a waterfall plot of the coefficient decomposition. |
| [decomposition.etable() (GelbachDecomposition)](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.etable) | Create a formatted decomposition table with optional share panels. |
| [decomposition.results.to_dict() (GelbachResults)](../reference/estimation.post_estimation.decomposition.GelbachResults.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachResults.to_dict) | Return absolute or normalized decomposition effects as a dictionary. |
| [decomposition.tidy() (GelbachDecomposition)](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition.tidy) | Return decomposition estimates and optional bootstrap intervals. |
| [DegreesOfFreedomCounts](../reference/utils.utils.DegreesOfFreedomCounts.llms.md#pyfixest.utils.utils.DegreesOfFreedomCounts) | Model counts that enter the small-sample correction. |
| [demean()](../reference/estimation.demean.llms.md#pyfixest.estimation.demean) | Demean an array. |
| [detect_singletons()](../reference/core.detect_singletons.detect_singletons.llms.md#pyfixest.core.detect_singletons.detect_singletons) | Detect singletons in a dataset. |
| [DroppedRowCounts](../reference/estimation.state.DroppedRowCounts.llms.md#pyfixest.estimation.state.DroppedRowCounts) | Counts of rows removed at each sample-filtering stage. |
| [EstimationOptions](../reference/estimation.state.EstimationOptions.llms.md#pyfixest.estimation.state.EstimationOptions) | Estimation options a fitted model was built with. |
| [EstimationSample](../reference/estimation.state.EstimationSample.llms.md#pyfixest.estimation.state.EstimationSample) | Summary of the sample used to fit a model. |
| [EventStudyDesign](../reference/did.saturated_twfe.EventStudyDesign.llms.md#pyfixest.did.saturated_twfe.EventStudyDesign) | Event-study design a fitted event study was estimated on. |
| [Feglm](../reference/estimation.models.feglm_.Feglm.llms.md#pyfixest.estimation.models.feglm_.Feglm) | Fitted generalized linear model returned by `pf.feglm()`. |
| [Feiv](../reference/estimation.models.feiv_.Feiv.llms.md#pyfixest.estimation.models.feiv_.Feiv) | Fitted instrumental-variables model returned by `pf.feols()`. |
| [Feols](../reference/estimation.models.feols_.Feols.llms.md#pyfixest.estimation.models.feols_.Feols) | Fitted linear model returned by `pf.feols()`. |
| [Fepois](../reference/estimation.models.fepois_.Fepois.llms.md#pyfixest.estimation.models.fepois_.Fepois) | Fitted Poisson model returned by `pf.fepois()`. |
| [FirstStage](../reference/estimation.state.FirstStage.llms.md#pyfixest.estimation.state.FirstStage) | First-stage regression retained by a fitted 2SLS model. |
| [FirstStageDiagnostics](../reference/estimation.state.FirstStageDiagnostics.llms.md#pyfixest.estimation.state.FirstStageDiagnostics) | Instrument-strength diagnostics of a 2SLS first stage. |
| [fit.aggregate() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.aggregate) | Aggregate cohort-specific event-study estimates by event time. |
| [fit.ccv()](../reference/estimation.models.feols_.Feols.ccv.llms.md#pyfixest.estimation.models.feols_.Feols.ccv) | Compute the causal cluster variance following Abadie et al. (QJE 2023). |
| [fit.coef()](../reference/estimation.models.feols_.Feols.coef.llms.md#pyfixest.estimation.models.feols_.Feols.coef) | Estimated coefficients as a pandas `Series`. |
| [fit.coefplot()](../reference/estimation.models.feols_.Feols.coefplot.llms.md#pyfixest.estimation.models.feols_.Feols.coefplot) | Plot model coefficients. |
| [fit.collinearity.any_dropped (CollinearityCheck)](../reference/estimation.state.CollinearityCheck.llms.md#pyfixest.estimation.state.CollinearityCheck.any_dropped) | Whether the check removed at least one column. |
| [fit.collinearity.select() (CollinearityCheck)](../reference/estimation.state.CollinearityCheck.llms.md#pyfixest.estimation.state.CollinearityCheck.select) | Return `columns` without the columns this check dropped. |
| [fit.confint()](../reference/estimation.models.feols_.Feols.confint.llms.md#pyfixest.estimation.models.feols_.Feols.confint) | Compute pointwise, simultaneous or SAVI confidence intervals. |
| [fit.decompose()](../reference/estimation.models.feols_.Feols.decompose.llms.md#pyfixest.estimation.models.feols_.Feols.decompose) | Implement the Gelbach (2016) decomposition method for mediation analysis. |
| [fit.etable()](../reference/estimation.models.feols_.Feols.etable.llms.md#pyfixest.estimation.models.feols_.Feols.etable) | Create a regression table. |
| [fit.evalue()](../reference/estimation.models.feols_.Feols.evalue.llms.md#pyfixest.estimation.models.feols_.Feols.evalue) | Compute coefficient-wise asymptotic SAVI e-values. |
| [fit.fixef()](../reference/estimation.models.feols_.Feols.fixef.llms.md#pyfixest.estimation.models.feols_.Feols.fixef) | Recover fixed-effect estimates for a fitted model. |
| [fit.fixef_counts.fixef_dof (FixedEffectCounts)](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts.fixef_dof) | Degrees of freedom consumed by the fixed effects. |
| [fit.fixef_counts.n_fixef (FixedEffectCounts)](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts.n_fixef) | Number of fixed effects with intercepts; `Y ~ X | f1 + f2[[z]]` has one. |
| [fit.fixef_counts.n_levels (FixedEffectCounts)](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts.n_levels) | Levels summed over the fixed effects with intercepts. |
| [fit.fixef_counts.n_slope_coefficients (FixedEffectCounts)](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts.n_slope_coefficients) | Number of varying-slope coefficients, one per level and slope. |
| [fit.fixef_estimates.fixed_effects\[formulaic_column\].level_labels() (FixedEffect)](../reference/estimation.state.FixedEffect.llms.md#pyfixest.estimation.state.FixedEffect.level_labels) | Combine values of fixed effect levels into comma-separated string. |
| [fit.iplot()](../reference/estimation.models.feols_.Feols.iplot.llms.md#pyfixest.estimation.models.feols_.Feols.iplot) | Plot coefficients generated by `i()` terms. |
| [fit.iplot() (LPDID)](../reference/did.lpdid.LPDID.llms.md#pyfixest.did.lpdid.LPDID.iplot) | Create coefficient plots. |
| [fit.iplot() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.iplot) | Plot one event-time curve per cohort with pointwise 95% confidence intervals. |
| [fit.iplot_aggregate() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.iplot_aggregate) | Plot the aggregated event-study estimates. |
| [fit.IV_Diag() (Feiv)](../reference/estimation.models.feiv_.Feiv.IV_Diag.llms.md#pyfixest.estimation.models.feiv_.Feiv.IV_Diag) | Compute weak-instrument diagnostics for the first stage. |
| [fit.model.fixef (ModelDescription)](../reference/estimation.state.ModelDescription.llms.md#pyfixest.estimation.state.ModelDescription.fixef) | The fixed effects in the `+`-joined spelling of the formula. |
| [fit.model.formula (ModelDescription)](../reference/estimation.state.ModelDescription.llms.md#pyfixest.estimation.state.ModelDescription.formula) | The expanded formula, preserving quoting, expressions, and intercepts. |
| [fit.model.has_fixef (ModelDescription)](../reference/estimation.state.ModelDescription.llms.md#pyfixest.estimation.state.ModelDescription.has_fixef) | Whether the model absorbs fixed effects. |
| [fit.model.parsed_formula.absorbs_intercept (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.absorbs_intercept) | Whether any fixed effect supplies group-specific intercepts. |
| [fit.model.parsed_formula.as_first_stage() (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.as_first_stage) | Return the parsed OLS specification for an IV first stage. |
| [fit.model.parsed_formula.dependent (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.dependent) | The dependent variable. |
| [fit.model.parsed_formula.endogenous (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.endogenous) | Terms for the endogenous regressor in an IV formula. |
| [fit.model.parsed_formula.exogenous (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.exogenous) | Terms for the exogenous regressors. |
| [fit.model.parsed_formula.fixed_effect_slopes (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.fixed_effect_slopes) | Distinct varying-slope terms in normalized specification order. |
| [fit.model.parsed_formula.fixed_effect_specifications (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.fixed_effect_specifications) | Fixed effects represented as symbolic `within::Effect` terms. |
| [fit.model.parsed_formula.fixed_effects (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.fixed_effects) | The fixed effects of a formula. |
| [fit.model.parsed_formula.fixed_effects_key (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.fixed_effects_key) | Rendered fixed effects, grouping models that share demeaning caches. |
| [fit.model.parsed_formula.formulaic_fixed_effects (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.formulaic_fixed_effects) | Fixed-effect level terms in Formulaic’s internal representation. |
| [fit.model.parsed_formula.has_varying_slopes (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.has_varying_slopes) | Whether any fixed effect has varying slopes, as in `f1[z]`. |
| [fit.model.parsed_formula.instruments (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.instruments) | Terms for the instruments in an IV formula. |
| [fit.model.parsed_formula.is_fixed_effects (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.is_fixed_effects) | Boolean indicating whether the formula is a fixed effects specification. |
| [fit.model.parsed_formula.is_instrumental_variable (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.is_instrumental_variable) | Boolean indicating whether the formula is an instrumental variable specification. |
| [fit.model.parsed_formula.render() (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.render) | Render an expanded formula preserving lookup and expression semantics. |
| [fit.model.parsed_formula.second_stage (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.second_stage) | Parsed response and regressors for second-stage materialization. |
| [fit.model_matrix.column_keys() (ModelMatrix)](../reference/estimation.state.ModelMatrix.llms.md#pyfixest.estimation.state.ModelMatrix.column_keys) | Key the columns of one frame by their rendered term and name. |
| [fit.model_matrix.without_rows() (ModelMatrix)](../reference/estimation.state.ModelMatrix.llms.md#pyfixest.estimation.state.ModelMatrix.without_rows) | Return a shallow copy without `rows`, counted under `stage`. |
| [fit.observation_weights.is_weighted (ObservationWeights)](../reference/estimation.state.ObservationWeights.llms.md#pyfixest.estimation.state.ObservationWeights.is_weighted) | Whether this state contains user-supplied observation weights. |
| [fit.options.fixef_tol (EstimationOptions)](../reference/estimation.state.EstimationOptions.llms.md#pyfixest.estimation.state.EstimationOptions.fixef_tol) | Stopping tolerance of the demeaner. |
| [fit.options.has_weights (EstimationOptions)](../reference/estimation.state.EstimationOptions.llms.md#pyfixest.estimation.state.EstimationOptions.has_weights) | Whether the fit used user-supplied observation weights. |
| [fit.options.retention (EstimationOptions)](../reference/estimation.state.EstimationOptions.llms.md#pyfixest.estimation.state.EstimationOptions.retention) | Retention policy applied when cleaning up the fitted model. |
| [fit.plot_ritest()](../reference/estimation.models.feols_.Feols.plot_ritest.llms.md#pyfixest.estimation.models.feols_.Feols.plot_ritest) | Plot the distribution of stored randomization inference statistics. |
| [fit.predict()](../reference/estimation.models.feols_.Feols.predict.llms.md#pyfixest.estimation.models.feols_.Feols.predict) | Compute fitted values or out-of-sample predictions. |
| [fit.predict() (Feglm)](../reference/estimation.models.feglm_.Feglm.predict.llms.md#pyfixest.estimation.models.feglm_.Feglm.predict) | Return predicted values from a fitted GLM. |
| [fit.pvalue()](../reference/estimation.models.feols_.Feols.pvalue.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue) | Coefficient p-values as a pandas `Series`. |
| [fit.pvalue_savi()](../reference/estimation.models.feols_.Feols.pvalue_savi.llms.md#pyfixest.estimation.models.feols_.Feols.pvalue_savi) | Compute coefficient-wise asymptotic SAVI sequential p-values. |
| [fit.resid()](../reference/estimation.models.feols_.Feols.resid.llms.md#pyfixest.estimation.models.feols_.Feols.resid) | Fitted model residuals. |
| [fit.resid() (Feglm)](../reference/estimation.models.feglm_.Feglm.resid.llms.md#pyfixest.estimation.models.feglm_.Feglm.resid) | Return residuals from a fitted GLM. |
| [fit.ritest()](../reference/estimation.models.feols_.Feols.ritest.llms.md#pyfixest.estimation.models.feols_.Feols.ritest) | Run a randomization inference test for one coefficient. |
| [fit.sample_info.dropped_by_stage.total (DroppedRowCounts)](../reference/estimation.state.DroppedRowCounts.llms.md#pyfixest.estimation.state.DroppedRowCounts.total) | Number of dropped rows over all stages. |
| [fit.se()](../reference/estimation.models.feols_.Feols.se.llms.md#pyfixest.estimation.models.feols_.Feols.se) | Coefficient standard errors as a pandas `Series`. |
| [fit.summary()](../reference/estimation.models.feols_.Feols.summary.llms.md#pyfixest.estimation.models.feols_.Feols.summary) | Print a model summary. |
| [fit.summary() (LPDID)](../reference/did.lpdid.LPDID.llms.md#pyfixest.did.lpdid.LPDID.summary) | Return the coefficient table as a pandas `DataFrame`. |
| [fit.summary() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.summary) | Print the model summary of the underlying saturated `Feols` fit. |
| [fit.test_treatment_heterogeneity() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.test_treatment_heterogeneity) | Wald test on post-treatment cohort-specific event-study coefficients. |
| [fit.tidy()](../reference/estimation.models.feols_.Feols.tidy.llms.md#pyfixest.estimation.models.feols_.Feols.tidy) | Tidy model outputs. |
| [fit.tidy() (LPDID)](../reference/did.lpdid.LPDID.llms.md#pyfixest.did.lpdid.LPDID.tidy) | Return the coefficient table as a pandas `DataFrame`. |
| [fit.tidy() (SaturatedEventStudy)](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy.tidy) | Return the coefficient table of the underlying saturated `Feols` fit. |
| [fit.tstat()](../reference/estimation.models.feols_.Feols.tstat.llms.md#pyfixest.estimation.models.feols_.Feols.tstat) | Coefficient t-statistics as a pandas `Series`. |
| [fit.update()](../reference/estimation.models.feols_.Feols.update.llms.md#pyfixest.estimation.models.feols_.Feols.update) | Update coefficients for new observations using Sherman-Morrison formula. |
| [fit.variance_covariance.spec.is_clustered (VcovSpec)](../reference/estimation.state.VcovSpec.llms.md#pyfixest.estimation.state.VcovSpec.is_clustered) | Whether the estimator clusters on at least one variable. |
| [fit.vcov()](../reference/estimation.models.feols_.Feols.vcov.llms.md#pyfixest.estimation.models.feols_.Feols.vcov) | Update a fitted model’s variance-covariance matrix and inference in place. |
| [fit.wald_test()](../reference/estimation.models.feols_.Feols.wald_test.llms.md#pyfixest.estimation.models.feols_.Feols.wald_test) | Conduct Wald test. |
| [fit.wildboottest()](../reference/estimation.models.feols_.Feols.wildboottest.llms.md#pyfixest.estimation.models.feols_.Feols.wildboottest) | Run a wild bootstrap test for one coefficient. |
| [FitStatistics](../reference/estimation.state.FitStatistics.llms.md#pyfixest.estimation.state.FitStatistics) | Goodness-of-fit measures of a fitted model. |
| [FittedValues](../reference/estimation.state.FittedValues.llms.md#pyfixest.estimation.state.FittedValues) | In-sample fitted values on the link and response scales. |
| [FixedEffect](../reference/estimation.state.FixedEffect.llms.md#pyfixest.estimation.state.FixedEffect) | Columnar coefficient data belonging to one fixed effect. |
| [FixedEffectCounts](../reference/estimation.state.FixedEffectCounts.llms.md#pyfixest.estimation.state.FixedEffectCounts) | Level counts of the absorbed fixed effects in the estimation sample. |
| [FixedEffectEstimates](../reference/estimation.state.FixedEffectEstimates.llms.md#pyfixest.estimation.state.FixedEffectEstimates) | Fixed-effect estimates recovered by `fixef()`. |
| [FixestMulti](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti) | Fitted-model container returned by a multiple-estimation call. |
| [Formula](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula) | A formulaic-compliant formula. |
| [Formula.parse() (Formula)](../reference/estimation.formula.parse.Formula.llms.md#pyfixest.estimation.formula.parse.Formula.parse) | Parse a formula into one `Formula` per expanded model. |
| [GelbachDecomposition](../reference/estimation.post_estimation.decomposition.GelbachDecomposition.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachDecomposition) | Fitted Gelbach decomposition returned by `fit.decompose()`. |
| [GelbachResults](../reference/estimation.post_estimation.decomposition.GelbachResults.llms.md#pyfixest.estimation.post_estimation.decomposition.GelbachResults) | Coefficient decomposition and mediator contributions returned by Gelbach estimation. |
| [GlmEstimationOptions](../reference/estimation.state.GlmEstimationOptions.llms.md#pyfixest.estimation.state.GlmEstimationOptions) | Estimation options of a GLM fit, including IWLS controls. |
| [GlmWorkingState](../reference/estimation.state.GlmWorkingState.llms.md#pyfixest.estimation.state.GlmWorkingState) | Final demeaned IWLS state of a GLM fit. |
| [i()](../reference/estimation.formula.transforms.factor_interaction.factor_interaction.llms.md#pyfixest.estimation.formula.transforms.factor_interaction.factor_interaction) | Encode categorical regressors and interactions with `i()` in a model formula. |
| [instance.build_duration_seconds (Preconditioner)](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner.build_duration_seconds) | Time in seconds spent building this preconditioner. |
| [instance.config (Preconditioner)](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner.config) | Complete normalized configuration used to build this preconditioner. |
| [instance.ncols (Preconditioner)](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner.ncols) | Number of columns (DOFs). |
| [instance.nrows (Preconditioner)](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner.nrows) | Number of rows (DOFs). |
| [LPDID](../reference/did.lpdid.LPDID.llms.md#pyfixest.did.lpdid.LPDID) | Fitted local-projections difference-in-differences model returned by `pf.lpdid()`. |
| [LsmrDemeaner](../reference/demeaners.LsmrDemeaner.llms.md#pyfixest.demeaners.LsmrDemeaner) | Configure sparse LSMR demeaning of fixed effects. |
| [MapDemeaner](../reference/demeaners.MapDemeaner.llms.md#pyfixest.demeaners.MapDemeaner) | Method of Alternating Projections (MAP) demeaner. |
| [ModelDescription](../reference/estimation.state.ModelDescription.llms.md#pyfixest.estimation.state.ModelDescription) | What a fitted model estimates: its formula, estimator, and design names. |
| [ModelMatrix](../reference/estimation.state.ModelMatrix.llms.md#pyfixest.estimation.state.ModelMatrix) | Filter and organize the model matrix produced by Formulaic by input role. |
| [models.coefplot() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.coefplot) | Plot coefficients across all fitted models. |
| [models.confint() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.confint) | Return 95% confidence intervals for all fitted models. |
| [models.etable() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.etable) | Create a regression table for all fitted models. |
| [models.fetch_model() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.fetch_model) | Return one fitted model by position or key. |
| [models.iplot() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.iplot) | Plot coefficients generated by `i()` terms across all fitted models. |
| [models.summary() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.summary) | Print a summary for all fitted models. |
| [models.tidy() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.tidy) | Return the coefficient tables of all fitted models as one DataFrame. |
| [models.to_list() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.to_list) | Return a list of all fitted models. |
| [models.vcov() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.vcov) | Update the inference of all fitted models in place. |
| [models.wildboottest() (FixestMulti)](../reference/estimation.FixestMulti_.FixestMulti.llms.md#pyfixest.estimation.FixestMulti_.FixestMulti.wildboottest) | Run a wild bootstrap test across all fitted models. |
| [ObservationWeights](../reference/estimation.state.ObservationWeights.llms.md#pyfixest.estimation.state.ObservationWeights) | Canonical observation weights retained by a fitted model. |
| [ObservationWeights.from_values() (ObservationWeights)](../reference/estimation.state.ObservationWeights.llms.md#pyfixest.estimation.state.ObservationWeights.from_values) | Construct canonical weighted state from user-scale weights. |
| [ObservationWeights.unweighted() (ObservationWeights)](../reference/estimation.state.ObservationWeights.llms.md#pyfixest.estimation.state.ObservationWeights.unweighted) | Construct the representation of an unweighted fit. |
| [pf.bonferroni()](../reference/estimation.post_estimation.multcomp.bonferroni.llms.md#pyfixest.estimation.post_estimation.multcomp.bonferroni) | Compute Bonferroni adjusted p-values for multiple testing. |
| [pf.coefplot()](../reference/report.coefplot.llms.md#pyfixest.report.coefplot) | Plot model coefficients with confidence intervals. |
| [pf.did2s()](../reference/did.estimation.did2s.llms.md#pyfixest.did.estimation.did2s) | Estimate a difference-in-differences model with Gardner’s two-stage DID2S estimator. |
| [pf.etable()](../reference/report.etable.llms.md#pyfixest.report.etable) | Generate a table summarizing the results of multiple regression models. |
| [pf.event_study()](../reference/did.estimation.event_study.llms.md#pyfixest.did.estimation.event_study) | Estimate a difference-in-differences or event-study model. |
| [pf.feglm()](../reference/estimation.api.feglm.feglm.llms.md#pyfixest.estimation.api.feglm.feglm) | Estimate generalized linear models with fixed effects. |
| [pf.feols()](../reference/estimation.api.feols.feols.llms.md#pyfixest.estimation.api.feols.feols) | Estimate linear OLS or 2SLS models with high-dimensional fixed effects. |
| [pf.fepois()](../reference/estimation.api.fepois.fepois.llms.md#pyfixest.estimation.api.fepois.fepois) | Estimate Poisson regression with fixed effects via the `ppmlhdfe` IWLS solver. |
| [pf.get_bartik_data()](../reference/utils.dgps.get_bartik_data.llms.md#pyfixest.utils.dgps.get_bartik_data) | Synthetic data for a Bartik (shift-share) IV application on immigration and wages. |
| [pf.get_data()](../reference/utils.utils.get_data.llms.md#pyfixest.utils.utils.get_data) | Create a random example data set. |
| [pf.get_encouragement_data()](../reference/utils.dgps.get_encouragement_data.llms.md#pyfixest.utils.dgps.get_encouragement_data) | Synthetic data for an A/B encouragement design IV application. |
| [pf.get_ivf_data()](../reference/utils.dgps.get_ivf_data.llms.md#pyfixest.utils.dgps.get_ivf_data) | Synthetic data for the motherhood penalty IV application (IVF instrument). |
| [pf.get_motherhood_event_study_data()](../reference/utils.dgps.get_motherhood_event_study_data.llms.md#pyfixest.utils.dgps.get_motherhood_event_study_data) | Generate a fertility-timing panel for motherhood-penalty event studies. |
| [pf.get_ssc()](../reference/utils.utils.get_ssc.llms.md#pyfixest.utils.utils.get_ssc) | Compute the adjustment factor and the degrees of freedom. |
| [pf.get_twin_data()](../reference/utils.dgps.get_twin_data.llms.md#pyfixest.utils.dgps.get_twin_data) | Generate twin study data for returns to education. |
| [pf.get_worker_panel()](../reference/utils.dgps.get_worker_panel.llms.md#pyfixest.utils.dgps.get_worker_panel) | Generate a worker-firm panel dataset with two-way fixed effects. |
| [pf.iplot()](../reference/report.iplot.llms.md#pyfixest.report.iplot) | Plot coefficients created by `i()` with confidence intervals. |
| [pf.lpdid()](../reference/did.estimation.lpdid.llms.md#pyfixest.did.estimation.lpdid) | Estimate a difference-in-differences or event-study model via local projections. |
| [pf.optimal_mixture_precision()](../reference/estimation.post_estimation.savi.optimal_mixture_precision.llms.md#pyfixest.estimation.post_estimation.savi.optimal_mixture_precision) | Choose mixture precision for a SAVI confidence sequence at a planned sample size. |
| [pf.panelview()](../reference/did.visualize.panelview.llms.md#pyfixest.did.visualize.panelview) | Plot panel treatment status or outcome histories across periods for each unit. |
| [pf.qplot()](../reference/report.qplot.llms.md#pyfixest.report.qplot) | Plot coefficient estimates and 95% intervals across fitted quantiles. |
| [pf.quantreg()](../reference/estimation.api.quantreg.quantreg.llms.md#pyfixest.estimation.api.quantreg.quantreg) | Estimate conditional quantiles via the Portnoy and Koenker (1997) interior-point solver. |
| [pf.rwolf()](../reference/estimation.post_estimation.multcomp.rwolf.llms.md#pyfixest.estimation.post_estimation.multcomp.rwolf) | Compute Romano-Wolf adjusted p-values for multiple testing. |
| [pf.ssc()](../reference/utils.utils.ssc.llms.md#pyfixest.utils.utils.ssc) | Choose a small-sample correction for inference. |
| [pf.summary()](../reference/report.summary.llms.md#pyfixest.report.summary) | Print a summary for each fitted model. |
| [pf.wyoung()](../reference/estimation.post_estimation.multcomp.wyoung.llms.md#pyfixest.estimation.post_estimation.multcomp.wyoung) | Compute Westfall-Young adjusted p-values for multiple testing. |
| [Preconditioner](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner) | A pre-built preconditioner; pass it back to skip the factorisation. |
| [Preconditioner.apply() (Preconditioner)](../reference/core.demean.Preconditioner.llms.md#pyfixest.core.demean.Preconditioner.apply) | Apply the preconditioner: `y = M⁻¹ x`. |
| [Quantreg](../reference/estimation.quantreg.quantreg_.Quantreg.llms.md#pyfixest.estimation.quantreg.quantreg_.Quantreg) | Fitted quantile regression model returned by `pf.quantreg()`. |
| [QuantregEstimationOptions](../reference/estimation.state.QuantregEstimationOptions.llms.md#pyfixest.estimation.state.QuantregEstimationOptions) | Estimation options of a quantile-regression fit. |
| [QuantregSolution](../reference/estimation.state.QuantregSolution.llms.md#pyfixest.estimation.state.QuantregSolution) | Solution of the Frisch-Newton interior point solver. |
| [RitestStatistics](../reference/estimation.state.RitestStatistics.llms.md#pyfixest.estimation.state.RitestStatistics) | Randomization-inference draws, sample statistic, and p-value. |
| [SandwichComponents](../reference/estimation.state.SandwichComponents.llms.md#pyfixest.estimation.state.SandwichComponents) | Components used to compute a sandwich variance-covariance matrix. |
| [SaturatedEventStudy](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md#pyfixest.did.saturated_twfe.SaturatedEventStudy) | Saturated event study with cohort-specific effect curves. |
| [SmallSampleCorrection](../reference/utils.utils.SmallSampleCorrection.llms.md#pyfixest.utils.utils.SmallSampleCorrection) | Result returned by `pf.get_ssc()`. |
| [Ssc](../reference/utils.utils.ssc.llms.md#pyfixest.utils.utils.Ssc) | Small-sample correction options. |
| [Ssc.from_mapping() (Ssc)](../reference/utils.utils.ssc.llms.md#pyfixest.utils.utils.Ssc.from_mapping) | Build from a legacy `{"k_adj": ..., "k_fixef": ..., ...}` dict. |
| [VarianceCovariance](../reference/estimation.state.VarianceCovariance.llms.md#pyfixest.estimation.state.VarianceCovariance) | Variance-covariance estimate of the coefficients and its building blocks. |
| [VcovSpec](../reference/estimation.state.VcovSpec.llms.md#pyfixest.estimation.state.VcovSpec) | The requested variance estimator, parsed from the `vcov` argument. |
| [VcovSpec.from_user_input() (VcovSpec)](../reference/estimation.state.VcovSpec.llms.md#pyfixest.estimation.state.VcovSpec.from_user_input) | Parse and validate the `vcov` and `vcov_kwargs` arguments. |
| [WaldTest](../reference/estimation.state.WaldTest.llms.md#pyfixest.estimation.state.WaldTest) | Wald test of a linear hypothesis `R @ beta = q`. |
| [WithinIvData](../reference/estimation.state.WithinIvData.llms.md#pyfixest.estimation.state.WithinIvData) | Dependent variable, regressors, and instruments after demeaning. |
| [WithinLinearData](../reference/estimation.state.WithinLinearData.llms.md#pyfixest.estimation.state.WithinLinearData) | Dependent variable and regressors after demeaning by fixed effects. |
