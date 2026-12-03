# Working with fitted models

Choose an estimator, inspect a fitted model, compare models, and run post-estimation methods.

Calling `pf.feols()`, `pf.fepois()`, `pf.feglm()`, or `pf.quantreg()` returns a fitted model. Use methods on the fit to read coefficients, compute predictions, or update standard errors, and pass fits to package functions like `pf.etable()` to compare models. See [model support](../reference-guide/model-support.llms.md) for which operations each estimator supports.

## Choose an estimator

| Model | Estimation function | Fitted model class |
|----|----|----|
| Linear regression with optional fixed effects | [`pf.feols()`](../reference/estimation.api.feols.feols.llms.md) | [`Feols`](../reference/estimation.models.feols_.Feols.llms.md) |
| Instrumental variables and 2SLS | [`pf.feols()`](../reference/estimation.api.feols.feols.llms.md), using `[endogenous ~ instruments]` | [`Feiv`](../reference/estimation.models.feiv_.Feiv.llms.md) |
| Poisson regression | [`pf.fepois()`](../reference/estimation.api.fepois.fepois.llms.md) | [`Fepois`](../reference/estimation.models.fepois_.Fepois.llms.md) |
| Logit, probit, Gaussian, or Poisson GLM | [`pf.feglm()`](../reference/estimation.api.feglm.feglm.llms.md), with `family=` | A family-specific GLM class |
| Conditional quantiles | [`pf.quantreg()`](../reference/estimation.api.quantreg.quantreg.llms.md) | [`Quantreg`](../reference/estimation.quantreg.quantreg_.Quantreg.llms.md) (fixed effects are unsupported) |

``` python
import pyfixest as pf

data = pf.get_data(N=200, seed=1234)
fit = pf.feols("Y ~ X1 + X2 | f1", data, vcov={"CRV1": "f1"})
fit.tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|) | 2.5%      | 97.5%    |
|-------------|-----------|------------|-----------|-------------|-----------|----------|
| Coefficient |           |            |           |             |           |          |
| X1          | -0.165802 | 0.117460   | -1.411571 | 0.183476    | -0.421725 | 0.090120 |
| X2          | 0.209171  | 0.032818   | 6.373601  | 0.000035    | 0.137666  | 0.280676 |

## Inspect one fit

| Task | Access |
|----|----|
| Coefficient table as a DataFrame | [`fit.tidy()`](../reference/estimation.models.feols_.Feols.tidy.llms.md) |
| Named estimates, standard errors, test statistics, or p-values | [`fit.coef()`](../reference/estimation.models.feols_.Feols.coef.llms.md), [`fit.se()`](../reference/estimation.models.feols_.Feols.se.llms.md), [`fit.tstat()`](../reference/estimation.models.feols_.Feols.tstat.llms.md), [`fit.pvalue()`](../reference/estimation.models.feols_.Feols.pvalue.llms.md) |
| Confidence intervals | [`fit.confint(alpha=0.05)`](../reference/estimation.models.feols_.Feols.confint.llms.md); `alpha` is the significance level |
| Fit statistics | [`fit.fitstat`](../reference/estimation.state.FitStatistics.llms.md) (undefined measures are `NaN`) |
| Estimation sample and dropped rows | [`fit.sample_info`](../reference/estimation.state.EstimationSample.llms.md) |
| Model formula and estimator metadata | [`fit.model`](../reference/estimation.state.ModelDescription.llms.md) |
| Estimation options | [`fit.options`](../reference/estimation.state.EstimationOptions.llms.md) |
| Variance-covariance matrix and variance estimator | [`fit.variance_covariance`](../reference/estimation.state.VarianceCovariance.llms.md) |
| IV first-stage fit and diagnostics | [`fit.first_stage`](../reference/estimation.state.FirstStage.llms.md); [`fit.IV_Diag()`](../reference/estimation.models.feiv_.Feiv.IV_Diag.llms.md) |

Accessors such as `fit.coef()` are methods, while structured state such as `fit.fitstat` (with fields like `rmse` and `r2`) lives on attributes. See the [fitted state reference](../reference/index.llms.md#fitted-state) for the full list.

``` python
fit.fitstat.rmse, fit.sample_info.n_rows, fit.model.formula
```

    (np.float64(1.435740446449307), 197, 'Y ~ X1 + X2 | f1')

## Predict and change inference

With no arguments, [`fit.predict()`](../reference/estimation.models.feols_.Feols.predict.llms.md) returns fitted values in estimation-sample order. Pass `newdata=` to predict on another DataFrame; rows with missing regressors or unseen levels return `NaN` (except missing Poisson offsets, which raise `ValueError`). For GLMs, [`predict()`](../reference/estimation.models.feglm_.Feglm.predict.llms.md) defaults to the link scale (`type="link"`), so pass `type="response"` for predicted means or probabilities.

``` python
fit.predict(newdata=data.head())
```

    array([ 2.43663396,         nan,         nan, -1.8588266 ,  1.25888056])

[`fit.vcov()`](../reference/estimation.models.feols_.Feols.vcov.llms.md) updates inference **in place** and returns the same fitted model without refitting the coefficients. Check [model support](../reference-guide/model-support.llms.md) and [data retention](../reference-guide/model-retention.llms.md) before changing the variance estimator.

``` python
fit.vcov("HC1").tidy()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%    |
|-------------|-----------|------------|-----------|--------------|-----------|----------|
| Coefficient |           |            |           |              |           |          |
| X1          | -0.165802 | 0.143393   | -1.156281 | 2.490816e-01 | -0.448729 | 0.117124 |
| X2          | 0.209171  | 0.038246   | 5.469151  | 1.477530e-07 | 0.133709  | 0.284633 |

[`fit.fixef()`](../reference/estimation.models.feols_.Feols.fixef.llms.md) recovers the absorbed fixed-effect estimates and stores them on `fit.fixef_estimates`. With two or more fixed effects, individual level intercepts depend on normalization (see [`fit.fixef()`](../reference/estimation.models.feols_.Feols.fixef.llms.md)); for GLMs, estimates are on the link scale.

## Work with several fits

Formulas with stepwise operators, multiple dependent variables, sample splits, or multiple quantiles return a [`FixestMulti`](../reference/estimation.FixestMulti_.FixestMulti.llms.md) container. You can inspect its combined tables, extract a single fit, or pass it straight to `pf.etable()` and the plotting functions.

``` python
models = pf.feols("Y ~ sw(X1, X2)", data)
models.tidy()
```

|  |  | Estimate | Std. Error | t value | Pr(\>\|t\|) | 2.5% | 97.5% |
|----|----|----|----|----|----|----|----|
| fml | Coefficient |  |  |  |  |  |  |
| Y ~ 1 + X1 | Intercept | 0.687157 | 0.223417 | 3.075664 | 2.400304e-03 | 0.246546 | 1.127767 |
|  | X1 | -0.113425 | 0.182727 | -0.620731 | 5.354978e-01 | -0.473789 | 0.246940 |
| Y ~ 1 + X2 | Intercept | 0.591448 | 0.135132 | 4.376821 | 1.952095e-05 | 0.324958 | 0.857939 |
|  | X2 | 0.242863 | 0.044046 | 5.513783 | 1.093138e-07 | 0.156000 | 0.329726 |

``` python
first = models.fetch_model(0, print_fml=False)
first.coef()
```

    Coefficient
    Intercept    0.687157
    X1          -0.113425
    Name: Estimate, dtype: float64

`models.to_list()` returns the individual fitted models in estimation order, keeping each fit’s own class (such as `Feiv` or `Fepois`).

## Tables and plots

| Task | Function | Return value |
|----|----|----|
| Print regression summaries | [`pf.summary()`](../reference/report.summary.llms.md) or `fit.summary()` | Prints summary (`None`) |
| Compare estimates in a table | [`pf.etable()`](../reference/report.etable.llms.md) | Controlled by `type=`: Great Tables, DataFrame, Markdown, LaTeX, HTML, Typst, or Word |
| Compare coefficients across models | [`pf.coefplot()`](../reference/report.coefplot.llms.md) | Matplotlib `Figure` or Lets-Plot `PlotSpec`, depending on `plot_backend=` |
| Plot terms generated by `i()` | [`pf.iplot()`](../reference/report.iplot.llms.md) | Same backend choice; use `coefplot()` for ordinary regressors |
| Plot coefficient paths across quantiles | [`pf.qplot()`](../reference/report.qplot.llms.md) | `(figure, axes_array)`; unpack before saving |
| Inspect panel treatment or outcome histories | [`pf.panelview()`](../reference/did.visualize.panelview.llms.md) | Matplotlib `Axes` |

``` python
figure = pf.coefplot(models, plot_backend="matplotlib")
```

Save a Matplotlib figure with `figure.savefig("coefficients.png")`. For quantile paths, unpack first: `figure, axes = pf.qplot(quantile_models)`. See each plotting function’s page for figure-size units, labels, existing axes, and backend options.

For more examples, see [regression tables](../tutorials/regression-tables.llms.md) and [data retention](../reference-guide/model-retention.llms.md).
