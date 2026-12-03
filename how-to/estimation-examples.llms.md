# Estimation and post-estimation examples

estimation

post-estimation

Short recipes from a fitted model to comparisons, predictions, custom transforms, and inference.

This guide collects short, runnable recipes for common workflows—comparing models, adding custom formula transforms, fitting IV or varying-slope models, computing predictions, and updating inference. For full signatures, see the [function reference](../reference/index.llms.md); for how fitted-model classes fit together, see [working with fitted models](../reference-guide/fitted-models.llms.md).

## Fit and compare models

``` python
import numpy as np
import pyfixest as pf

# Synthetic data with regressors, instruments, and fixed effects.
data = pf.get_data(seed=1234)
fit = pf.feols("Y ~ X1 + X2 | f1 + f2", data=data, vcov={"CRV1": "f1"})
fit.tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|--------------|-----------|-----------|
| Coefficient |           |            |            |              |           |           |
| X1          | -0.924046 | 0.061874   | -14.934259 | 3.774758e-15 | -1.050593 | -0.797499 |
| X2          | -0.174107 | 0.014834   | -11.737229 | 1.548539e-12 | -0.204446 | -0.143769 |

Use `fit.coef()`, `fit.se()`, `fit.tstat()`, `fit.pvalue()`, or `fit.confint()` to extract individual columns, and pass either a list of fits or a `FixestMulti` container to `pf.etable()` to compare models side by side:

``` python
fits = pf.feols("Y ~ sw(X1, X2) | f1 + f2", data=data)
pf.etable(fits)
```

[TABLE]

Use `fits.to_list()` to get all individual fits or `fits.fetch_model(0)` for one. See [formula syntax](../tutorials/formula-syntax.llms.md) for cumulative stepwise operators, multiple dependent variables, sample splits, and interactions.

## Supply a custom formula transform

Pass custom functions explicitly via `context`, or use `context=0` to expose names visible where you call the estimation function. Here is a continuous linear spline with a knot at zero and separate slopes on each side:

``` python
def linear_spline(x):
    return np.column_stack([np.minimum(x, 0), np.maximum(x, 0)])


spline_fit = pf.feols(
    "Y ~ linear_spline(X2) | f1 + f2",
    data=data,
    context={"linear_spline": linear_spline},
)
spline_fit.coef()
```

    Coefficient
    linear_spline(X2)[0]   -0.185159
    linear_spline(X2)[1]   -0.157667
    Name: Estimate, dtype: float64

Compare it with manually constructed columns:

``` python
spline_data = data.assign(
    X2_below=np.minimum(data["X2"], 0), X2_above=np.maximum(data["X2"], 0)
)
explicit_fit = pf.feols("Y ~ X2_below + X2_above | f1 + f2", data=spline_data)
pf.etable([spline_fit, explicit_fit])
```

[TABLE]

## Fit an instrumental-variables model

Put endogenous regressors and instruments inside `[endogenous ~ instruments]`. An IV/2SLS call returns a `Feiv` fitted model. Run `IV_Diag()` to compute first-stage diagnostics, then inspect `fit_iv.first_stage`:

``` python
fit_iv = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1 + f2", data=data)
fit_iv.IV_Diag()
fit_iv.first_stage.diagnostics
```

    FirstStageDiagnostics(f_stat=620.0858366798828, p_value=7.162885202056179e-137, eff_f=962.9296256793564)

``` python
pf.etable([fit_iv.first_stage.model, fit_iv])
```

[TABLE]

See the [`Feiv` reference](../reference/estimation.models.feiv_.Feiv.llms.md) for supported diagnostics. Prediction and fixed-effect recovery are unavailable for IV fits; the [model support table](../reference-guide/model-support.llms.md) lists other estimator restrictions.

## Let slopes vary by fixed-effect level

Use `f1[X2]` to let the slope on `X2` vary across levels of `f1`, or `f1[[X2]]` to include only the slopes without level intercepts. Separate several slopes with commas, as in `f1[X2, Z1]`:

``` python
fit_vs = pf.feols("Y ~ X1 | f1[X2] + f2", data=data)
fit_vs_only = pf.feols("Y ~ X1 | f1[[X2, Z1]]", data=data)
pf.etable([fit_vs, fit_vs_only])
```

[TABLE]

Varying slopes require the default `within` demeaner backend. `predict()`, `fixef()`, `wildboottest()`, `ritest()`, `decompose()`, and `CRV3` or HAC inference are not yet supported for varying-slope fits. Slope-only effects such as `f1[[X2]]` do not absorb the intercept, so the model keeps and reports an `Intercept`; write `0 +` in the formula to drop it.

## Predict and recover fixed effects

``` python
fit.predict()[:5]
```

    array([ 3.0633662 , -0.69574129, -0.91240434, -0.46370256, -1.67331154])

``` python
fit.predict(newdata=data.head())
```

    array([ 2.14598761,         nan,         nan,  3.06336415, -0.69574276])

Without `newdata`, `predict()` returns fitted values in estimation-sample order. With `newdata`, it aligns with the supplied rows and returns `NaN` wherever a regressor, categorical level, or fixed-effect level is missing or unseen during fitting (for Poisson models with an `offset`, missing offset values raise `ValueError`). For GLMs, pass `type="response"` to get predictions on the response scale instead of the default link scale.

Recover a tidy table of fixed-effect estimates:

``` python
fixed_effects = fit.fixef()
fixed_effects.head()
```

|     | variable | code | level | coefficient |
|-----|----------|------|-------|-------------|
| 0   | f1       | 0    | 0.0   | 1.112769    |
| 1   | f1       | 1    | 1.0   | 3.453152    |
| 2   | f1       | 2    | 2.0   | -0.677390   |
| 3   | f1       | 3    | 3.0   | 0.727538    |
| 4   | f1       | 4    | 4.0   | -0.781405   |

`fit.fixef()` also populates `fit.fixef_estimates`, whose `sumFE` array holds the fixed-effect contribution for each estimation-sample row. With two or more fixed effects, individual level intercepts depend on the normalization described in [`fit.fixef()`](../reference/estimation.models.feols_.Feols.fixef.llms.md).

## Change inference after fitting

`fit.vcov()` updates the fitted model in place and returns it, so you can chain calls directly:

``` python
fit.vcov("hetero").tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| X1          | -0.924046 | 0.056430   | -16.375018 | 0.0         | -1.034791 | -0.813302 |
| X2          | -0.174107 | 0.015482   | -11.245637 | 0.0         | -0.204491 | -0.143723 |

For simultaneous confidence intervals on selected coefficients, pass `inference_type="simult"`:

``` python
fit.confint(
    keep=["X1", "X2"], exact_match=True, inference_type="simult", reps=999, seed=123
)
```

|     | 2.5%      | 97.5%     |
|-----|-----------|-----------|
| X1  | -1.054424 | -0.793668 |
| X2  | -0.209878 | -0.138337 |

For resampling and specialized inference, see [wild bootstrap](../reference/estimation.models.feols_.Feols.wildboottest.llms.md), [randomization inference](../reference/estimation.models.feols_.Feols.ritest.llms.md), [multiple testing](../reference/estimation.post_estimation.multcomp.rwolf.llms.md), and [sequential inference](../reference/estimation.models.feols_.Feols.evalue.llms.md). When fitting with `lean=True`, choose your variance estimator at estimation time—see [data retention](../reference-guide/model-retention.llms.md) for which operations need retained state.

## Decompose a coefficient difference

The Gelbach decomposition explains the change in a focal coefficient between a short model and the full model. This example computes point estimates only; omit `only_coef=True` (the default is `False`) to include bootstrap inference.

``` python
from pyfixest.utils.dgps import gelbach_data

mediation_data = gelbach_data(nobs=500)
mediation_fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=mediation_data)
decomposition = mediation_fit.decompose(decomp_var="x1", only_coef=True)
decomposition.tidy(panels="levels")
```

|                    | coefficients | panels         |
|--------------------|--------------|----------------|
| effect             |              |                |
| direct_effect      | 4.530482     | Levels (units) |
| full_effect        | 1.041753     | Levels (units) |
| explained_effect   | 3.488729     | Levels (units) |
| unexplained_effect | 1.041753     | Levels (units) |
| x21                | 1.980272     | Levels (units) |
| x22                | 0.512297     | Levels (units) |
| x23                | 0.996160     | Levels (units) |

See [`fit.decompose()`](../reference/estimation.models.feols_.Feols.decompose.llms.md) for grouping regressors, clustering, and the tables and plots on the returned object.
