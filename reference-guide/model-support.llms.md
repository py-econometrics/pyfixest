# Model support for post-estimation

Check model capabilities alongside design, weight, fixed-effect, and variance-estimator restrictions.

Fitted-model classes share methods through inheritance, so not every method on a fit works for every estimator or design. Inspect [`fit.capabilities`](../reference/estimation.state.Capabilities.llms.md) on any fit to see what it supports; the table below is generated directly from representative fits.

    |                                          | OLS   | OLS (varying slopes)   | IV   | Poisson   | GLM logit   | Quantile   | DID2S   |
    |:-----------------------------------------|:------|:-----------------------|:-----|:----------|:------------|:-----------|:--------|
    | Update variance estimator (`fit.vcov()`) | Yes   | Yes                    | Yes  | Yes       | Yes         | Yes        | No      |
    | CRV3 variance estimator                  | Yes   | No                     | No   | Yes       | No          | No         | No      |
    | NW and DK variance estimators            | Yes   | No                     | Yes  | Yes       | Yes         | No         | No      |
    | Multiway clustering                      | Yes   | Yes                    | Yes  | Yes       | Yes         | No         | No      |
    | Wild bootstrap                           | Yes   | No                     | No   | No        | No          | No         | No      |
    | Causal cluster variance                  | Yes   | Yes                    | No   | No        | No          | No         | No      |
    | Gelbach decomposition                    | Yes   | No                     | No   | No        | No          | No         | No      |
    | Point prediction                         | Yes   | No                     | No   | Yes       | Yes         | Yes        | No      |
    | Prediction standard errors and intervals | Yes   | Yes                    | No   | No        | No          | No         | No      |
    | Fixed-effect recovery                    | Yes   | No                     | No   | Yes       | Yes         | No         | No      |
    | Randomization inference                  | Yes   | No                     | No   | Yes       | No          | No         | No      |
    | Sherman-Morrison update                  | Yes   | Yes                    | No   | No        | No          | No         | No      |
    | Anytime-valid inference                  | Yes   | Yes                    | No   | No        | No          | No         | No      |

A **Yes** in `fit.capabilities` can still carry design, weight, fixed-effect, or retention conditions:

| Operation | Additional restrictions |
|----|----|
| [`predict()`](../reference/estimation.models.feols_.Feols.predict.llms.md) | Prediction standard errors (`se_fit=True`) and intervals (`interval="prediction"`) require unweighted OLS with no fixed effects. For GLMs, see [`Feglm.predict()`](../reference/estimation.models.feglm_.Feglm.predict.llms.md): default is the link scale. |
| [`fixef()`](../reference/estimation.models.feols_.Feols.fixef.llms.md) | Requires absorbed fixed effects and retained data (`store_data=True, lean=False`). |
| [`wildboottest()`](../reference/estimation.models.feols_.Feols.wildboottest.llms.md) | Unweighted OLS with at most one cluster variable, plus the optional `wildboottest` package. |
| [`ritest()`](../reference/estimation.models.feols_.Feols.ritest.llms.md) | Unweighted OLS (without IV or varying slopes) or unweighted Poisson, with retained data (`store_data=True, lean=False`). |
| [`ccv()`](../reference/estimation.models.feols_.Feols.ccv.llms.md) | Binary treatment, no fixed effects, no observation weights, and retained data (`store_data=True, lean=False`). |
| [`decompose()`](../reference/estimation.models.feols_.Feols.decompose.llms.md) | No analytic weights; frequency weights require `only_coef=True`; clustered bootstrap supports one cluster variable; requires `lean=False` (and `store_data=True` with fixed effects or clustering). |
| [`update()`](../reference/estimation.models.feols_.Feols.update.llms.md) | Unweighted OLS with no fixed effects and `lean=False`. Returns updated coefficients without mutating the fit. |
| SAVI methods | Unweighted OLS with no fixed effects, using `iid`, `hetero`, `HC1`, `HC2`, or `HC3`. See [anytime-valid inference](../how-to/anytime-valid-inference.llms.md). |
| Variance estimators | `HC2` and `HC3` require no fixed effects and no instruments (OLS or GLM). `NW` and `DK` reject `fweights`. Quantile regression supports `nid`, `iid`, `hetero` (`HC1`–`HC3` alias to `hetero`), and one-way `CRV1`. |

Basic coefficient accessors (`tidy()`, `coef()`, `se()`, `tstat()`, `pvalue()`, `confint()`) work on all standard fitted models. [Retention options](../reference-guide/model-retention.llms.md) can remove state needed for residuals, prediction, fixed-effect recovery, or updating standard errors.

For difference-in-differences fits, `did2s()` standard errors account for first-stage estimation, so change clustering by refitting with `cluster=` instead of calling `fit.vcov()`. `lpdid()` and saturated event studies expose their own methods; see the [DiD tutorial](../tutorials/difference-in-differences.llms.md).

See also [working with fitted models](../reference-guide/fitted-models.llms.md) and [errors and remedies](../reference-guide/errors.llms.md).
