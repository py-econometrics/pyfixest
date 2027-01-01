# Fixest compatibility

R `fixest` is the default behavioral reference for overlapping pyfixest
features. Match its user-facing names, defaults, formula behavior, estimates,
and inference unless there is a documented reason not to. Formula semantics
follow the Wilkinson conventions instead; see
[ADR 0004](../adr/0004-wilkinson-formula-semantics.md).

An entry records a **decided difference**: for the same input, pyfixest and
`fixest` give different results, names, or errors, and a maintainer chose the
pyfixest behavior. Behavior that matches `fixest` gets no entry. A newly
observed discrepancy is not automatically intentional: open or link an issue
and investigate it instead of adding an entry.

A PR that introduces or changes a decided difference adds or updates its entry
with:

- a precise statement of both behaviors;
- a user or architectural rationale;
- an external reference version;
- permanent tests for the chosen pyfixest behavior and the observed difference;
- human-maintainer review.

A PR that only documents an existing difference cites the existing tests or a
versioned reproduction, such as the one in its issue, and adds no test. This
does not waive numerical evidence for behavior changes.

## Compatibility ledger

### First-stage tests with redundant instruments

**pyfixest:** Instruments that are also controls, as in `Y ~ X1 + [X2 ~ Z1 +
X1]`, are not excluded instruments. Controls take precedence during collinearity
removal, including when the redundant instrument is spelled `center(X1)`. The
first-stage F statistic tests only `Z1` (`df1 = 1`); F, effective F,
coefficients, and standard errors equal those of `Y ~ X1 + [X2 ~ Z1]`.
Instruments that overlap the controls jointly are likewise tested given every
control direction: in `Y ~ 0 + C(g) + [X1 ~ i(f)]`, the levels of `g` span the
constant, so the test has `df1 = 2` and the same statistic in every equivalent
first-stage basis. The first stage lists controls before instruments.

**`fixest`:** `fixest` 0.14.2 lists instruments first in the first stage, as in
`(Intercept), z1, x1` for `y ~ x1 | x2 ~ z1`. It removes the collinear
instrument `X1` but keeps it in the numerator degrees of freedom of `ivf` and
`ivwald` (`df1 = 2`), so both statistics differ from `Y ~ X1 | X2 ~ Z1`. On
`get_data().dropna()` with iid errors, `ivwald` is 1.254 instead of 2.407;
second-stage coefficients and standard errors match pyfixest. Likewise, `Y ~ 0 +
factor(g) | X1 ~ i(f, keep = c('a', 'b', 'c'))` keeps every `f` level, drops a
`g` level, and tests three `f` coefficients.

**Rationale:** A redundant instrument adds no identifying variation, so it
should not change the first-stage test.

**Tests:** `tests/test_iv.py::test_iv_redundant_instruments_match_omitted_terms`
compares estimates, the first-stage F statistic, and effective F with the
specification without the redundant instrument;
`tests/test_iv.py::test_iv_transformed_terms_against_fixest` compares
second-stage coefficients and standard errors with live R.
`tests/test_iv.py::test_first_stage_f_conditions_on_controls` compares the
first-stage F statistic in two equivalent bases with a restricted/unrestricted
partial F test computed using NumPy. The `fixest` statistics, including `df1 =
3` for the `i(f)` specification, were observed with R 4.5.3 and `fixest` 0.14.2
during PR #1993 and #1996 review.

**Status:** Intentional; pending maintainer review

### Constant instrument without intercept

**pyfixest:** In a model without intercept, controls, or fixed effects, such as
`Y ~ 0 + [D ~ K]` with constant `K`, compares the first-stage SSR against the
uncentered SSR of `D` and estimates the model.

**`fixest`:** `fixest` 0.14.0 compares against the SSR of `D` around its mean
and raises "The instruments have 0 explanatory power".

**Rationale:** Without an intercept, a constant instrument explains the mean of
the endogenous variable; the centered SSR treats the model as if it had an
intercept. Every other first-stage identification check uses the same thresholds
and comparison as `fixest`.

**Tests:** `tests/test_errors.py::test_iv_constant_instrument_without_intercept`
checks the estimate against the closed form `sum(Y) / sum(D)`; the R behavior
was confirmed during PR #1992 review.

**Status:** Intentional; pending maintainer review

### Categorical IV instruments without an intercept

**pyfixest:** The main formula decides the intercept of both stages. Without an
intercept, fixed effects, or another term spanning the constant, `i(f)` and
`C(f)` instruments keep every level: `Y ~ 0 + X2 + [X1 ~ i(f)]` has one
instrument per level of `f`. When other terms span the constant, as in `Y ~ 0 +
C(g) + [X1 ~ i(f)]`, the model matches `fixest`.

**`fixest`:** `fixest` 0.14.0 and 0.14.2 omit a reference level of unreferenced
`i(f)` and `factor(f)` instruments without an intercept. The reduced instrument
set changes both stages, the 2SLS estimates, and `ivwald`. `i(f, keep = <all
levels>)` or `0 + factor(f)` in the R instrument part matches pyfixest.

**Rationale:** Without an intercept, the remaining dummies do not span the
constant, so omitting a level restricts the instrument space instead of
reparameterizing it. Users request the reduced set with an explicit `ref`. This
rejects adding an artificial intercept to force the omission; see
[#1917](https://github.com/py-econometrics/pyfixest/issues/1917).

**Tests:**
`tests/test_iv.py::test_iv_categorical_coding_differences_from_fixest` checks
each case against explicit full-level R instruments and asserts that default R
omits a level and changes the estimate; `::test_iv_categorical_coding_vs_fixest`
covers matching cases with intercepts, categorical controls, fixed effects, and
multiple estimation; `::test_iv_categorical_intercept_spellings_vs_fixest`
crosses every spelling of `0`, `1`, and `-1` in the main formula and the IV
block.

**Status:** Intentional; pending maintainer review

### Numeric second `i()` variable with `ref2` or `bin2`

**pyfixest:** A numeric second variable gives slopes: `i(f, k)`. `ref2` and
`bin2` turn it into a factor, so `i(f, k, ref2=1)` equals `i(f, C(k), ref2=1)`.

**`fixest`:** `fixest` 0.14.0 and 0.14.2 spell the factor marking `i(f, i.k)` or
`i(f, factor(k))` and silently ignore `ref2` and `bin2` on a numeric second
variable, fitting slopes.

**Rationale:** Both options only apply to factors, so they say that the user
means one. pyfixest 0.70 raised an error instead; see
[#1770](https://github.com/py-econometrics/pyfixest/issues/1770) and
[#1804](https://github.com/py-econometrics/pyfixest/issues/1804).

**Tests:**
`tests/test_i.py::test_numeric_second_variable_ref2_differs_from_fixest` checks
that the fit equals the one with `C()` and that R's fit equals the one without
`ref2`; `tests/test_i.py::test_factor_x_factor` compares `C()`-marked second
variables with R's `i.k`.

**Status:** Intentional; documented for 0.80.0

### Covariate powers

**pyfixest:** Follows the Wilkinson conventions: outside `I(...)` and `{...}`,
`^` and `**` expand interactions. `X1 + X1^2` reduces to `X1`; `(X1 + X2)^2`
expands to `X1 + X2 + X1:X2`. Use `I(X1**2)` for arithmetic squares, including
in models with fixed effects.

**`fixest`:** `fixest` 0.14.0 rewrites covariate `X1^2` to `I(X1^2)` and `(X1 +
X2)^2` to `I((X1 + X2)^2)`.

**Rationale:** Prioritizes the Wilkinson formula conventions over fixest's
arithmetic-power convention; see
[#1765](https://github.com/py-econometrics/pyfixest/issues/1765) and the
[user-facing
explanation](../explanation/compare-fixest-pyfixest.qmd#covariate-powers). See
[ADR 0004](../adr/0004-wilkinson-formula-semantics.md).

**Tests:**
`tests/test_formula_public_api.py::test_operators_expand_terms`; `fixest` 0.14.0
observations recorded in #1765

**Status:** Intentional; documented for 0.70.0

### Stepwise grouping

**pyfixest:** Parenthesizes each stepwise replacement so surrounding formula
operators apply to the entire step.

**`fixest`:** `fixest` 0.14.0 rejects stepwise calls combined with other
operators.

**Rationale:** Allows cumulative interactions without silently changing the
requested model; see
[#1774](https://github.com/py-econometrics/pyfixest/issues/1774).

**Tests:**
`tests/test_formula_public_api.py::test_correct_number_of_models` verifies that all
expanded models are fitted.

**Status:** Intentional extension for 0.70.0

### `sw0()` inside of a product

**pyfixest:** The empty first step of `sw0()` removes the whole product, so the first
model of `Y ~ sw0(X1, X2):Z1` is `Y ~ 1`. Write `sw(Z1, X1:Z1, X2:Z1)` to start with
`Z1`.

**`fixest`:** `fixest` 0.14.0 rejects stepwise calls combined with other operators.

**Rationale:** An interaction with an empty set of terms is empty.

**Tests:** `tests/test_formula_public_api.py::test_sw0_in_a_product_starts_without_it`

**Status:** Intentional; documented for 0.80.0

### Gaussian GLM inference

**pyfixest:** `feglm(family="gaussian")` matches `feols()`, base R `lm`, base R
`glm`, and `fixest::feols` for OLS behavior and small-sample corrections.

**`fixest`:** `fixest::feglm(family="gaussian")` applies GLM small-sample
corrections that differ slightly from `fixest::feols`.

**Rationale:** A Gaussian identity-link model should agree with pyfixest OLS and
base R's Gaussian linear-model behavior.

**Tests:** `tests/test_vs_fixest.py::test_feglm_gaussian_reference_behavior`;
`tests/test_varying_slopes_vs_fixest.py::test_varying_slopes_glm_against_fixest`
compares Gaussian slope models with `fixest::feols`; confirmed with R 4.5.3 and
`fixest` 0.14.0 on 2026-08-25

**Status:** Intentional; documented for 0.70.0

### Clustering on interactions

**pyfixest:** `vcov={"CRV1": "f1^f2"}` raises `ValueError`; users add the
interacted variable as a data column and cluster on it.

**`fixest`:** `cluster = ~f1^f2` clusters on the interaction of `f1` and `f2`.

**Rationale:** Cluster variables are read from the data by name, and interacted
fixed-effect columns are not materialized there. Earlier versions silently
rewrote `^` to `_` and then failed on the missing column.

**Tests:** `tests/test_errors.py::test_vcov_spec_rejects_malformed_input`;
`fixest` 0.14.0 behavior recorded 2026-09-18

**Status:** Unsupported; documented for 0.70.0

### Empty first interaction cell

**pyfixest:** With an intercept or fixed effects, `i(a, b)` without explicit
references may omit a different observed cell and warn about collinearity.

**`fixest`:** `fixest` 0.14.0 uses the first observed cell.

**Rationale:** Accepted: equivalent fitted model and inference after aligning
the reference; see
[#1768](https://github.com/py-econometrics/pyfixest/issues/1768).

**Tests:** None.

**Status:** Intentional; documented for 0.70.0

### Implicit `i()` references without an intercept

**pyfixest:** Omits a level only if other terms of the same model span the
constant. In `Y ~ 0 + i(f, x) + i(f, g)`, with numeric `x` and categorical `g`, the
slope term does not span an intercept, so the factor interaction retains every
cell. Earlier explicitly referenced `i()` terms likewise do not supply an
intercept.

**`fixest`:** `fixest` 0.14.0 selects implicit references by the position of
standalone `i()` terms: without an intercept, only the first is exempt from
automatic reference selection. In the example it drops the first interaction
cell, changing coefficients, fitted values, and residual sums of squares.
Supplying `keep` with every level of `f` in the second R `i()` call retains all
cells and matches pyfixest.

**Rationale:** Retains the full specified interaction when earlier terms do not
supply an intercept, rather than constraining a cell's effect to zero because of
term order. This is a model-specification difference, not an equivalent
parameterization; see
[#1767](https://github.com/py-econometrics/pyfixest/issues/1767). See [ADR
0004](../adr/0004-wilkinson-formula-semantics.md).

**Tests:**
`tests/test_vs_fixest.py::test_parsed_stage_expressions_against_fixest` covers
an explicit reference followed by an ordinary categorical term. The full-cell
difference from default `fixest` was observed against live R with explicit
full-level `keep` during development.

**Status:** Intentional; pending maintainer review

### `i()` levels in the estimation rows

**pyfixest:** Levels come from the rows without missing values in any model
variable, separately within each sample of `split` or `fsplit`. The implicit
reference is the first of these levels. An explicit reference that is not among
them raises `ValueError`, even if it is present elsewhere in the supplied data.

**`fixest`:** `fixest` 0.14.0 determines levels from the full supplied data
before splitting and before it removes rows with missing values. A reference
present in the full data remains accepted when absent from a subsample;
collinear columns are removed during that fit.

**Rationale:** Each fit uses only levels observed in its own sample,
consistently for string and pandas categorical columns. Default-reference fits
can have different coefficient representations while giving equivalent fitted
values. See [#1912](https://github.com/py-econometrics/pyfixest/pull/1912).

**Tests:** `tests/test_i.py::test_split_levels_choose_sample_reference` and
`::test_split_reference_validity` compare default references, predictions, and
explicit reference validity for string and categorical columns with live
`fixest` 0.14.0; `::test_levels_come_from_the_estimation_rows` covers a level
without an outcome.

**Status:** Intentional; documented for 0.70.0, updated for 0.80.0

### Mixed-case string levels

**pyfixest:** String levels are sorted by code point, so uppercase sorts before
lowercase: with levels `apple`, `Banana`, `cherry`, `i(m)` and `C(m)` use
`Banana` as the reference.

**`fixest`:** `fixest` 0.14.0 sorts levels by R's collation locale: under
`en_US.UTF-8` the reference is `apple`; under the `C` locale it matches
pyfixest.

**Rationale:** Code-point order is deterministic and locale-independent; `i(m,
ref="apple")` reproduces the `en_US.UTF-8` result. See
[#1802](https://github.com/py-econometrics/pyfixest/issues/1802).

**Tests:** Confirmed with R 4.5.3 and `fixest` 0.14.0 on 2026-10-04

**Status:** Intentional; documented for 0.70.0

### Slopes next to an interaction with a factor

**pyfixest:** When `X` enters as a term of its own, as in `i(a)*X`,
`X + i(a, X)`, and `i(a, X) + X`, `X` is the slope of the first level of `a`, and
the interactions are differences from it. The order of the terms does not matter.

**`fixest`:** `fixest` 0.14.0 drops the last collinear column. In `i(a)*X` and
`X + i(a, X)`, `X` is the slope of the last level, and the interactions are
differences from it. In `i(a, X) + X`, `X` is dropped, and the interactions are
one slope per level.

**Rationale:** Same fitted model; matching it would need custom scoping rules
inside the formula engine. `i(a, X)` alone gives one slope per level in both
packages, and `X + i(a, X, ref="a3")` gives differences from the level `a3` in
both. See [#1803](https://github.com/py-econometrics/pyfixest/issues/1803) and
[ADR 0004](../adr/0004-wilkinson-formula-semantics.md).

**Tests:** Confirmed with R 4.5.3 and `fixest` 0.14.0 on 2026-10-04 and
2026-12-31

**Status:** Intentional; documented for 0.80.0

### Order of coefficients with slopes of `i()`

**pyfixest:** Terms of one variable come before interactions, and the slopes of
`i(k, X2)` are an interaction. `i(k, X2) + X1` starts with `X1`.

**`fixest`:** `fixest` 0.14.0 also puts interactions last, but counts `i(k, X2)` as one
variable. `i(k, X2) + X1` starts with the slopes.

**Rationale:** `i(k, X2)` is the same as `C(k):X2`, as in the two entries on
interactions here. The order matters only for code that reads coefficients by
position, such as `wald_test(R=...)`.

**Tests:** `OTHER_ORDER` in `tests/test_release_contract.py`, and
`tests/test_formula_public_api.py::test_interactions_come_after_regressors_of_one_variable`;
confirmed with R 4.5.3 and `fixest` 0.14.0 on 2027-01-01

**Status:** Intentional; documented for 0.80.0

### Interactions of two factors next to one of them

**pyfixest:** When `k` enters on its own, as in `i(k) + i(k, C(h))` and
`i(k, C(h)) | k`, the interactions leave out the first level of `h` for every
level of `k`.

**`fixest`:** `fixest` 0.14.0 drops the last collinear columns. In
`i(k) + i(k, i.h)` and `i(k, i.h) | k`, the reference is the first level of `h`
for the first level of `k`, and the last level of `h` for the others.

**Rationale:** Same fitted model, and each coefficient has the same reference
level. `ref2` sets the reference level of `h` and gives the same coefficients in
both packages.

**Tests:** Confirmed with R 4.5.3 and `fixest` 0.14.0 on 2026-12-31

**Status:** Intentional; documented for 0.80.0

### Fixed-effect dtypes

**pyfixest:** `object` columns that hold one type, such as text, are accepted; a
column that mixes numbers and text raises. Prediction accepts any number type for
a column of numbers and compares levels by value: `1.0` is the level `1`. Text and
categoricals are compared by their text, whatever the categories and their order, so
the category `1` is not `1.0`. Numbers do not match text or categories: the text `"1"`
is not the number 1.

**`fixest`:** `fixest` 0.14.0 matches prediction values against fitted level
names; an integer fixed effect accepts `1`, `1.0`, and `"1"`. R has no columns of
mixed types.

**Rationale:** The value of a number does not depend on its type, and pandas
turns whole numbers into decimals when one is missing. New data is often read as
text, or has only some of the categories. Whether a text stands for a number is up to
the user. A mixed column has no unambiguous text form.

**Tests:** `tests/test_formula_public_api.py::test_predict_accepts_any_number_type`
and `::test_predict_compares_text_and_categories_by_their_text`;
`tests/test_errors.py::test_predict_rejects_text_and_booleans_for_numbers` and
`::test_predict_rejects_numbers_for_categories_and_categories_for_numbers`;
`tests/test_errors.py::test_column_of_mixed_types_is_named`; R behavior recorded
in [#1900](https://github.com/py-econometrics/pyfixest/pull/1900)

**Status:** Intentional; documented for 0.80.0. The comparison of text and categories
needs [formulars#398](https://github.com/py-econometrics/formulars/pull/398).

### Boolean varying slopes

**pyfixest:** `f1[b]` with a boolean `b` is accepted and treated as its 0/1
coding, giving the same fit as a float column.

**`fixest`:** `fixest` 0.14.0 rejects it: "variables with varying slopes must be
numeric".

**Rationale:** pyfixest reads a boolean column as 0/1 in every position, also
inside functions. In `C()`, `i()`, and as a fixed effect, its levels are `False`
and `True`.

**Tests:**
`tests/test_varying_slopes.py::test_varying_slopes_boolean_slope_equals_zero_one_slope`;
R behavior checked with R 4.5.3 and `fixest` 0.14.0 on 2026-10-26

**Status:** Intentional; pending maintainer review

### Separation in slope-only effects

**pyfixest:** With `separation_check=["fe", "ir"]`, a slope-only group such as
`g[[z]]` with all-zero outcomes and a one-signed `z` is dropped as separated,
because its slope can send every fitted mean to zero.

**`fixest`:** `fixest` 0.14.0 keeps the group.

**Rationale:** The group has no finite maximum-likelihood estimate; dropping it
leaves the other coefficients unchanged but removes its observations from
`n_obs` and from the standard errors.

**Tests:**
`tests/test_varying_slopes_vs_fixest.py::test_varying_slopes_one_signed_separation_differs_from_fixest`
(120 observations in `fixest`, 100 in pyfixest; coefficients agree, standard
errors differ); R 4.5.3 and `fixest` 0.14.0 on 2026-10-26

**Status:** Intentional; pending maintainer review

### Sample of a multiple estimation

**pyfixest:** All models of one call use the rows that have no missing value in
the variables of any of them, separately for each `split` sample. A warning
appears if a variable with missing values is in some of the models but not in all.

**`fixest`:** `fixest` 0.14.0 uses the rows of each model: `Y ~ sw(X1, X2)` can
fit the two models on different samples.

**Rationale:** The formula engine evaluates the models of a call on one sample,
which lets them share columns, and the models of a table can be compared. With
own rows, a level can be missing in one model only. The same coefficient would
then have another reference level in each model. Separate calls give each model
all of its rows.

**Tests:**
`tests/test_formula_public_api.py::test_multiple_estimation_warns_about_the_shared_sample`;
`tests/test_vs_fixest.py::test_multi_fit` compares multiple estimations with
`fixest` on complete rows. R 4.5.3 and `fixest` 0.14.0 on 2026-12-31

**Status:** Intentional; documented for 0.80.0

### Products that repeat a variable

**pyfixest:** A product keeps each variable once: `X1:X1` is `X1`, and
`i(k, X2):X2` is `i(k, X2)`. Write `i(k, I(X2**2))` for slopes on the square.
`I(...)` and `{...}` must contain arithmetic, so `X1:I(X1)` raises a
`FormulaSyntaxError` that names `I(X1**2)`.

**`fixest`:** `fixest` 0.14.0 fits the square of `X1` for `X1:I(X1)`, and slopes
on the square of `X2` for `i(k, X2):X2`.

**Rationale:** `:` has the same meaning in every product, also next to `i()`. The
names of the coefficients, such as `k::1:X2`, show that they are slopes on `X2`.
See [formulars#389](https://github.com/py-econometrics/formulars/pull/389).

**Tests:**
`tests/test_formula_public_api.py::test_a_product_keeps_each_variable_once`;
`tests/test_errors.py::test_rejected_formulas_name_a_solution`; R 4.5.3 and
`fixest` 0.14.0 on 2026-12-31

**Status:** Intentional; documented for 0.80.0

### Bins named like a level

**pyfixest:** `i(k, bin={"2": [0, 1]})` raises `ValueError` when `2` is also a
level of `k` outside the bin.

**`fixest`:** `fixest` 0.14.0 merges the bin into that level.

**Rationale:** `bin={"2": [0, 1, 2]}` says the same without ambiguity. See
[formulars#356](https://github.com/py-econometrics/formulars/issues/356).

**Tests:** `tests/test_errors.py::test_i_invalid_levels`; R 4.5.3 and `fixest`
0.14.0 on 2026-12-31

**Status:** Intentional; documented for 0.80.0

### Order of bins in a text column

**pyfixest:** A bin takes the place of its first level. For a text column with
the levels `a`, `b` and `c`, the default reference of
`i(f, bin={"low": ["a", "b"]})` is `low`.

**`fixest`:** `fixest` 0.14.0 sorts the bins of a text column by their label, so
the reference is `c`. The models are equivalent, and equal with the same `ref`.

**Rationale:** Behavior of the formula engine, which uses one rule for text and
numeric columns.

**Tests:** `tests/test_i.py::test_binning_simple` compares both with an explicit
reference; default references checked with R 4.5.3 and `fixest` 0.14.0 on
2026-12-31

**Status:** Intentional; documented for 0.80.0

### Predictions from infinite inputs

**pyfixest:** `predict(newdata=...)` returns `NaN` and warns when a transformed
regressor is infinite, as with `log(P)` for a row where `P` is zero.

**`fixest`:** `fixest` 0.14.0 returns an infinite prediction for `log(0)`. Both
packages return `NaN` for `log(-1)`.

**Rationale:** The estimation drops such rows, so the model describes no outcome
for them.

**Tests:** `tests/test_others.py::test_log_drop_stages`; R 4.5.3 and `fixest` 0.14.0 on
2026-12-31

**Status:** Intentional; documented for 0.80.0

### Functions in formulas

**pyfixest:** Formulas know a fixed set of functions, such as `log`, `exp`,
`sqrt`, `abs`, `scale`, `center`, and `poly`. Any other function and every comparison
raises a `FormulaSyntaxError` that says to add the result to the data as a column.

**`fixest`:** `fixest` 0.14.0 evaluates any R expression.

**Rationale:** The formula engine is written in Rust and does not run Python
code. A column in the data gives the same fit.

**Tests:** `tests/test_errors.py::test_rejected_formulas_name_a_solution`

**Status:** Intentional; documented for 0.80.0

### Slope-only effects in multiple estimation

**pyfixest:** Each model of `Y ~ X1 | sw(f1[X2], f1[[X2]])` equals its single
fit: the slope-only model keeps and reports an `Intercept`.

**`fixest`:** `fixest` 0.14.0 multiple estimation fits the slope-only model
without an intercept, although the single fit `Y ~ X1 | f1[[X2]]` keeps it; the
`X1` estimates differ.

**Rationale:** A multiple estimation is a shorthand for its single fits and must
not change a model; tracked in
[#2003](https://github.com/py-econometrics/pyfixest/issues/2003).

**Tests:**
`tests/test_varying_slopes.py::test_varying_slopes_multiple_estimation_matches_single_fits`
compares each pyfixest model with its single fit;
`tests/test_vs_fixest.py::test_multi_fit` compares slope models with intercepts
against multiple `fixest` fits. The slope-only difference was observed in a live
comparison. R 4.5.3 and `fixest` 0.14.0 on 2026-10-26

**Status:** Intentional; pending maintainer review

### Slope-only effects in IV with an intercept

**pyfixest:** `Y ~ X2 + [X1 ~ Z1] | f1[[Z2]]` matches explicit dummy-variable
2SLS in both stages: the intercept counts in `df_k`, and residuals and standard
errors include it.

**`fixest`:** `fixest` 0.14.0 estimates the same coefficients but counts one
parameter fewer in both stages and reports different second-stage residuals and
standard errors in both stages. The `0 +` model and the OLS analogue agree with
pyfixest.

**Rationale:** Coefficients, residuals, and inference should describe the same
2SLS model; tracked in
[#2004](https://github.com/py-econometrics/pyfixest/issues/2004).

**Tests:**
`tests/test_iv.py::test_iv_slope_only_effects_with_intercept_match_two_stage_least_squares`
compares both stages with explicit dummy-variable 2SLS and asserts that R's
second-stage residuals differ; `::test_iv_intercept_spellings_vs_fixest`
compares coefficients and first-stage residuals for every intercept spelling,
and full inference for the `0 +` models. Observed with R 4.5.3 and `fixest`
0.14.0.

**Status:** Intentional; pending maintainer review

### `fixef_rm` values

**pyfixest:** `fixef_rm` accepts only `"none"` and `"singleton"` and controls
singleton removal alone. Any other value, such as `"perfect_fit"`, raises a
`ValueError`. In `feglm` and `fepois`, `separation_check` controls whether
separated observations are dropped, so a `fixest` value maps to a pair:
`"perfect_fit"` is `fixef_rm="singleton"` with `separation_check=["fe"]` (both
defaults), `"singletons"` is `"singleton"` with `[]`, `"infinite_coef"` is
`"none"` with `["fe"]`, and `"none"` is `"none"` with `[]`. `feols` has no
separation to check, so there `"perfect_fit"` and `"singletons"` both map to
`fixef_rm="singleton"`, and `"infinite_coef"` and `"none"` to `"none"`.

**`fixest`:** `fixest` 0.14.1 accepts `"none"`, `"perfect_fit"` (the default),
`"singletons"`, and `"infinite_coef"` in one `fixef.rm` argument, with partial
matching, so `"perfect"` and `"singleton"` are also accepted. In a GLM,
`fixef.rm = "singleton"` keeps separated observations, while pyfixest's
`fixef_rm="singleton"` drops them through the default `separation_check`.

**Rationale:** Singleton removal applies to every estimator, but separation
applies only to GLMs and has two detection methods, which `separation_check`
selects. Keeping `fixef_rm` to two values lets `fit.options` record it as the
boolean `drop_singletons`.

**Tests:** `tests/test_errors.py::test_feols_errors` checks that `"perfect"` is
rejected. The mappings above gave the same `fepois` and `feols` observation
counts as each `fixef.rm` value on a seven-row example with a singleton level
and a separated level; R 4.5.3 and `fixest` 0.14.1 on 2026-12-03.

**Status:** Intentional; pending maintainer review

## Adding an entry

Add an entry in the same PR that introduces or changes the difference: a
`###` heading naming the area, followed by the pyfixest, `fixest`, rationale,
tests, and status fields. Name the exact external package version in the test
or its reference artifact. Link the issue for a long rationale, and cite the
[ADR](../adr/) when the difference follows from a recorded decision.

Compatibility work that restores parity should update or remove the ledger
entry and retain a regression test.
