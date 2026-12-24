# Fixest compatibility

R `fixest` is the default behavioral reference for overlapping pyfixest
features. Match its user-facing names, defaults, formula behavior, estimates,
and inference unless there is a documented reason not to. Formula semantics
follow the `formulars` engine instead; see
[ADR 0011](../adr/0011-the-formula-engine-defines-semantics.md).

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

### Redundant endogenous terms

**pyfixest:** Deduplicates identical endogenous terms: `Y ~ X2 + [X2 ~ Z1]` is
equivalent to `Y ~ [X2 ~ Z1]`. Multiple estimation steps that differ only by
repeating the endogenous term, as in `Y ~ csw(X1, X2) | X2 ~ Z1`, parse to the
same model; one model is returned with a warning. Distinct transformed control
terms may share source columns with endogenous variables; acceptance depends on
numerical first-stage checks, as in `fixest`.

**`fixest`:** `fixest` 0.14.0 rejects `Y ~ X2 | X2 ~ Z1` because the endogenous
variable also appears among the exogenous regressors, and rejects stepwise steps
that repeat it for the same reason. `fixest` 0.14.2 accepts distinct terms such
as `Y ~ X2 | X2:Z2 ~ Z1`.

**Rationale:** Applies ordinary formula term deduplication to IV declarations.
See [ADR 0011](../adr/0011-the-formula-engine-defines-semantics.md).

**Tests:**
`tests/test_iv.py::test_iv_generated_name_collision_against_fixest` compares
redundant declarations against simplified live-R specifications;
`tests/test_iv.py::test_iv_transformed_terms_against_fixest` covers valid
transformed controls;
`tests/test_formula_engine.py::test_steps_with_the_same_terms_warn` covers the
stepwise warning.

**Status:** Intentional; pending maintainer review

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
`C(f)` instruments keep every level: `Y ~ 0 + X2 + [X1 ~ i(f)]` has instruments
`f::a`, `f::b`, and `f::c`. When other terms span the constant, as in `Y ~ 0 +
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

**pyfixest:** A numeric second variable gives slopes unless wrapped in `C()`:
`i(f, C(k))` interacts two factors. `ref2` or `bin2` with a numeric second
variable, as in `i(f, k, ref2=1)`, raises `ValueError` that suggests `C(k)`.

**`fixest`:** `fixest` 0.14.0 and 0.14.2 spell the factor marking `i(f, i.k)` or
`i(f, factor(k))` and silently ignore `ref2` and `bin2` on a numeric second
variable, fitting slopes.

**Rationale:** An option that only applies to factors signals that the user
expected a factor; earlier pyfixest versions silently converted the variable.
Raising keeps that intent explicit instead of fitting a different model. See
[#1770](https://github.com/py-econometrics/pyfixest/issues/1770) and
[#1804](https://github.com/py-econometrics/pyfixest/issues/1804).

**Tests:**
`tests/test_i.py::test_numeric_second_variable_ref2_differs_from_fixest` checks
the error and that R's fit equals the one without `ref2`;
`tests/test_errors.py::test_i_bin_invalid_values` covers `ref2` and `bin2`;
`tests/test_i.py::test_factor_x_factor` compares `C()`-marked second variables
with R's `i.k`.

**Status:** Intentional; pending maintainer review

### Covariate powers

**pyfixest:** Follows the engine: outside function calls such as `I(...)`,
`^` and `**` expand interactions. `X1 + X1^2` reduces to `X1`; `(X1 + X2)^2`
expands to `X1 + X2 + X1:X2`. Use `I(X1**2)` for arithmetic squares, including
in models with fixed effects.

**`fixest`:** `fixest` 0.14.0 rewrites covariate `X1^2` to `I(X1^2)` and `(X1 +
X2)^2` to `I((X1 + X2)^2)`.

**Rationale:** Prioritizes the Wilkinson formula conventions over
fixest's arithmetic-power convention; see
[#1765](https://github.com/py-econometrics/pyfixest/issues/1765) and the
[user-facing
explanation](../explanation/compare-fixest-pyfixest.qmd#covariate-powers). See
[ADR 0011](../adr/0011-the-formula-engine-defines-semantics.md).

**Tests:**
`tests/test_formula_engine.py::test_operators_expand_terms`; `fixest` 0.14.0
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
`tests/test_formula_engine.py::test_operators_expand_terms` compares each step
with its single fit.

**Status:** Intentional extension for 0.70.0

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

**pyfixest:** Uses the engine's intercept-span rule separately for each expanded
model. In `Y ~ 0 + i(f, x) + i(f, g)`, with numeric `x` and categorical `g`, the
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
0011](../adr/0011-the-formula-engine-defines-semantics.md).

**Tests:**
`tests/test_vs_fixest.py::test_parsed_stage_expressions_against_fixest` covers
an explicit reference followed by an ordinary categorical term. The full-cell
difference from default `fixest` was observed against live R with explicit
full-level `keep` during development.

**Status:** Intentional; pending maintainer review

### `i()` levels in split samples

**pyfixest:** With `split` or `fsplit`, selects levels and validates `ref` and
`ref2` separately within each sample, on the rows without missing values. An explicit
reference absent from any split sample raises `ValueError`, even if present
elsewhere in the supplied data.

**`fixest`:** `fixest` 0.14.0 determines levels from the full supplied data
before splitting. A reference present in the full data remains accepted when
absent from a subsample; collinear columns are removed during that fit.

**Rationale:** Each split fit uses only levels observed in its own sample,
consistently for string and pandas categorical columns. Default-reference fits
can have different coefficient representations while giving equivalent fitted
values. See [#1912](https://github.com/py-econometrics/pyfixest/pull/1912).

**Tests:** `tests/test_i.py::test_split_levels_choose_sample_reference` and
`::test_split_reference_validity` compare default references, predictions, and
explicit reference validity for string and categorical columns with live
`fixest` 0.14.0.

**Status:** Intentional; documented for 0.70.0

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

### `i(a)*X` slopes

**pyfixest:** Follows the `C(a)*X` convention: `X` is the slope of the
reference level, and `a::a2:X`, `a::a3:X` are differences from it.

**`fixest`:** `fixest` 0.14.0 drops the last interaction `X:a::a3` as collinear,
so `X` is the slope of the last level, and `X:a::a1`, `X:a::a2` are differences
from it.

**Rationale:** Same fitted model; changing it would need custom scoping rules
inside the engine. `i(a) + X + i(a, X, ref="a3")` reproduces fixest's
coefficients, and `i(a) + i(a, X)` gives one slope per level in both packages.
See [#1803](https://github.com/py-econometrics/pyfixest/issues/1803). See [ADR
0011](../adr/0011-the-formula-engine-defines-semantics.md).

**Tests:** Confirmed with R 4.5.3 and `fixest` 0.14.0 on 2026-10-04

**Status:** Intentional; documented for 0.70.0

### Fixed-effect dtypes

**pyfixest:** Prediction requires the kind of dtype the fixed effect was fitted
with: a column fitted with numbers rejects strings. A column that holds levels of
different types with the same text, such as `1` and `"1"`, raises an error.

**`fixest`:** `fixest` 0.14.0 matches prediction values against fitted level
names; an integer FE accepts `1`, `1.0`, and `"1"`.

**Rationale:** Explicit dtypes prevent ambiguous labels and implicit
cross-dtype matching; users choose conversions.

**Tests:**
`tests/test_formula_engine.py::test_new_data_names_levels_with_another_dtype`,
`::test_levels_with_the_same_text_raise`; R behavior recorded in
[#1900](https://github.com/py-econometrics/pyfixest/pull/1900)

**Status:** Intentional; pending maintainer review

### Boolean varying slopes

**pyfixest:** `f1[b]` with a boolean `b` is accepted and treated as its 0/1
coding, giving the same fit as a float column.

**`fixest`:** `fixest` 0.14.0 rejects it: "variables with varying slopes must be
numeric".

**Rationale:** Slopes are evaluated as formula expressions like any other
regressor, which already code booleans as 0/1; rejecting them would need dtype
inspection of arbitrary slope expressions.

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

### One sample for a multiple estimation

**pyfixest:** All models of a multiple estimation use the same rows, within each
split. A row that one model cannot use, because a variable is missing or not
finite, is dropped from all of them. A warning names the models that lose rows.

**`fixest`:** `fixest` 0.14.0 gives each model the rows it can use. In `y ~ sw(x,
z)` with 120 rows and 3 missing values of `x`, it uses 117 and 120 rows, pyfixest
117 and 117.

**Rationale:** The engine fits the formulas of a call together. Models of one
call are then comparable, and separate calls keep all rows.

**Tests:**
`tests/test_plan.py::test_multiple_estimation_fits_every_model_on_the_common_rows`,
`tests/test_formula_engine.py::test_models_that_lose_rows_to_another_model_are_named`;
R comparisons drop the rows first, with `common_rows` in
`tests/_common_sample.py`

**Status:** Intentional; accepted 2026-12-17

### Slopes next to their main effect

**pyfixest:** `x + i(g, x)` leaves out the slope of the first level of `g`, with a
warning that names it. The other slopes are differences from it, and the
coefficient on `x` is its slope.

**`fixest`:** `fixest` 0.14.0 drops the slope of the last level as collinear.

**Rationale:** `i()` is shorthand for `C()`, so the reference is the first level,
as for dummies. The fit is the same; `omit` chooses the level.

**Tests:** `tests/test_formula_engine.py::test_level_that_i_leaves_out_unasked_is_named`

**Status:** Intentional; accepted 2026-12-19

### Merged string levels

**pyfixest:** A merged level takes the place of its first member. In `i(g,
bin={'low': ['a', 'b']})` with the levels `a`, `b` and `c`, `low` is the
reference.

**`fixest`:** `fixest` 0.14.0 sorts the merged level by its name, so `c` is the
reference.

**Rationale:** The position does not depend on the name that the user picks, and
is the same for numbers and strings. The fit is the same.

**Tests:** `tests/test_i.py::test_binning_simple` compares merged levels whose
names sort like their first member.

**Status:** Intentional; accepted 2026-12-24

### Rows that a transformation learns from

**pyfixest:** `scale()`, `center()` and `poly()` learn their parameters from the
rows in which every variable of the call is present.

**`fixest`:** `fixest` 0.14.0 evaluates them on all rows in which their own
variable is present.

**Rationale:** The parameters describe the estimation sample. Fitted values
agree, but the coefficients of `poly(x, 2)` differ if another variable is missing.

**Tests:** None. Compared with R `fixest` 0.14.0 on 2026-12-17.

**Status:** Intentional; accepted 2026-12-17

### Predictions that are not finite

**pyfixest:** `predict()` returns `NaN` for a row with an infinite value, or with a
value that a transformation cannot evaluate, such as `log(0)`.

**`fixest`:** `fixest` 0.14.0 returns an infinite prediction.

**Rationale:** The estimation drops such rows, so prediction treats them like
other rows without a usable value.

**Tests:** `tests/test_others.py::test_log_drop_stages`

**Status:** Intentional; accepted 2026-12-24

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
