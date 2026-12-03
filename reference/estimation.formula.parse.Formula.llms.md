# Formula

Import with `from pyfixest.estimation.formula.parse import Formula`.

``` python
Formula(*, _formula)
```

A formulaic-compliant formula.

Splits a fixest-style formula into second stage, fixed effects and, for IV models, first stage. Use `parse()` instead of calling the class directly. `parse()` also expands the multiple estimation operators (`sw`, `sw0`, `csw`, `csw0`, `mvsw`) into one `Formula` per model. This is an internal API. Formulas are written as strings and passed to `feols()`. See the [formula syntax tutorial](../tutorials/formula-syntax.llms.md).

## Quick example

``` python
from pyfixest.estimation.formula.parse import Formula

fml = Formula.parse("Y ~ X1 + X2 | f1 + f2")[0]
fml.second_stage, fml.fixed_effects
```

    (.lhs:
         Y
     .rhs:
         1 + X1 + X2,
     f1 + f2)

## Examples

Stepwise syntax expands into one formula per estimated model.

``` python
Formula.parse("Y ~ X1 + csw(X2, X3)")
```

    [Y ~ 1 + X1 + X2, Y ~ 1 + X1 + X2 + X3]

## See Also

[create_model_matrix()](../reference/estimation.formula.model_matrix.create_model_matrix.llms.md) : Materialize a parsed formula. [Formula syntax](../tutorials/formula-syntax.llms.md) : User-facing formulas, fixed effects, IV, and stepwise models.

## Attributes

| Name | Description |
|----|----|
| [fit.model.parsed_formula.absorbs_intercept](#pyfixest.estimation.formula.parse.Formula.absorbs_intercept) | Whether any fixed effect supplies group-specific intercepts. |
| [fit.model.parsed_formula.dependent](#pyfixest.estimation.formula.parse.Formula.dependent) | The dependent variable. |
| [fit.model.parsed_formula.endogenous](#pyfixest.estimation.formula.parse.Formula.endogenous) | Terms for the endogenous regressor in an IV formula. |
| [fit.model.parsed_formula.exogenous](#pyfixest.estimation.formula.parse.Formula.exogenous) | Terms for the exogenous regressors. |
| [fit.model.parsed_formula.fixed_effect_slopes](#pyfixest.estimation.formula.parse.Formula.fixed_effect_slopes) | Distinct varying-slope terms in normalized specification order. |
| [fit.model.parsed_formula.fixed_effect_specifications](#pyfixest.estimation.formula.parse.Formula.fixed_effect_specifications) | Fixed effects represented as symbolic `within::Effect` terms. |
| [fit.model.parsed_formula.fixed_effects](#pyfixest.estimation.formula.parse.Formula.fixed_effects) | The fixed effects of a formula. |
| [fit.model.parsed_formula.fixed_effects_key](#pyfixest.estimation.formula.parse.Formula.fixed_effects_key) | Rendered fixed effects, grouping models that share demeaning caches. |
| [fit.model.parsed_formula.formulaic_fixed_effects](#pyfixest.estimation.formula.parse.Formula.formulaic_fixed_effects) | Fixed-effect level terms in Formulaic’s internal representation. |
| [fit.model.parsed_formula.has_varying_slopes](#pyfixest.estimation.formula.parse.Formula.has_varying_slopes) | Whether any fixed effect has varying slopes, as in `f1[z]`. |
| [fit.model.parsed_formula.instruments](#pyfixest.estimation.formula.parse.Formula.instruments) | Terms for the instruments in an IV formula. |
| [fit.model.parsed_formula.is_fixed_effects](#pyfixest.estimation.formula.parse.Formula.is_fixed_effects) | Boolean indicating whether the formula is a fixed effects specification. |
| [fit.model.parsed_formula.is_instrumental_variable](#pyfixest.estimation.formula.parse.Formula.is_instrumental_variable) | Boolean indicating whether the formula is an instrumental variable specification. |
| [fit.model.parsed_formula.second_stage](#pyfixest.estimation.formula.parse.Formula.second_stage) | Parsed response and regressors for second-stage materialization. |

### fit.model.parsed_formula.absorbs_intercept

Access as `fit.model.parsed_formula.absorbs_intercept`.

`absorbs_intercept`

Whether any fixed effect supplies group-specific intercepts.

Ordinary fixed effects such as `firm` absorb the model constant through their group-specific intercepts. Effects with varying slopes and intercepts, such as `firm[z]`, do so as well.

Returns False when there are no fixed effects or all effects are slope-only, such as `firm[[z]]`. This describes the declared fixed effects independently of whether the structural formula requests an intercept; it does not inspect numerical values or matrix rank.

### fit.model.parsed_formula.dependent

Access as `fit.model.parsed_formula.dependent`.

`dependent`

The dependent variable.

### fit.model.parsed_formula.endogenous

Access as `fit.model.parsed_formula.endogenous`.

`endogenous`

Terms for the endogenous regressor in an IV formula.

### fit.model.parsed_formula.exogenous

Access as `fit.model.parsed_formula.exogenous`.

`exogenous`

Terms for the exogenous regressors.

### fit.model.parsed_formula.fixed_effect_slopes

Access as `fit.model.parsed_formula.fixed_effect_slopes`.

`fixed_effect_slopes`

Distinct varying-slope terms in normalized specification order.

Visit normalized fixed-effect specifications in their stored order, then each specification’s slopes in order, keeping only the first occurrence of each slope term across all specifications. This can differ from textual order: `firm[[z]] + region[[w]] + firm[[v]]` normalizes to firm slopes `(z, v)` followed by region slope `(w,)`, so the returned formula contains `(z, v, w)`.

### fit.model.parsed_formula.fixed_effect_specifications

Access as `fit.model.parsed_formula.fixed_effect_specifications`.

`fixed_effect_specifications`

Fixed effects represented as symbolic `within::Effect` terms.

Effects on the same levels are merged, so `f1 + f1[[z]]` is `f1[z]`.

### fit.model.parsed_formula.fixed_effects

Access as `fit.model.parsed_formula.fixed_effects`.

`fixed_effects`

The fixed effects of a formula.

### fit.model.parsed_formula.fixed_effects_key

Access as `fit.model.parsed_formula.fixed_effects_key`.

`fixed_effects_key`

Rendered fixed effects, grouping models that share demeaning caches.

### fit.model.parsed_formula.formulaic_fixed_effects

Access as `fit.model.parsed_formula.formulaic_fixed_effects`.

`formulaic_fixed_effects`

Fixed-effect level terms in Formulaic’s internal representation.

### fit.model.parsed_formula.has_varying_slopes

Access as `fit.model.parsed_formula.has_varying_slopes`.

`has_varying_slopes`

Whether any fixed effect has varying slopes, as in `f1[z]`.

### fit.model.parsed_formula.instruments

Access as `fit.model.parsed_formula.instruments`.

`instruments`

Terms for the instruments in an IV formula.

The main formula sets the intercept of both stages, so this excludes the intercept Formulaic adds to every instrument block.

### fit.model.parsed_formula.is_fixed_effects

Access as `fit.model.parsed_formula.is_fixed_effects`.

`is_fixed_effects`

Boolean indicating whether the formula is a fixed effects specification.

### fit.model.parsed_formula.is_instrumental_variable

Access as `fit.model.parsed_formula.is_instrumental_variable`.

`is_instrumental_variable`

Boolean indicating whether the formula is an instrumental variable specification.

### fit.model.parsed_formula.second_stage

Access as `fit.model.parsed_formula.second_stage`.

`second_stage`

Parsed response and regressors for second-stage materialization.

## Methods

| Method | Purpose |
|----|----|
| [fit.model.parsed_formula.as_first_stage()](#pyfixest.estimation.formula.parse.Formula.as_first_stage) | Return the parsed OLS specification for an IV first stage. |
| [Formula.parse()](#pyfixest.estimation.formula.parse.Formula.parse) | Parse a formula into one `Formula` per expanded model. |
| [fit.model.parsed_formula.render()](#pyfixest.estimation.formula.parse.Formula.render) | Render an expanded formula preserving lookup and expression semantics. |

### fit.model.parsed_formula.as_first_stage()

Access as `fit.model.parsed_formula.as_first_stage(...)`.

``` python
fit.model.parsed_formula.as_first_stage()
```

Return the parsed OLS specification for an IV first stage.

### Formula.parse()

Access as `Formula.parse(...)`.

``` python
Formula.parse(formula)
```

Parse a formula into one `Formula` per expanded model.

#### Quick example

``` python
from pyfixest.estimation.formula.parse import Formula

formulas = Formula.parse("Y ~ X1 + csw(X2, X3) | f1")
[formula.render() for formula in formulas]
```

    ['Y ~ X1 + X2 | f1', 'Y ~ X1 + X2 + X3 | f1']

#### Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| formula | str | Model formula with the dependent variable and regressors separated by `~`, optional fixed effects after `|`, and an optional instrument block `[endogenous ~ instruments]`. Stepwise operators `sw()`, `sw0()`, `csw()`, `csw0()`, and `mvsw()` expand into several models. | *required* |

#### Returns

| Name | Type | Description |
|----|----|----|
|  | list\[Formula\] | One `Formula` per expanded model, in expansion order (a one-element list when the formula has no stepwise operators). Parsing validates formula structure only; data evaluation and rank checks happen during model-matrix construction and estimation. |

#### Raises

| Name | Type | Description |
|----|----|----|
|  | FormulaSyntaxError | Unsupported formula structure, such as multiple instrument blocks or more than one endogenous regressor. Malformed expressions may also raise Formulaic parsing errors. |
|  | UnderDeterminedIVError | The instrument block has fewer terms on its right-hand side than endogenous regressors (for example, `[X1 ~ 0]`). |
|  | IVIdentificationError | Every term on the right-hand side of the instrument block already appears among the exogenous regressors, leaving no independent instrument. |

#### See Also

[Formula](../reference/estimation.formula.parse.Formula.llms.md) : Inspect formula stages and fixed-effect terms. [Formula syntax](../tutorials/formula-syntax.llms.md) : Write formulas for public estimation functions.

### fit.model.parsed_formula.render()

Access as `fit.model.parsed_formula.render(...)`.

``` python
fit.model.parsed_formula.render()
```

Render an expanded formula preserving lookup and expression semantics.

This is the readable public model name. Distinct parsed formulas render to distinct strings, so the rendered text also identifies models and fixed-effect groups internally. Materialization uses the retained parsed stages.
