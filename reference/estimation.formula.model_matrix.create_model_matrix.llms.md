# create_model_matrix()

Import with `from pyfixest.estimation.formula.model_matrix import create_model_matrix`.

``` python
create_model_matrix(
    formula,
    data,
    weights=None,
    offset=None,
    drop_singletons=False,
    drop_intercept=False,
    ensure_full_rank=True,
    context=0,
)
```

Create a `ModelMatrix` from a formula and data.

This function constructs model matrices for econometric estimation by parsing the formula and extracting the dependent variable, regressors, fixed effects, instruments, and observation weights from the provided data.

## Quick example

``` python
import pyfixest as pf
from pyfixest.estimation.formula.model_matrix import create_model_matrix
from pyfixest.estimation.formula.parse import Formula

data = pf.get_data(seed=1234)
formula = Formula.parse("Y ~ X1 + f1 + f2")[0]
model_matrix = create_model_matrix(formula=formula, data=data)
model_matrix.independent.head(), model_matrix.dropped_by_stage
```

    (   Intercept   X1    f1    f2
     3        1.0  1.0   1.0  10.0
     4        1.0  2.0  19.0  20.0
     5        1.0  2.0  13.0   3.0
     6        1.0  1.0   2.0  16.0
     7        1.0  0.0   2.0  23.0,
     DroppedRowCounts(missing=3, infinite=0, zero_weight=0, singleton=0, separation=0))

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| formula | Formula | The model formula, including the dependent variable, regressors, any fixed effects, and any instruments. | *required* |
| data | pd.DataFrame | The input data containing all variables referenced in the formula. It is not modified. | *required* |
| weights | str or None | Column name for observation weights, converted with `pandas.to_numeric`. Values must be nonnegative. Missing and zero-weight rows are removed; negative or nonnumeric weights raise ValueError. `None` omits weights. | `None` |
| offset | str or None | Formulaic expression that evaluates to one numeric offset column. The offset is added to the linear predictor with a fixed coefficient of 1. Rows with missing offset values are dropped together with missing rows in the rest of the formula. | `None` |
| drop_singletons | bool | If `True`, drop rows in singleton levels of any fixed effect with level intercepts. | `False` |
| drop_intercept | bool | If `True`, remove the intercept column from the design and instrument matrices after encoding, so categorical regressors still omit their reference level. The intercept is always removed when a fixed effect has level intercepts, regardless of this option; slope-only effects such as `f1[[z]]` keep it. | `False` |
| ensure_full_rank | bool | If `True`, Formulaic selects contrast coding that avoids structural redundancy, such as a complete set of category indicators plus an intercept. It does not check empirical numerical rank: duplicate numeric regressors or regressors absorbed by fixed effects can remain collinear. Estimators perform their own numerical collinearity checks later. | `True` |
| context | int or Mapping\[str, Any\] | Additional context variables for formulaic during model matrix creation. Can be an integer (stack frame depth) or a dictionary of variables to make available in the formula environment (e.g., custom transformations). | `0` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | ModelMatrix | Aligned tables for the dependent variable, regressors, fixed effects, instruments, observation weights, and offset, along with dropped-row metadata. Row indices are zero-based positions in the supplied data. Rows with missing or infinite values are dropped; singleton removal is optional. |

## See Also

[Formula](../reference/estimation.formula.parse.Formula.llms.md) : Parse a formula before constructing matrices. [ModelMatrix](../reference/estimation.state.ModelMatrix.llms.md) : Inspect frames, offsets, and dropped rows. [Formula syntax](../tutorials/formula-syntax.llms.md) : Public formula interface.
