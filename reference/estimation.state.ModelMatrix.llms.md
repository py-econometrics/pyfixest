# ModelMatrix

Import with `from pyfixest.estimation.state import ModelMatrix`.

``` python
ModelMatrix(
    model_matrix,
    drop_rows,
    drop_singletons=True,
    drop_intercept=False,
    fixed_effect_specifications=(),
)
```

Filter and organize the model matrix produced by Formulaic by input role.

The model matrix contains the dependent variable, regressors, fixed-effect levels and varying-slope variables, instruments, observation weights, and offsets as specified by the formula and estimation options.

Construction filters rows; later filtering goes through `without_rows()`, so row identity, dropped-row tracking, and cache keys stay aligned with the estimation sample. The retained tables are read-only: within and solver transforms produce separate arrays, and prediction and refits reuse the fitted encoding when they need the original design.

Available as `fit.model_matrix` when retained by the fitted model (see [data retention](../reference-guide/model-retention.llms.md)); for direct use, import it from `pyfixest.estimation.formula.model_matrix`. Its properties expose each role as a pandas DataFrame. See the [formula syntax tutorial](../tutorials/formula-syntax.llms.md).

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1 | f1", pf.get_data(seed=1234))
fit.model_matrix.dependent.head()
```

|     | Y         |
|-----|-----------|
| 3   | 3.319513  |
| 4   | 0.134420  |
| 5   | -0.278350 |
| 6   | -1.519790 |
| 7   | -2.072451 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| model_matrix | formulaic.model_matrix.ModelMatrices | Formulaic matrices containing the dependent variable, regressors, and any fixed effects, instruments, weights, or offsets. | *required* |
| drop_rows | frozenset\[int\] | Row positions already removed when constructing the model matrix. | *required* |
| drop_singletons | bool | Whether to drop rows in singleton levels. | `True` |
| drop_intercept | bool | Whether to remove the intercept column after encoding, so categorical regressors still omit their reference level. | `False` |
| fixed_effect_specifications | tuple\[FixedEffectSpecification, …\] | Parsed fixed effects, which say whether each effect has an intercept and which varying slopes it has. | `()` |

## Examples

This instance retains the model matrix after construction. Estimator-level row filters such as GLM separation call `without_rows`, which returns a filtered copy instead of mutating the instance.

## Attributes

| Name | Type | Description |
|----|----|----|
| dependent | pd.DataFrame | The dependent variable (left-hand side of the main equation). |
| independent | pd.DataFrame | The regressors of the main equation. |
| fixed_effects | pd.DataFrame or None | Fixed-effect levels, encoded as integers. |
| effects | list\[within.Effect\] or None | Complete fixed effects with level codes, intercept flags, and varying-slope variables, or None when no fixed effects are specified. |
| endogenous | pd.DataFrame or None | The endogenous regressor in an IV model. |
| instruments | pd.DataFrame or None | Instruments for the IV model. |
| weights | pd.DataFrame or None | Numeric observation weights for weighted estimation. |
| offset | pd.DataFrame or None | The evaluated numeric offset column, or `None` without an offset. |
| model_spec | Mapping\[str, formulaic.ModelSpec\] | The underlying formulaic model specifications keyed by role. |
| n_rows | int | Number of rows that survived every filtering stage. |
| dropped_row_index | frozenset\[int\] | Positions of the dropped rows in the frame the matrix was built from. |
| dropped_by_stage | DroppedRowCounts | Dropped rows counted by the filtering stage that removed them. |

## See Also

[create_model_matrix()](../reference/estimation.formula.model_matrix.create_model_matrix.llms.md) : Construct tables from a parsed formula. [Working with fitted models](../reference-guide/fitted-models.llms.md) : Inspect common fitted state. [Data retention](../reference-guide/model-retention.llms.md) : Understand which state is retained.

## Methods

| Method | Purpose |
|----|----|
| [fit.model_matrix.column_keys()](#pyfixest.estimation.state.ModelMatrix.column_keys) | Key the columns of one frame by their rendered term and name. |
| [fit.model_matrix.without_rows()](#pyfixest.estimation.state.ModelMatrix.without_rows) | Return a shallow copy without `rows`, counted under `stage`. |

### fit.model_matrix.column_keys()

Access as `fit.model_matrix.column_keys(...)`.

``` python
fit.model_matrix.column_keys(role)
```

Key the columns of one frame by their rendered term and name.

Distinct terms can encode columns with equal names, e.g. `i(f3, X2)` and `i(f3, np.exp(X2 / 5))`, so names alone cannot share cached demeaned columns across models.

### fit.model_matrix.without_rows()

Access as `fit.model_matrix.without_rows(...)`.

``` python
fit.model_matrix.without_rows(rows, *, stage)
```

Return a shallow copy without `rows`, counted under `stage`.

The copied object receives a new filtered data frame and dropped-row bookkeeping that counts `rows` under `stage`; its unchanged formula metadata remains shared with the original object. An empty `rows` sequence returns this instance unchanged.
