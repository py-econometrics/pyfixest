from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain

import numpy as np
import pandas as pd
import polars as pl
from formulars import Role
from numpy.typing import NDArray
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.errors import EmptyEstimationSampleError
from pyfixest.estimation.formula.model_spec import (
    EvaluatedFormulas,
    FittedDesign,
    coefficient_names,
    role_columns,
)
from pyfixest.estimation.formula.parse import Formula, column_term, parse_term
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts
from pyfixest.estimation.internals.named_columns import NamedColumns
from pyfixest.utils.dev_utils import _find_stack_level


@dataclass(frozen=True, slots=True)
class FixedEffectSpecification:
    """One fixed effect and the names of its columns.

    Attributes
    ----------
    name : str
        The effect as written in the formula, such as `f1:f2` or `f1[z]`.
    codes : str
        The column with the integer codes of its levels.
    intercept : bool
        Whether each level has an intercept; `f1[[z]]` has only slopes.
    slopes : tuple[str, ...]
        The columns with the varying-slope variables.
    """

    name: str
    codes: str
    intercept: bool
    slopes: tuple[str, ...]


class ModelMatrix:
    r"""
    Organize the columns of one evaluated formula by input role.

    The model matrix contains the dependent variable, regressors, fixed-effect
    levels and varying-slope variables, instruments, observation weights, and
    offsets as specified by the formula and estimation options.

    Later filtering goes through `without_rows()`, so row identity and
    dropped-row tracking stay aligned with the estimation sample. The retained tables are read-only: within and
    solver transforms produce separate arrays, and prediction and refits reuse
    the fitted encoding when they need the original design.

    Available as `fit.model_matrix` when retained by the fitted model (see
    [data retention](/reference-guide/model-retention.qmd)); for direct use,
    import it from `pyfixest.estimation.formula.model_matrix`. Its properties
    expose each role as a pandas DataFrame. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Parameters
    ----------
    columns : NamedColumns
        The numeric columns on the estimation sample. They can hold columns of other
        models of the batch.
    codes : Mapping[str, NDArray]
        The level codes of the fixed effects by name.
    index : pd.Index
        Positions of the rows of `columns` in the frame that they were built from.
    names_by_role : Mapping[str, Mapping[str, str]]
        The columns of this model by role, without the fixed effects. Each name in
        `columns` has the name that its coefficient has in the results.
    fixed_effect_specifications : tuple[FixedEffectSpecification, ...]
        The fixed effects and their columns.
    model_spec : FittedDesign
        The fitted formula.
    dropped_row_index : frozenset[int]
        Positions of the rows that are not in `index`.
    dropped_by_stage : DroppedRowCounts
        Dropped rows counted by the filtering stage that removed them.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data(seed=1234))
    fit.model_matrix.dependent.head()
    ```

    This instance retains the model matrix after construction.
    Estimator-level row filters such as GLM
    separation call `without_rows`, which returns a filtered copy instead of
    mutating the instance.

    Attributes
    ----------
    dependent : pd.DataFrame
        The dependent variable (left-hand side of the main equation).
    independent : pd.DataFrame
        The regressors of the main equation.
    fixed_effects : pd.DataFrame or None
        Fixed-effect levels, encoded as integers.
    effects : list[within.Effect] or None
        Complete fixed effects with level codes, intercept flags, and varying-slope
        variables, or None when no fixed effects are specified.
    endogenous : pd.DataFrame or None
        The endogenous regressor in an IV model.
    instruments : pd.DataFrame or None
        Instruments for the IV model.
    weights : pd.DataFrame or None
        Numeric observation weights for weighted estimation.
    offset : pd.DataFrame or None
        The evaluated numeric offset column, or `None` without an offset.
    model_spec : FittedDesign
        The fitted formula, which replays the design on new data.
    n_rows : int
        Number of rows that survived every filtering stage.
    dropped_row_index : frozenset[int]
        Positions of the dropped rows in the frame the matrix was built from.
    dropped_by_stage : DroppedRowCounts
        Dropped rows counted by the filtering stage that removed them.

    See Also
    --------
    [create_model_matrix()](/reference/estimation.formula.model_matrix.create_model_matrix.qmd) : Construct tables from a parsed formula.
    [Working with fitted models](/reference-guide/fitted-models.qmd) : Inspect common fitted state.
    [Data retention](/reference-guide/model-retention.qmd) : Understand which state is retained.
    """

    def __init__(
        self,
        columns: NamedColumns,
        *,
        codes: Mapping[str, NDArray],
        index: pd.Index,
        names_by_role: Mapping[str, Mapping[str, str]],
        fixed_effect_specifications: tuple[FixedEffectSpecification, ...],
        model_spec: FittedDesign,
        dropped_row_index: frozenset[int],
        dropped_by_stage: DroppedRowCounts,
    ) -> None:
        for role in ("independent", "instruments"):
            _reject_equal_names(names_by_role.get(role, {}))
        self._index = index
        self._names_by_role = names_by_role
        self._fixed_effect_specifications = fixed_effect_specifications
        self._model_spec = model_spec
        self._dropped_row_index = dropped_row_index
        self._dropped_by_stage = dropped_by_stage
        self._stored = columns
        self._codes = codes

    def names_in_batch(self, role: str) -> list[str]:
        """Return the names that the columns of one role have in the whole batch.

        They tell columns of two models apart that have the same coefficient name.
        """
        return list(self._names_by_role[role])

    def coefficient_names(self, role: str) -> list[str]:
        """Return the names of the columns of one role, without copying their values."""
        return list(self._names_by_role[role].values())

    def values(self, role: str) -> NDArray[np.float64]:
        """Return the read-only values of one role, without a copy if possible."""
        return self._stored.select(self.names_in_batch(role))

    def _columns(self, role: str) -> pd.DataFrame:
        """Copy the columns of one role, under the names of their coefficients."""
        return pd.DataFrame(
            np.array(self.values(role), order="F"),
            index=self._index,
            columns=self.coefficient_names(role),
            copy=False,
        )

    def _optional_columns(self, role: str) -> pd.DataFrame | None:
        """Return the columns of one role, `None` if the model lacks it."""
        return self._columns(role) if role in self._names_by_role else None

    def without_rows(self, rows: list[int], *, stage: DropStageOptions) -> ModelMatrix:
        """Return a shallow copy without ``rows``, counted under ``stage``.

        The copied object receives new filtered columns and dropped-row
        bookkeeping that counts ``rows`` under ``stage``; its unchanged formula
        metadata remains shared with the original object. An empty ``rows``
        sequence returns this instance unchanged.
        """
        if not rows:
            return self
        filtered = copy.copy(self)
        is_kept = ~self._index.isin(rows)
        filtered._index = self._index[is_kept]
        filtered._stored = NamedColumns(
            values=np.asfortranarray(self._stored.values[is_kept]),
            names=self._stored.names,
        )
        filtered._codes = {name: code[is_kept] for name, code in self._codes.items()}
        filtered._dropped_row_index = self._dropped_row_index.union(rows)
        n_dropped = self.n_rows - filtered.n_rows
        counts = self._dropped_by_stage
        filtered._dropped_by_stage = replace(
            counts, **{stage: getattr(counts, stage) + n_dropped}
        )
        return filtered

    @property
    def dependent(self) -> pd.DataFrame:
        """
        Get the dependent variable from the model.

        Returns
        -------
        pd.DataFrame
            `DataFrame` containing the dependent variable (left-hand side
            of the main equation).
        """
        return self._columns("dependent")

    @property
    def independent(self) -> pd.DataFrame:
        """
        Get the regressors of the main equation.

        Returns
        -------
        pd.DataFrame
            `DataFrame` containing the regressors of the main equation.
            Intercept columns are excluded when a fixed effect has level
            intercepts or `drop_intercept=True`.
        """
        return self._columns("independent")

    @property
    def fixed_effects(self) -> pd.DataFrame | None:
        """
        Get the fixed-effect levels.

        Returns
        -------
        pd.DataFrame or None
            `DataFrame` containing the fixed-effect levels encoded as integers,
            or `None` if no fixed effects are specified in the model.
        """
        if not self._fixed_effect_specifications:
            return None
        codes = {
            fe.name: self._codes[fe.codes] for fe in self._fixed_effect_specifications
        }
        return pd.DataFrame(codes, index=self._index, copy=True)

    @property
    def fixed_effect_specifications(self) -> tuple[FixedEffectSpecification, ...]:
        """
        Get the specification of each materialized fixed effect.

        Returns
        -------
        tuple[FixedEffectSpecification, ...]
            Specifications in the column order of `fixed_effects`, which say
            whether each effect has an intercept and which slopes it has.
            Empty without fixed effects.
        """
        return self._fixed_effect_specifications

    @property
    def effects(self) -> list[Effect] | None:
        """
        Build complete fixed effects for the ``within`` solver.

        Returns
        -------
        list[within.Effect] or None
            Each effect contains its own integer level codes, intercept flag,
            and numeric varying-slope variables for the retained rows. Effects
            follow the column order of `fixed_effects`. Returns None without
            fixed effects.
        """
        if not self._fixed_effect_specifications:
            return None
        return [
            Effect(
                levels=np.ascontiguousarray(self._codes[fe.codes], dtype=np.uint32),
                intercept=fe.intercept,
                slopes=[self._stored.select([slope])[:, 0] for slope in fe.slopes],
            )
            for fe in self._fixed_effect_specifications
        ]

    @property
    def endogenous(self) -> pd.DataFrame | None:
        """
        Get the endogenous regressor in an IV model.

        Returns
        -------
        pd.DataFrame or None
            The endogenous regressor in an IV model, or `None` for other models.
        """
        return self._optional_columns("endogenous")

    @property
    def instruments(self) -> pd.DataFrame | None:
        """
        Get the instruments in an IV model.

        Returns
        -------
        pd.DataFrame or None
            `DataFrame` containing the instrumental variable(s) (right-hand side
            of the first-stage equation in IV estimation), or `None` if not
            using instrumental variables. Intercept columns are excluded when
            fixed effects are present.
        """
        return self._optional_columns("instruments")

    @property
    def weights(self) -> pd.DataFrame | None:
        """
        Get the observation weights for weighted estimation.

        Returns
        -------
        pd.DataFrame or None
            `DataFrame` containing the observation weights (must be non-negative
            numeric values), or `None` if no weights are specified.
        """
        return self._optional_columns("weights")

    @property
    def offset(self) -> pd.DataFrame | None:
        """
        Get the evaluated offset for GLM estimation.

        Returns
        -------
        pd.DataFrame or None
            `DataFrame` containing the evaluated offset expression, which is
            added to the linear predictor with a fixed coefficient of 1, or
            `None` if no offset is specified.
        """
        return self._optional_columns("offset")

    @property
    def model_spec(self) -> FittedDesign:
        """The fitted formula, which holds none of the data."""
        return self._model_spec

    @property
    def n_rows(self) -> int:
        """Number of rows kept after every filtering stage, including ``without_rows``."""
        return len(self._index)

    @property
    def dropped_row_index(self) -> frozenset[int]:
        """Positions of dropped rows, including ``without_rows`` drops.

        Positions count from zero in the frame this matrix was built from,
        which ``create_model_matrix`` reindexes before materializing.
        """
        return self._dropped_row_index

    @property
    def dropped_by_stage(self) -> DroppedRowCounts:
        """Dropped rows by filtering stage, including ``without_rows`` drops."""
        return self._dropped_by_stage


def create_model_matrix(
    formula: Formula,
    data: pd.DataFrame,
    weights: str | None = None,
    offset: str | None = None,
    drop_singletons: bool = False,
    drop_intercept: bool = False,
) -> ModelMatrix:
    r"""
    Create a `ModelMatrix` from a formula and data.

    This function constructs model matrices for econometric estimation by parsing
    the formula and extracting the dependent variable, regressors, fixed effects,
    instruments, and observation weights from the provided data.

    Parameters
    ----------
    formula : Formula
        The model formula, including the dependent variable, regressors, any
        fixed effects, and any instruments.
    data : pd.DataFrame
        The input data containing all variables referenced in the formula.
        It is not modified.
    weights : str or None, default=None
        Expression that evaluates to one numeric column of observation weights.
        Rows with a missing, infinite or zero weight are removed; negative
        weights raise a ValueError. `None` omits weights.
    offset : str or None, default=None
        Expression that evaluates to one numeric offset column. The
        offset is added to the linear predictor with a fixed coefficient of 1.
        Rows with missing offset values are dropped together with missing rows
        in the rest of the formula.
    drop_singletons : bool, default=False
        If `True`, drop rows in singleton levels of any fixed effect with level
        intercepts.
    drop_intercept : bool, default=False
        If `True`, remove the intercept column from the design and instrument
        matrices after encoding, so categorical regressors still omit their
        reference level. The intercept is always removed when a fixed effect
        has level intercepts, regardless of this option; slope-only effects
        such as `f1[[z]]` keep it.

    Returns
    -------
    ModelMatrix
        Aligned tables for the dependent variable, regressors, fixed effects,
        instruments, observation weights, and offset, along with dropped-row
        metadata. Row indices are zero-based positions in the supplied data.
        Rows with missing or infinite values are dropped; singleton removal is
        optional.

    Examples
    --------
    ```{python}
    import pyfixest as pf
    from pyfixest.estimation.formula.model_matrix import create_model_matrix
    from pyfixest.estimation.formula.parse import Formula

    data = pf.get_data(seed=1234)
    formula = Formula.parse("Y ~ X1 + f1 + f2")[0]
    model_matrix = create_model_matrix(formula=formula, data=data)
    model_matrix.independent.head(), model_matrix.dropped_by_stage
    ```

    See Also
    --------
    [Formula](/reference/estimation.formula.parse.Formula.qmd) : Parse a formula before constructing matrices.
    [ModelMatrix](/reference/estimation.state.ModelMatrix.qmd) : Inspect frames, offsets, and dropped rows.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Public formula interface.
    """
    sample = evaluate_sample([formula], data, weights=weights, offset=offset)
    batch = sample.batch(
        [0], drop_singletons=drop_singletons, drop_intercept=drop_intercept
    )
    return batch.model_matrix(0)


class ModelMatrixBatch:
    """The model matrices of one batch, with the columns they share stored once.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. Their model matrices have the same rows.

    Parameters
    ----------
    model_matrix_by_position : Mapping[int, ModelMatrix]
        The model matrices by the positions of their models in the call. They
        share the columns that several models use: columns with equal names have
        equal values.
    """

    def __init__(self, model_matrix_by_position: Mapping[int, ModelMatrix]) -> None:
        self._model_matrix_by_position = model_matrix_by_position

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models in the call."""
        return tuple(self._model_matrix_by_position)

    def columns_to_demean(self) -> NamedColumns:
        """Select the columns that OLS or IV models demean, for all models at once.

        These are the dependent variables, regressors, endogenous regressors and
        instruments. A column that several models use occurs once.
        """
        model_matrices = list(self._model_matrix_by_position.values())
        names = dict.fromkeys(
            name
            for model_matrix in model_matrices
            for role in ("dependent", "independent", "endogenous", "instruments")
            for name in model_matrix._names_by_role.get(role, ())
        )
        return NamedColumns(
            values=model_matrices[0]._stored.select(list(names)), names=tuple(names)
        )

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        The models of a batch share the columns that several of them use. This is
        safe because the columns are read-only, and every table made from them is a
        copy.
        """
        return self._model_matrix_by_position[model_position]


@dataclass(frozen=True, kw_only=True)
class EvaluatedSample:
    """The models of one call, evaluated on the rows that all of them can use.

    Create it with `evaluate_sample()`. A row that one formula, the weights or the
    offset cannot use is left out for all models.

    Attributes
    ----------
    formulas : Sequence[Formula]
        The formulas of the models.
    first_stages : list[str or None]
        The first stage of each IV model, `None` for other models.
    weights : str or None
        The formula of the weights column.
    offset : str or None
        The formula of the offset.
    evaluated : EvaluatedFormulas
        The columns of all these formulas.
    """

    formulas: Sequence[Formula]
    first_stages: list[str | None]
    weights: str | None
    offset: str | None
    evaluated: EvaluatedFormulas

    @property
    def batches(self) -> list[list[int]]:
        """The positions of the models that have the same fixed effects."""
        batches: dict[str | None, list[int]] = {}
        for position, formula in enumerate(self.formulas):
            batches.setdefault(formula.fixed_effects_key, []).append(position)
        return list(batches.values())

    def batch(
        self, positions: Sequence[int], *, drop_singletons: bool, drop_intercept: bool
    ) -> ModelMatrixBatch:
        """Build the model matrices of the models at `positions`.

        The models must have the same fixed effects. Rows with zero weight and
        singletons are dropped here, for all of these models at once.
        """
        evaluated = self.evaluated
        shared, fixed_effects = _fixed_effect_columns(
            evaluated, self.formulas[positions[0]].source
        )
        weights = _single_column(evaluated, self.weights, "weights")
        offset = _single_column(evaluated, self.offset, "offset")
        shared |= weights | offset

        names_by_role_by_position: dict[int, dict[str, dict[str, str]]] = {}
        for position in positions:
            second_stage = self.formulas[position].source
            first_stage = self.first_stages[position]
            columns = _regression_columns(
                evaluated,
                second_stage=second_stage,
                first_stage=first_stage,
                drop_intercept=drop_intercept,
            )
            coefficients = coefficient_names(evaluated[second_stage].fitted)
            if first_stage is not None:
                coefficients |= coefficient_names(evaluated[first_stage].fitted)
            for role_columns_ in columns.values():
                shared |= role_columns_
            if weights:
                columns["weights"] = weights
            if offset:
                columns["offset"] = offset
            names_by_role_by_position[position] = {
                role: {name: coefficients.get(name, name) for name in names}
                for role, names in columns.items()
            }

        sample, codes, index, dropped_by_stage = _estimation_sample(
            shared,
            evaluated,
            weights=list(weights),
            fixed_effects=fixed_effects,
            drop_singletons=drop_singletons,
        )
        is_dropped = np.ones(len(evaluated.is_valid), dtype=np.bool_)
        is_dropped[index] = False
        dropped_row_index = frozenset(np.flatnonzero(is_dropped).tolist())
        return ModelMatrixBatch(
            {
                position: ModelMatrix(
                    sample,
                    codes=codes,
                    index=index,
                    names_by_role=names_by_role,
                    fixed_effect_specifications=fixed_effects,
                    model_spec=evaluated.fitted_design(
                        self.formulas[position].source, offset=self.offset
                    ),
                    dropped_row_index=dropped_row_index,
                    dropped_by_stage=dropped_by_stage,
                )
                for position, names_by_role in names_by_role_by_position.items()
            }
        )


def evaluate_sample(
    formulas: Sequence[Formula],
    data: pd.DataFrame,
    *,
    weights: str | None,
    offset: str | None,
) -> EvaluatedSample:
    """Evaluate the models of one call, and warn about the rows that they lose."""
    first_stages = [
        str(formula.parsed.first_stages()[0])
        if formula.is_instrumental_variable
        else None
        for formula in formulas
    ]
    weights_source = offset_source = None
    if weights is not None:
        # A column comes first, also one with a name such as `my w` or `log(w)`.
        weights_source = (
            column_term(weights)
            if weights in data
            else parse_term(weights, argument="weights")
        )
    if offset is not None:
        offset_source = parse_term(offset, argument="offset")
    sources_by_model = [
        [
            source
            for source in (formula.source, first, weights_source, offset_source)
            if source is not None
        ]
        for formula, first in zip(formulas, first_stages, strict=True)
    ]
    if weights_source is not None:
        # Alone, to see the weights of rows that another variable drops.
        alone = EvaluatedFormulas([weights_source], data)
        (column,) = _single_column(alone, weights_source, "weights").values()
        if n_negative := int((column < 0).sum()):
            raise ValueError(
                f"weights={weights!r} must have only non-negative values. Found "
                f"{n_negative} negative values. Check the weight calculation."
            )
    evaluated = EvaluatedFormulas(list(chain(*sources_by_model)), data)
    _warn_dropped(
        evaluated.n_infinite,
        ("from all models of this call " if len(formulas) > 1 else "")
        + "in which a variable or function is infinite or undefined, such as "
        "`log(0)` or `log(-1)`.",
    )
    incomplete = [evaluated.incomplete_columns(model) for model in sources_by_model]
    # Every model reads the weights and the offset, so they never make a difference.
    if any(columns != incomplete[0] for columns in incomplete):
        _warn_dropped(
            evaluated.n_missing,
            f"with a missing value in at least one of the {len(formulas)} models of "
            "this call. Since pyfixest 0.80.0, all models of a call are fitted on the "
            "same rows. Fit them in separate calls to use all rows of each.",
        )
    if len(formulas) > 1 and len(data) and not evaluated.is_valid.any():
        raise EmptyEstimationSampleError(
            f"No observations are available for the {len(formulas)} models of this call. "
            "They share the rows that all of them can use, and there is none (missing "
            f"values={evaluated.n_missing}, infinite values={evaluated.n_infinite}). "
            "Fit the models in separate calls."
        )
    return EvaluatedSample(
        formulas=formulas,
        first_stages=first_stages,
        weights=weights_source,
        offset=offset_source,
        evaluated=evaluated,
    )


def _fixed_effect_columns(
    evaluated: EvaluatedFormulas, source: str
) -> tuple[dict[str, pl.Series], tuple[FixedEffectSpecification, ...]]:
    """Return the codes and slopes of the fixed effects, and what they belong to."""
    columns: dict[str, pl.Series] = {}
    specifications = []
    for effect in evaluated[source].fixed_effects:
        slopes = {slope.name: slope for slope in effect.loadings}
        columns |= {effect.codes.name: effect.codes, **slopes}
        specifications.append(
            FixedEffectSpecification(
                name=str(effect.effect),
                codes=effect.codes.name,
                intercept=effect.intercept,
                slopes=tuple(slopes),
            )
        )
    return columns, tuple(specifications)


def _regression_columns(
    evaluated: EvaluatedFormulas,
    *,
    second_stage: str,
    first_stage: str | None,
    drop_intercept: bool,
) -> dict[str, dict[str, pl.Series]]:
    """Return the columns of one model by role and name."""
    columns = {
        "dependent": _single_column(
            evaluated, second_stage, "dependent variable", role=Role.Dependent
        ),
        "independent": role_columns(evaluated[second_stage], Role.Independent),
    }
    if first_stage is not None:
        columns["endogenous"] = _single_column(
            evaluated, first_stage, "endogenous regressor", role=Role.Dependent
        )
        # The first stage can code the same controls differently.
        columns["instruments"] = columns["independent"] | role_columns(
            evaluated[first_stage], Role.Independent
        )
        columns["independent"] |= columns["endogenous"]
    if drop_intercept:
        # The name of the intercept; a column `1` of the data has backticks.
        columns["independent"].pop("1", None)
        columns.get("instruments", {}).pop("1", None)
    # The intercept has no factors. Fixed effects replace it, so it does not count.
    omitted = {
        str(term): None
        for source in (second_stage, first_stage)
        if source is not None
        for term in evaluated[source].fitted.terms(Role.Independent)
        if term.factors and not term.columns
    }
    if omitted and not columns["independent"] and evaluated.is_valid.any():
        reason = (
            "collinear with its fixed effects"
            if evaluated[second_stage].fixed_effects
            else "omitted, so none is left"
        )
        raise ValueError(
            f"All regressors of `{second_stage}` are {reason}: {list(omitted)}."
        )
    if omitted:
        warnings.warn(
            f"The terms {list(omitted)} of `{second_stage}` have no coefficient, "
            "because the other terms span them.",
            UserWarning,
            stacklevel=_find_stack_level(),
        )
    return columns


def _reject_equal_names(names: Mapping[str, str]) -> None:
    """Raise if two columns of a model have the same coefficient name."""
    column_by_name: dict[str, str] = {}
    for column, name in names.items():
        if name in column_by_name:
            raise ValueError(
                f"The columns {[column_by_name[name], column]} would both have the "
                f"coefficient name `{name}`. Give the bins of a variable different "
                "labels."
            )
        column_by_name[name] = column


def _single_column(
    evaluated: EvaluatedFormulas,
    source: str | None,
    label: str,
    *,
    role: Role = Role.Independent,
) -> dict[str, pl.Series]:
    """Return the only column of a role, which must be numeric."""
    if source is None:
        return {}
    built = evaluated[source]
    if [column.levels for column in built.fitted.columns(role)] != [{}]:
        raise TypeError(
            f"The {label} must be one numeric column; got "
            f"{[str(term) for term in built.fitted.terms(role)]}. Convert a "
            "categorical column to numbers."
        )
    return role_columns(built, role)


def _estimation_sample(
    columns: Mapping[str, pl.Series],
    evaluated: EvaluatedFormulas,
    *,
    weights: list[str],
    fixed_effects: Sequence[FixedEffectSpecification],
    drop_singletons: bool,
) -> tuple[NamedColumns, dict[str, NDArray], pd.Index, DroppedRowCounts]:
    """Write the estimation sample into one matrix, next to the level codes.

    Also returns the positions of the rows in the data.
    """
    is_valid = evaluated.is_valid
    codes = {
        effect.codes: columns[effect.codes].filter(is_valid).to_numpy().astype(np.int32)
        for effect in fixed_effects
    }
    rows = np.flatnonzero(is_valid.to_numpy())

    # Zero-weight rows go first, so they cannot keep a singleton level.
    is_kept = np.ones(len(rows), dtype=np.bool_)
    for name in weights:
        is_kept = columns[name].filter(is_valid).to_numpy() != 0
    n_zero_weight = int((~is_kept).sum())
    _warn_dropped(n_zero_weight, "with zero weight.")
    n_singletons = 0
    # Only fixed effects with an intercept per level have singletons.
    level_codes = [
        codes[effect.codes][is_kept] for effect in fixed_effects if effect.intercept
    ]
    if drop_singletons and level_codes:
        is_singleton = detect_singletons(np.column_stack(level_codes))
        n_singletons = int(is_singleton.sum())
        is_kept[np.flatnonzero(is_kept)[is_singleton]] = False
        _warn_dropped(
            n_singletons,
            'in a singleton fixed-effect level. Set fixef_rm="none" to keep it.'
            if n_singletons == 1
            else 'in singleton fixed-effect levels. Set fixef_rm="none" to keep them.',
        )
    if n_zero_weight or n_singletons:
        rows = rows[is_kept]
        codes = {name: code[is_kept] for name, code in codes.items()}
    table = pl.DataFrame({name: columns[name] for name in columns if name not in codes})
    if len(rows) < len(is_valid):
        is_used = np.zeros(len(is_valid), dtype=np.bool_)
        is_used[rows] = True
        table = table.filter(is_used)
    # Polars writes dummies and numbers into one matrix, with no table in between.
    values = np.asfortranarray(table.to_numpy(order="fortran"), dtype=np.float64)
    return (
        NamedColumns(values=values, names=tuple(table.columns)),
        codes,
        pd.Index(rows),
        DroppedRowCounts(
            missing=evaluated.n_missing,
            infinite=evaluated.n_infinite,
            zero_weight=n_zero_weight,
            singleton=n_singletons,
        ),
    )


def _warn_dropped(n_dropped: int, reason: str) -> None:
    """Warn "Dropped {n} row(s) {reason}", unless no row was dropped."""
    if n_dropped:
        rows = "row" if n_dropped == 1 else "rows"
        warnings.warn(f"Dropped {n_dropped} {rows} {reason}")
