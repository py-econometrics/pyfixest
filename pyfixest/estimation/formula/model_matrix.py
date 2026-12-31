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
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.errors import EmptyEstimationSampleError
from pyfixest.estimation.formula.model_spec import (
    INTERCEPT,
    EvaluatedFormulas,
    FittedDesign,
    fixed_effect_codes,
    is_level,
    role_columns,
)
from pyfixest.estimation.formula.parse import Formula, parse_offset
from pyfixest.estimation.formula.utils import _get_weights
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts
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
    data : pd.DataFrame
        The columns on the estimation sample. It can hold columns of other models.
    names_by_role : Mapping[str, list[str]]
        The columns of this model by role, without the fixed effects.
    fixed_effect_specifications : tuple[FixedEffectSpecification, ...]
        The fixed effects and their columns.
    model_spec : FittedDesign
        The fitted formula.
    dropped_row_index : frozenset[int]
        Positions of the rows that are not in `data`.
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

    _data: pd.DataFrame

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        names_by_role: Mapping[str, list[str]],
        fixed_effect_specifications: tuple[FixedEffectSpecification, ...],
        model_spec: FittedDesign,
        dropped_row_index: frozenset[int],
        dropped_by_stage: DroppedRowCounts,
    ) -> None:
        self._data = data
        self._names_by_role = names_by_role
        self._fixed_effect_specifications = fixed_effect_specifications
        self._model_spec = model_spec
        self._dropped_row_index = dropped_row_index
        self._dropped_by_stage = dropped_by_stage

    def _with_own_columns(self) -> ModelMatrix:
        """Return a copy that holds the columns of this model only."""
        names = {name for names in self._names_by_role.values() for name in names}
        for effect in self._fixed_effect_specifications:
            names |= {effect.codes, *effect.slopes}
        model_matrix = copy.copy(self)
        model_matrix._data = self._data.loc[
            :, [name in names for name in self._data.columns]
        ].copy()
        return model_matrix

    def _columns(self, role: str) -> pd.DataFrame | None:
        """Return the columns of one role, `None` if the model lacks it."""
        names = self._names_by_role.get(role)
        return None if names is None else self._data.loc[:, names]

    def without_rows(self, rows: list[int], *, stage: DropStageOptions) -> ModelMatrix:
        """Return a shallow copy without ``rows``, counted under ``stage``.

        The copied object receives a new filtered data frame and dropped-row
        bookkeeping that counts ``rows`` under ``stage``; its unchanged formula
        metadata remains shared with the original object. An empty ``rows``
        sequence returns this instance unchanged.
        """
        if not rows:
            return self
        filtered = copy.copy(self)
        filtered._data = self._data.drop(index=rows)
        filtered._dropped_row_index = self._dropped_row_index.union(rows)
        n_dropped = len(self._data) - len(filtered._data)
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
        return self._data.loc[:, self._names_by_role["dependent"]]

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
        return self._data.loc[:, self._names_by_role["independent"]]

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
        name_by_codes = {fe.codes: fe.name for fe in self._fixed_effect_specifications}
        if not name_by_codes:
            return None
        return self._data.loc[:, list(name_by_codes)].rename(columns=name_by_codes)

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
                levels=np.ascontiguousarray(self._data[fe.codes], dtype=np.uint32),
                intercept=fe.intercept,
                slopes=[
                    np.ascontiguousarray(self._data[slope], dtype=np.float64)
                    for slope in fe.slopes
                ],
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
        return self._columns("endogenous")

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
        return self._columns("instruments")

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
        return self._columns("weights")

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
        return self._columns("offset")

    @property
    def model_spec(self) -> FittedDesign:
        """The fitted formula, which holds none of the data."""
        return self._model_spec

    @property
    def n_rows(self) -> int:
        """Number of rows kept after every filtering stage, including ``without_rows``."""
        return len(self._data)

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
        Column name for observation weights, converted with `pandas.to_numeric`.
        Values must be nonnegative. Missing and zero-weight rows are removed;
        negative or nonnumeric weights raise ValueError. `None` omits weights.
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
        share one frame, which stores a column of several models once: columns
        with equal names have equal values.
    """

    def __init__(self, model_matrix_by_position: Mapping[int, ModelMatrix]) -> None:
        self._model_matrix_by_position = model_matrix_by_position

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models in the call."""
        return tuple(self._model_matrix_by_position)

    def columns_to_demean(self) -> pd.DataFrame:
        """Select the columns that OLS or IV models demean, for all models at once.

        These are the dependent variables, regressors, endogenous regressors and
        instruments. A column that several models use occurs once.
        """
        model_matrices = list(self._model_matrix_by_position.values())
        names = dict.fromkeys(
            name
            for model_matrix in model_matrices
            for role in ("dependent", "independent", "endogenous", "instruments")
            for name in model_matrix._names_by_role.get(role, [])
        )
        return model_matrices[0]._data.loc[:, list(names)]

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        No two fitted models share arrays: each model of a batch gets a copy of
        its columns. The only model of a batch gets the stored arrays, so a
        single fit makes no copy.
        """
        model_matrix = self._model_matrix_by_position[model_position]
        if len(self._model_matrix_by_position) == 1:
            return model_matrix
        return model_matrix._with_own_columns()


@dataclass(frozen=True, kw_only=True)
class EvaluatedSample:
    """The models of one call, evaluated on the rows that all of them can use.

    Create it with `evaluate_sample()`. A row that one formula, the weights or the
    offset cannot use is left out for all models.

    Attributes
    ----------
    formulas : Sequence[Formula]
        The formulas of the models.
    second_stages : list[str]
        The formula of each model without its instrument block.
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
    second_stages: list[str]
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
            evaluated, self.second_stages[positions[0]]
        )
        weights = _single_column(evaluated, self.weights, "weights")
        offset = _single_column(evaluated, self.offset, "offset")
        shared |= weights | offset

        names_by_role_by_position: dict[int, dict[str, list[str]]] = {}
        for position in positions:
            columns = _regression_columns(
                evaluated,
                second_stage=self.second_stages[position],
                first_stage=self.first_stages[position],
                drop_intercept=drop_intercept,
            )
            for role_columns_ in columns.values():
                shared |= role_columns_
            if weights:
                columns["weights"] = weights
            if offset:
                columns["offset"] = offset
            names_by_role_by_position[position] = {
                role: list(names) for role, names in columns.items()
            }

        frame, dropped_by_stage = _estimation_sample(
            shared,
            evaluated,
            weights=list(weights),
            fixed_effects=fixed_effects,
            drop_singletons=drop_singletons,
        )
        is_dropped = np.ones(len(evaluated.is_valid), dtype=np.bool_)
        is_dropped[frame.index] = False
        dropped_row_index = frozenset(np.flatnonzero(is_dropped).tolist())
        return ModelMatrixBatch(
            {
                position: ModelMatrix(
                    frame,
                    names_by_role=names_by_role,
                    fixed_effect_specifications=fixed_effects,
                    model_spec=evaluated.fitted_design(
                        self.second_stages[position], offset=self.offset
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
    second_stages = [formula.without_instruments().source for formula in formulas]
    first_stages = [
        str(formula.parsed.first_stages()[0])
        if formula.is_instrumental_variable
        else None
        for formula in formulas
    ]
    weights_source = None
    if weights is not None:
        data = data.copy(deep=False)
        data[weights] = _get_weights(data, weights)
        weights_source = "`{}` - 1".format(weights.replace("`", "``"))
    offset_source = None if offset is None else parse_offset(offset)
    sources_by_model = {
        formula.render(): [
            source
            for source in (second, first, weights_source, offset_source)
            if source is not None
        ]
        for formula, second, first in zip(
            formulas, second_stages, first_stages, strict=True
        )
    }
    evaluated = EvaluatedFormulas(list(chain(*sources_by_model.values())), data)
    _warn_dropped(
        evaluated.n_infinite,
        ("from all models of this call " if len(formulas) > 1 else "")
        + "in which a variable or function is infinite or undefined, such as "
        "`log(0)` or `log(-1)`.",
    )
    if len(formulas) > 1:
        _warn_shared_sample(evaluated, sources_by_model)
    return EvaluatedSample(
        formulas=formulas,
        second_stages=second_stages,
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
        columns |= {effect.codes.name: fixed_effect_codes(effect), **slopes}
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
        columns["independent"].pop(INTERCEPT, None)
        columns.get("instruments", {}).pop(INTERCEPT, None)
    omitted = {
        str(term): None
        for source in (second_stage, first_stage)
        if source is not None
        for term in evaluated[source].fitted.terms(Role.Independent)
        if not term.columns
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
    if [is_level(column) for column in built.fitted.columns(role)] != [False]:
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
) -> tuple[pd.DataFrame, DroppedRowCounts]:
    """Copy the rows of the estimation sample, labeled by their positions."""
    codes = {effect.codes for effect in fixed_effects}
    values = {
        name: column.filter(evaluated.is_valid)
        .to_numpy()
        .astype(np.int32 if name in codes else np.float64)
        for name, column in columns.items()
    }
    rows = np.flatnonzero(evaluated.is_valid.to_numpy())

    # Zero-weight rows go first, so they cannot keep a singleton level.
    is_kept = np.ones(len(rows), dtype=np.bool_)
    for name in weights:
        is_kept = values[name] != 0
    n_zero_weight = int((~is_kept).sum())
    _warn_dropped(n_zero_weight, "with zero weight.")
    n_singletons = 0
    # Only fixed effects with an intercept per level have singletons.
    level_codes = [
        values[effect.codes][is_kept] for effect in fixed_effects if effect.intercept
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
        values = {name: column[is_kept] for name, column in values.items()}
    return (
        pd.DataFrame(values, index=rows, copy=False),
        DroppedRowCounts(
            missing=evaluated.n_missing,
            infinite=evaluated.n_infinite,
            zero_weight=n_zero_weight,
            singleton=n_singletons,
        ),
    )


def _warn_shared_sample(
    evaluated: EvaluatedFormulas, sources_by_model: Mapping[str, list[str]]
) -> None:
    """Warn if a model has no missing value in a row where another model has one.

    Raises if no row is left. `formulars` reports undefined values such as `log(-1)`
    only for all models together, so the warning cannot say how many rows a model
    would use alone.
    """
    n_complete = evaluated.n_complete(chain(*sources_by_model.values()))
    n_by_model = [
        (evaluated.n_complete(sources), model)
        for model, sources in sources_by_model.items()
    ]
    n_alone, _ = max(n_by_model)
    if n_alone > n_complete == 0:
        n_fewest, model = min(n_by_model)
        raise EmptyEstimationSampleError(
            f"No observations are available for the {len(sources_by_model)} models of "
            "this call, which share the rows without missing values in any of them; "
            f"`{model}` alone has {n_fewest}. Leave this model out, or fit the models "
            "in separate calls."
        )
    n_shared = int(evaluated.is_valid.sum())
    if n_complete > n_shared == 0:
        raise EmptyEstimationSampleError(
            f"No observations are available for the {len(sources_by_model)} models of "
            "this call: every row without missing values has an infinite or undefined "
            "value, such as `log(0)`, in at least one of them. Fit the models in "
            "separate calls to find out which."
        )
    if n_alone > n_complete:
        warnings.warn(
            f"The {len(sources_by_model)} models of this call share the {n_shared} "
            "rows without missing or undefined values in any of them. Fit the "
            "models in separate calls to use all rows of each.",
            UserWarning,
            stacklevel=_find_stack_level(),
        )


def _warn_dropped(n_dropped: int, reason: str) -> None:
    """Warn "Dropped {n} row(s) {reason}", unless no row was dropped."""
    if n_dropped:
        rows = "row" if n_dropped == 1 else "rows"
        warnings.warn(f"Dropped {n_dropped} {rows} {reason}")
