from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import DTypeLike, NDArray
from scipy.sparse import csc_matrix, hstack
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.estimation.formula.labels import INTERCEPT
from pyfixest.estimation.formula.model_spec import (
    DesignColumns,
    FittedDesign,
    FittedSample,
    FixedEffectSpecification,
    LabeledColumn,
)
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts


@dataclass(frozen=True, slots=True)
class SampleColumns:
    """The columns of models with equal fixed effects on their estimation sample.

    The models are fitted in one `FittedSample`, so they start from the same rows
    and share the weights. Singletons depend only on the fixed effects. The
    models therefore have one estimation sample, and a column that several of
    them contain is stored once.

    Attributes
    ----------
    values_by_name : dict[str, np.ndarray]
        The union of the models' columns by the names the engine gives them, see
        `ModelMatrix.column_keys`.
    rows : NDArray[np.intp]
        Positions of the rows of the estimation sample, counted in the frame the
        formulas were fitted on.
    dropped_row_index : frozenset[int]
        Positions of all other rows.
    dropped_by_stage : DroppedRowCounts
        Dropped rows counted by the filtering stage that removed them.
    """

    values_by_name: dict[str, np.ndarray]
    rows: NDArray[np.intp]
    dropped_row_index: frozenset[int]
    dropped_by_stage: DroppedRowCounts

    @classmethod
    def collect(
        cls,
        sample: FittedSample,
        designs: Sequence[DesignColumns],
        *,
        drop_singletons: bool,
    ) -> SampleColumns:
        """Copy the columns of `designs` out of the engine and drop rows.

        Rows with zero weight go first, so they cannot keep a singleton level.
        """
        # All designs have the same fixed effects and weights.
        fixed_effects = designs[0].state.fixed_effects
        weight_names = [column.name for column in designs[0].weights or []]
        dtype_by_name: dict[str, DTypeLike] = {
            effect.column: np.int32 for effect in fixed_effects
        }
        dtype_by_name |= dict.fromkeys(weight_names, sample.weights_dtype)
        data_by_name = {
            column.name: column.data
            for design in designs
            for columns in design.columns_by_role.values()
            for column in columns
        }
        values_by_name = {
            name: sample.values(data, dtype=dtype_by_name.get(name, np.float64))
            for name, data in data_by_name.items()
        }

        is_kept = np.ones(len(sample.rows), dtype=np.bool_)
        for name in weight_names:
            is_kept &= values_by_name[name] != 0
        n_zero_weight = int((~is_kept).sum())
        _warn_dropped(n_zero_weight, "with zero weight.")
        n_singletons = 0
        # Singleton detection only for fixed effects without slopes.
        level_codes = [
            values_by_name[effect.column][is_kept]
            for effect in fixed_effects
            if effect.intercept
        ]
        if drop_singletons and level_codes:
            is_singleton = detect_singletons(np.column_stack(level_codes))
            n_singletons = int(is_singleton.sum())
            is_kept[np.flatnonzero(is_kept)[is_singleton]] = False
            _warn_dropped(
                n_singletons,
                'in a singleton fixed-effect level. Set fixef_rm="none" to keep it.'
                if n_singletons == 1
                else "in singleton fixed-effect levels. "
                'Set fixef_rm="none" to keep them.',
            )
        if n_zero_weight or n_singletons:
            for name, values in values_by_name.items():
                values_by_name[name] = values[is_kept]
        return cls(
            values_by_name=values_by_name,
            rows=sample.rows[is_kept],
            dropped_row_index=sample.dropped_row_index.union(
                sample.rows[~is_kept].tolist()
            ),
            dropped_by_stage=DroppedRowCounts(
                missing=sample.n_missing,
                infinite=sample.n_not_finite,
                zero_weight=n_zero_weight,
                singleton=n_singletons,
            ),
        )


class ModelMatrix:
    r"""
    Organize the columns of one fitted formula by input role.

    The model matrix contains the dependent variable, regressors, fixed-effect
    levels and varying-slope variables, instruments, observation weights, and
    offsets as specified by the formula and estimation options.

    `SampleColumns` filters the rows before construction; later filtering goes
    through `without_rows()`, so row identity, dropped-row tracking, and column
    keys stay aligned with the estimation sample. The retained tables are
    read-only: within and solver transforms produce separate arrays, and
    prediction and refits reuse the fitted encoding when they need the original
    design.

    Available as `fit.model_matrix` when retained by the fitted model (see
    [data retention](/reference-guide/model-retention.qmd)); for direct use,
    import it from `pyfixest.estimation.formula.model_matrix`. Its properties
    expose each role as a pandas DataFrame. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Parameters
    ----------
    design : DesignColumns
        The columns of this model by role.
    sample_columns : SampleColumns
        The values of these columns on the estimation sample.
    copy : bool
        Whether to copy the values. Model matrices that share `sample_columns`
        need arrays of their own.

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
        The fitted state of the formula, which replays the design on new data.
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
        self, design: DesignColumns, sample_columns: SampleColumns, *, copy: bool
    ) -> None:
        self._model_spec = design.state
        # Keep the names only: the columns of the design hold the input data in
        # memory. A label that two roles share names one column.
        self._engine_name_by_label: dict[str, str] = {}
        for columns in design.columns_by_role.values():
            for column in columns:
                self._engine_name_by_label.setdefault(column.label, column.name)
        self._dependent_column_names = _labels(design.dependent)
        self._independent_column_names = _labels(design.independent)
        self._endogenous_column_names = _labels(design.endogenous)
        self._instruments_column_names = _labels(design.instruments)
        self._weights_column_names = _labels(design.weights)
        self._offset_column_names = _labels(design.offset)
        self._data = pd.DataFrame(
            {
                label: sample_columns.values_by_name[name]
                for label, name in self._engine_name_by_label.items()
            },
            index=sample_columns.rows,
            copy=copy,
        )
        self._dropped_row_index = sample_columns.dropped_row_index
        self._dropped_by_stage = sample_columns.dropped_by_stage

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
        return self._data.loc[:, self._dependent_column_names or []]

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
        return self._data.loc[:, self._independent_column_names or []]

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
        name_by_column = {
            spec.column: spec.name for spec in self.fixed_effect_specifications
        }
        if not name_by_column:
            return None
        return self._data.loc[:, list(name_by_column)].rename(columns=name_by_column)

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
        return self._model_spec.fixed_effects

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
        if not self.fixed_effect_specifications:
            return None
        return [
            Effect(
                levels=np.ascontiguousarray(
                    self._data[specification.column], dtype=np.uint32
                ),
                intercept=specification.intercept,
                slopes=[
                    np.ascontiguousarray(self._data[slope], dtype=np.float64)
                    for slope in specification.slopes
                ],
            )
            for specification in self.fixed_effect_specifications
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
        if self._endogenous_column_names is None:
            return None
        return self._data.loc[:, self._endogenous_column_names]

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
        if self._instruments_column_names is None:
            return None
        return self._data.loc[:, self._instruments_column_names]

    def column_keys(
        self, role: Literal["dependent", "independent", "endogenous", "instruments"]
    ) -> tuple[str, ...]:
        """Identify the columns of one frame by the names the engine gives them.

        In all model matrices built from one `FittedSample`, columns with the
        same key hold the same values, whatever role they have in each. A
        result computed from a column, such as its demeaned values, can
        therefore be shared by key. pyfixest's names cannot be keys, because
        one column can have two: the slope of `x` for level `b` is called
        `C(g)[b]:x` in `C(g):x` and `C(g)[T.b]:x` in `x + C(g):x`.
        """
        return tuple(
            self._engine_name_by_label[column] for column in self._column_names(role)
        )

    def _column_names(
        self, role: Literal["dependent", "independent", "endogenous", "instruments"]
    ) -> list[str]:
        """Name the columns of one frame, none for a frame the model lacks."""
        columns = {
            "dependent": self._dependent_column_names,
            "independent": self._independent_column_names,
            "endogenous": self._endogenous_column_names,
            "instruments": self._instruments_column_names,
        }[role]
        return [] if columns is None else columns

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
        if self._weights_column_names is None:
            return None
        return self._data.loc[:, self._weights_column_names]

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
        if self._offset_column_names is None:
            return None
        return self._data.loc[:, self._offset_column_names]

    @property
    def model_spec(self) -> FittedDesign:
        """The fitted state of the formula, without its training data."""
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


def _warn_dropped(n_dropped: int, reason: str) -> None:
    """Warn "Dropped {n} row(s) {reason}", unless no row was dropped."""
    if n_dropped:
        rows = "row" if n_dropped == 1 else "rows"
        warnings.warn(f"Dropped {n_dropped} {rows} {reason}")


def _labels(columns: list[LabeledColumn] | None) -> list[str] | None:
    return None if columns is None else [column.label for column in columns]


def create_model_matrix(
    formula: Formula,
    data: pd.DataFrame,
    weights: str | None = None,
    offset: str | None = None,
    drop_singletons: bool = False,
    drop_intercept: bool = False,
    ensure_full_rank: bool = True,
) -> ModelMatrix:
    r"""
    Create a `ModelMatrix` from a formula and data.

    This function constructs model matrices for econometric estimation by fitting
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
    ensure_full_rank : bool, default=True
        If `True`, the engine omits columns that are redundant by the structure
        of the formula, such as one category indicator next to an intercept, and
        terms that the fixed effects absorb. It does not check numerical rank.
        Estimators perform their own numerical collinearity checks later.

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
    sample = FittedSample.fit(
        [formula], data, weights=weights, offset=offset, full_rank=ensure_full_rank
    )
    sample.warn_about_dropped_rows([formula])
    design = sample.columns_of(formula, drop_intercept=drop_intercept)
    sample_columns = SampleColumns.collect(
        sample, [design], drop_singletons=drop_singletons
    )
    return ModelMatrix(design, sample_columns, copy=False)


def create_design_with_fixed_effects_as_regressors(
    formula: Formula,
    data: pd.DataFrame,
    *,
    output: Literal["numpy", "sparse"],
) -> tuple[np.ndarray, np.ndarray | csc_matrix, tuple[str, ...]]:
    """Build a design matrix with the fixed effects of `formula` as dummies.

    The engine has no sparse output, so the dummies are built from its
    fixed-effect codes. Each fixed effect omits its first level.

    Parameters
    ----------
    formula : Formula
        A formula with fixed effects, as in `"Y ~ X1 | f1 + f2"`.
    data : pd.DataFrame
        The estimation sample.
    output : {"numpy", "sparse"}
        Whether the design matrix is a NumPy array or a sparse matrix.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | csc_matrix, tuple[str, ...]]
        The dependent variable, the design matrix and its column names.
    """
    matrix = create_model_matrix(formula, data)
    regressors = matrix.independent
    n_rows = matrix.n_rows
    blocks = [csc_matrix(np.ones((n_rows, 1))), csc_matrix(regressors.to_numpy())]
    names = [INTERCEPT, *regressors.columns]
    for specification in matrix.fixed_effect_specifications:
        row_codes = matrix._data[specification.column].to_numpy()
        # The engine numbers the levels in no particular order.
        codes = specification.sorted_codes()
        codes = codes[np.isin(codes, row_codes)]
        position_by_code = np.empty(codes.max() + 1, dtype=np.intp)
        position_by_code[codes] = np.arange(len(codes))
        positions = position_by_code[row_codes]
        kept = np.flatnonzero(positions > 0)
        blocks.append(
            csc_matrix(
                (np.ones(len(kept)), (kept, positions[kept] - 1)),
                shape=(n_rows, len(codes) - 1),
            )
        )
        levels = zip(*specification.decode(codes=codes), strict=True)
        labels = [":".join(map(str, level)) for level in levels]
        names += [f"C({specification.name})[T.{label}]" for label in labels[1:]]
    design = cast(csc_matrix, hstack(blocks, format="csc"))
    dependent = matrix.dependent.to_numpy().flatten()
    if output == "sparse":
        return dependent, design, tuple(names)
    return dependent, design.toarray(), tuple(names)
