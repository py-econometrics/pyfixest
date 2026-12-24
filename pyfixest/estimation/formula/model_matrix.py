from __future__ import annotations

import copy
import warnings
from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import replace
from typing import Literal, TypeAlias, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, hstack
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.errors import FormulaSyntaxError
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

ColumnKey: TypeAlias = tuple[str, str]


class ModelMatrix:
    r"""
    Filter and organize the columns of one fitted formula by input role.

    The model matrix contains the dependent variable, regressors, fixed-effect
    levels and varying-slope variables, instruments, observation weights, and
    offsets as specified by the formula and estimation options.

    Construction filters rows; later filtering goes through `without_rows()`,
    so row identity, dropped-row tracking, and cache keys stay aligned with
    the estimation sample. The retained tables are read-only: within and
    solver transforms produce separate arrays, and prediction and refits reuse
    the fitted encoding when they need the original design.

    Available as `fit.model_matrix` when retained by the fitted model (see
    [data retention](/reference-guide/model-retention.qmd)); for direct use,
    import it from `pyfixest.estimation.formula.model_matrix`. Its properties
    expose each role as a pandas DataFrame. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Parameters
    ----------
    sample : FittedSample
        The fitted formulas of one sample split with their common sample.
    formula : Formula
        The formula of this model, one of those fitted on `sample`.
    drop_singletons : bool, default True
        Whether to drop rows in singleton levels.
    drop_intercept : bool, default False
        Whether to remove the intercept column after encoding, so categorical
        regressors still omit their reference level.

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
        self,
        sample: FittedSample,
        formula: Formula,
        *,
        drop_singletons: bool = True,
        drop_intercept: bool = False,
    ) -> None:
        design = sample.columns_of(formula)
        self._drop_intercept = drop_intercept
        self._model_spec = design.state
        self._fixed_effect_specifications = design.state.fixed_effects
        # Set by the batch that hands this model matrix out.
        self._position_in_batch_by_column: Mapping[Hashable, int] | None = None

        columns_by_label: dict[str, LabeledColumn] = {}
        self._dependent_column_names = _collect(design.dependent, columns_by_label)
        self._independent_column_names = _collect(design.independent, columns_by_label)
        self._endogenous_column_names = _collect(design.endogenous, columns_by_label)
        self._instruments_column_names = _collect(design.instruments, columns_by_label)
        self._weights_column_names = _collect(design.weights, columns_by_label)
        self._offset_column_names = _collect(design.offset, columns_by_label)
        self._require_one_numeric_column(design)

        fixed_effect_columns = _collect(design.fixed_effects, columns_by_label) or []
        codes = {spec.column for spec in self._fixed_effect_specifications}
        dtypes = dict.fromkeys(codes, np.dtype(np.int32))
        dtypes |= dict.fromkeys(self._weights_column_names or [], sample.weights_dtype)
        self._data = pd.DataFrame(
            {
                label: sample.values(column.data, dtype=dtypes.get(label, np.float64))
                for label, column in columns_by_label.items()
            },
            index=sample.rows,
        )
        # Keep the names only: the columns hold the input data in memory.
        self._engine_name_by_label = {
            label: column.name for label, column in columns_by_label.items()
        }
        self._fixed_effects_column_names = [
            column for column in fixed_effect_columns if column in codes
        ] or None
        self._dropped_row_index = sample.dropped_row_index
        self._dropped_by_stage = DroppedRowCounts(
            missing=sample.n_missing, infinite=sample.n_not_finite
        )
        self._process(drop_singletons=drop_singletons)

    def _require_one_numeric_column(self, design: DesignColumns) -> None:
        """Reject models whose outcome, endogenous regressor or offset is not one number."""
        for columns, message in (
            (
                design.dependent,
                "The model must contain exactly one numeric dependent variable. "
                "The formula produced columns {labels!r}. "
                "Use one numeric dependent expression per model.",
            ),
            (
                design.endogenous,
                "The model must contain exactly one numeric endogenous regressor. "
                "The instrument block produced columns {labels!r}. "
                "Use one numeric endogenous expression.",
            ),
            (
                design.offset,
                "The offset must be numeric and evaluate to exactly one column. "
                "It produced {labels!r}. "
                "Pass a numeric column or expression such as offset='log(exposure)'.",
            ),
        ):
            if columns is None:
                continue
            if len(columns) != 1 or columns[0].is_categorical:
                labels = [column.label for column in columns]
                raise TypeError(message.format(labels=labels))

    def _process(self, drop_singletons: bool = False) -> None:
        if self._weights_column_names is not None:
            # Zero-weight rows go first, so they cannot keep a singleton level.
            is_zero_weight = (
                self._data[self._weights_column_names].to_numpy() == 0
            ).any(axis=1)
            self._drop(
                is_zero_weight,
                "with zero weight.",
                stage="zero_weight",
            )
        absorbs_intercept = any(
            specification.intercept
            for specification in self._fixed_effect_specifications
        )
        if absorbs_intercept or self._drop_intercept:
            if self._independent_column_names is not None:
                self._independent_column_names = [
                    col for col in self._independent_column_names if col != INTERCEPT
                ]
            if self._instruments_column_names is not None:
                self._instruments_column_names = [
                    col for col in self._instruments_column_names if col != INTERCEPT
                ]
        # Singleton detection only for fixed effects without slopes.
        intercept_columns = [
            specification.column
            for specification in self._fixed_effect_specifications
            if specification.intercept
        ]
        if drop_singletons and intercept_columns:
            fixed_effects = self._data.loc[:, intercept_columns]
            is_singleton = detect_singletons(fixed_effects.to_numpy())
            n_singletons = int(is_singleton.sum())
            reason = (
                'in a singleton fixed-effect level. Set fixef_rm="none" to keep it.'
                if n_singletons == 1
                else 'in singleton fixed-effect levels. Set fixef_rm="none" to keep them.'
            )
            self._drop(is_singleton, reason, stage="singleton")

    def _drop(
        self, is_dropped: NDArray[np.bool_], reason: str, *, stage: DropStageOptions
    ) -> None:
        """Drop the masked rows from `self._data` and count them under `stage`.

        `reason` completes the warning "Dropped {n} row(s) {reason}"
        """
        n_dropped = int(is_dropped.sum())
        if not n_dropped:
            return
        self._dropped_row_index = self._dropped_row_index.union(
            self._data.index[is_dropped].tolist()
        )
        counts = self._dropped_by_stage
        self._dropped_by_stage = replace(
            counts, **{stage: getattr(counts, stage) + n_dropped}
        )
        self._data = self._data.loc[~is_dropped]
        _warn_dropped(n_dropped, reason)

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

    def _stored_column_keys(self) -> tuple[ColumnKey, ...]:
        """Key every stored column by its rendered term and name.

        Models that are built from the same frame and options store a column
        under the same key, whatever role it has in each model. Its values
        can still differ between them, see `ModelMatrixBatch._add`.
        """
        return tuple(
            (self._engine_name_by_label[column], column)
            for column in self._data.columns
        )

    def _with_data(
        self,
        data: pd.DataFrame,
        *,
        position_in_batch_by_column: Mapping[Hashable, int] | None = None,
    ) -> ModelMatrix:
        """Return a shallow copy that stores `data` in place of its own columns.

        The formula metadata and the dropped-row bookkeeping stay shared with
        this object. `data` holds columns of this model matrix on its rows.
        A batch that hands the copy out passes the position of each column in
        its union, which `storage_positions` then reports.
        """
        model_matrix = copy.copy(self)
        model_matrix._data = data
        model_matrix._position_in_batch_by_column = position_in_batch_by_column
        return model_matrix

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
        if self._fixed_effects_column_names is None:
            return None
        return self._data.loc[:, self._fixed_effects_column_names].rename(
            columns={
                spec.column: spec.name for spec in self._fixed_effect_specifications
            }
        )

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
        if self._fixed_effects_column_names is None:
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
            for specification in self._fixed_effect_specifications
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
    ) -> tuple[ColumnKey, ...]:
        """Key the columns of one frame by the engine's name and pyfixest's."""
        return tuple(
            (self._engine_name_by_label[column], column)
            for column in self._column_names(role)
        )

    def storage_positions(
        self, role: Literal["dependent", "independent", "endogenous", "instruments"]
    ) -> tuple[int, ...]:
        """Say where the columns of one frame are stored.

        A model matrix that a batch hands out gives the positions of its
        columns in the union of the batch's columns; any other gives their
        positions among its own columns. Two model matrices of one batch give
        the same position only for a column with the same values, whatever
        role it has in each. A result computed from a column, such as its
        demeaned values, can therefore be shared by position. `column_keys`
        cannot show that: columns with equal keys can hold other values.
        """
        position_by_column = self._position_in_batch_by_column
        if position_by_column is None:
            position_by_column = {
                column: position for position, column in enumerate(self._data.columns)
            }
        return tuple(position_by_column[column] for column in self._column_names(role))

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
    rows = "row" if n_dropped == 1 else "rows"
    warnings.warn(f"Dropped {n_dropped} {rows} {reason}")


def _collect(
    columns: list[LabeledColumn] | None, columns_by_label: dict[str, LabeledColumn]
) -> list[str] | None:
    """Add the columns of one role to `columns_by_label` and return their labels."""
    if columns is None:
        return None
    labels = [column.label for column in columns]
    duplicated = sorted(name for name, n in Counter(labels).items() if n > 1)
    if duplicated:
        raise FormulaSyntaxError(
            f"The formula produces duplicate column names {duplicated}, so "
            "some columns would be silently dropped. Remove or rename the "
            "repeated terms."
        )
    for column in columns:
        columns_by_label.setdefault(column.label, column)
    return labels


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
    return ModelMatrix(
        sample,
        formula,
        drop_singletons=drop_singletons,
        drop_intercept=drop_intercept,
    )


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
