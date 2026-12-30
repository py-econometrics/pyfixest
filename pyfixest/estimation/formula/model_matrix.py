from __future__ import annotations

import copy
import warnings
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias, cast

import formulaic
import numpy as np
import pandas as pd
from formulaic.model_matrix import ModelMatrices
from formulaic.parser import DefaultFormulaParser
from formulaic.parser.types import Factor, Term
from numpy.typing import NDArray
from scipy.sparse import csc_matrix
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.errors import FormulaSyntaxError
from pyfixest.estimation.formula import FORMULAIC_FEATURE_FLAG, FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    flatten_model_matrix,
    get_fixed_effect_encoding,
    unwrap_model_matrix,
)
from pyfixest.estimation.formula.parse import (
    FixedEffectSpecification,
    Formula,
    render_term,
)
from pyfixest.estimation.formula.utils import _get_weights, capture_context
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts

_ModelSpecMapping: TypeAlias = Mapping[str, formulaic.ModelSpec]
_ModelMatrixRole: TypeAlias = Literal[
    "dependent",
    "independent",
    "fixed_effects",
    "fixed_effect_slopes",
    "endogenous",
    "instruments",
    "weights",
    "offset",
]
ColumnKey: TypeAlias = tuple[str, str]


@dataclass(frozen=True, kw_only=True)
class _ModelMatrixKey:
    main: str = "second_stage"
    fixed_effects: str = "fe"
    fixed_effect_slopes: str = "fe_slopes"
    instrumental_variable: str = "first_stage"
    weights: str = "weights"
    offset: str = "offset"


_ROLE_PATHS: Final[Mapping[_ModelMatrixRole, tuple[str, ...]]] = MappingProxyType(
    {
        "dependent": (_ModelMatrixKey.main, "lhs"),
        "independent": (_ModelMatrixKey.main, "rhs"),
        "fixed_effects": (_ModelMatrixKey.fixed_effects,),
        "fixed_effect_slopes": (_ModelMatrixKey.fixed_effect_slopes,),
        "endogenous": (_ModelMatrixKey.instrumental_variable, "lhs"),
        "instruments": (_ModelMatrixKey.instrumental_variable, "rhs"),
        "weights": (_ModelMatrixKey.weights,),
        "offset": (_ModelMatrixKey.offset,),
    }
)


class ModelMatrix:
    r"""
    Filter and organize the model matrix produced by Formulaic by input role.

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
    model_matrix : formulaic.model_matrix.ModelMatrices
        Formulaic matrices containing the dependent variable, regressors,
        and any fixed effects, instruments, weights, or offsets.
    drop_rows : frozenset[int]
        Row positions already removed when constructing the model matrix.
    drop_singletons : bool, default True
        Whether to drop rows in singleton levels.
    drop_intercept : bool, default False
        Whether to remove the intercept column after encoding, so categorical
        regressors still omit their reference level.
    fixed_effect_specifications : tuple[FixedEffectSpecification, ...], default ()
        Parsed fixed effects, which say whether each effect has an intercept
        and which varying slopes it has.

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
    model_spec : Mapping[str, formulaic.ModelSpec]
        The underlying formulaic model specifications keyed by role.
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
        model_matrix: ModelMatrices,
        drop_rows: frozenset[int],
        drop_singletons: bool = True,
        drop_intercept: bool = False,
        fixed_effect_specifications: tuple[FixedEffectSpecification, ...] = (),
    ) -> None:
        self._drop_intercept = drop_intercept
        self._fixed_effect_specifications = fixed_effect_specifications
        self._model_spec = cast(_ModelSpecMapping, model_matrix.model_spec)
        self._collect_columns(model_matrix)
        self._collect_data(model_matrix)
        # formulaic's `na_action="drop"` removed `drop_rows` for missing values;
        # the later stages add the rows they drop.
        self._dropped_row_index = drop_rows
        self._dropped_by_stage = DroppedRowCounts(missing=len(drop_rows))
        self._process(drop_singletons=drop_singletons)
        # A batch replaces these by the ids of its own stored columns.
        self._column_id_by_name: Mapping[Hashable, int] = {
            name: column_id for column_id, name in enumerate(self._data.columns)
        }

    @staticmethod
    def _get_columns(mm: ModelMatrices, *, role: _ModelMatrixRole) -> list[str] | None:
        """Extract a role's column names, or None if its matrix is missing."""
        path = _ROLE_PATHS[role]
        try:
            result = mm
            for k in path:
                result = result[k]
            return result.columns.tolist()
        except KeyError:
            return None

    def _collect_columns(self, model_matrix: ModelMatrices) -> None:
        self._dependent_column_names = self._get_columns(model_matrix, role="dependent")
        self._independent_column_names = self._get_columns(
            model_matrix, role="independent"
        )
        self._fixed_effects_column_names = self._get_columns(
            model_matrix, role="fixed_effects"
        )
        specification_by_levels = {
            specification.levels: specification
            for specification in self._fixed_effect_specifications
        }
        self._fixed_effect_specification_by_column = {
            column: specification_by_levels[
                get_fixed_effect_encoding(
                    transform_state=self._model_spec[
                        _ModelMatrixKey.fixed_effects
                    ].transform_state,
                    column=column,
                ).term
            ]
            for column in self._fixed_effects_column_names or []
        }
        self._slope_column_by_term = self._collect_slope_columns(model_matrix)
        self._endogenous_column_names = self._get_columns(
            model_matrix, role="endogenous"
        )
        self._instruments_column_names = self._get_columns(
            model_matrix, role="instruments"
        )
        self._weights_column_names = self._get_columns(model_matrix, role="weights")
        self._offset_column_names = self._get_columns(model_matrix, role="offset")

    @staticmethod
    def _collect_slope_columns(model_matrix: ModelMatrices) -> dict[Term, str]:
        """Map each varying-slope term to its single numeric column."""
        try:
            slopes = model_matrix[_ModelMatrixKey.fixed_effect_slopes]
        except KeyError:
            return {}
        slope_spec = slopes.model_spec
        column_by_term: dict[Term, str] = {}
        for term, _, columns in slope_spec.structure:
            is_categorical = any(
                str(factor) in slope_spec.factor_contrasts for factor in term.factors
            )
            if is_categorical or len(columns) != 1:
                raise FormulaSyntaxError(
                    f"Varying slope `{term}` must evaluate to one numeric column. "
                    "Convert categorical slopes to a numeric column before "
                    "estimation."
                )
            column_by_term[term] = columns[0]
        return column_by_term

    def _collect_data(self, model_matrix: ModelMatrices) -> None:
        datas = flatten_model_matrix(model_matrix)
        for data in datas:
            # formulaic keeps only the last of several equally named columns.
            counts = Counter(data.model_spec.column_names)
            duplicated = sorted(name for name, count in counts.items() if count > 1)
            if duplicated:
                raise FormulaSyntaxError(
                    f"The formula produces duplicate column names {duplicated}, so "
                    "some columns would be silently dropped. Remove or rename the "
                    "repeated terms."
                )
        if not all(datas[0].index.identical(other.index) for other in datas[1:]):
            raise ValueError("All design matrix data must have the same index.")
        data = pd.concat(datas, ignore_index=False, axis=1)
        self._data = data.loc[:, ~data.columns.duplicated()]

    def _process(self, drop_singletons: bool = False) -> None:
        if self.model_spec[_ModelMatrixKey.main].lhs.factor_contrasts:
            terms = list(self.model_spec[_ModelMatrixKey.main].lhs.factor_contrasts)
            raise TypeError(
                f"The dependent variable must be numeric; got categorical terms {terms!r}. "
                "Use one numeric column or a transform that produces one."
            )
        elif (
            self._dependent_column_names is None
            or len(self._dependent_column_names) != 1
        ):
            raise TypeError(
                "The model must contain exactly one dependent variable. "
                f"The formula produced columns {self._dependent_column_names!r}. "
                "Use one numeric dependent expression per model."
            )

        if self._endogenous_column_names is not None:
            if self.model_spec[
                _ModelMatrixKey.instrumental_variable
            ].lhs.factor_contrasts:
                terms = list(
                    self.model_spec[
                        _ModelMatrixKey.instrumental_variable
                    ].lhs.factor_contrasts
                )
                raise TypeError(
                    f"The endogenous regressor must be numeric; got categorical terms {terms!r}. "
                    "Use one numeric regressor in the instrument block."
                )
            elif len(self._endogenous_column_names) != 1:
                raise TypeError(
                    "The model must contain exactly one endogenous regressor. "
                    f"The instrument block produced columns {self._endogenous_column_names!r}. "
                    "Use one numeric endogenous expression."
                )

        # integer and boolean columns are finite by construction
        maybe_infinite = self._data.select_dtypes(exclude=["integer", "bool"])
        is_finite_row = cast(
            "NDArray[np.bool_]", np.isfinite(maybe_infinite.to_numpy()).all(axis=1)
        )
        self._drop(
            ~is_finite_row,
            "with an infinite value.",
            stage="infinite",
        )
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
        if self._fixed_effects_column_names is not None:
            self._data[self._fixed_effects_column_names] = self._data[
                self._fixed_effects_column_names
            ].astype("int32")

        if self._offset_column_names is not None:
            if self.model_spec[_ModelMatrixKey.offset].factor_contrasts:
                terms = list(self.model_spec[_ModelMatrixKey.offset].factor_contrasts)
                raise TypeError(
                    f"The offset must be numeric; got categorical terms {terms!r}. "
                    "Pass a numeric column or expression such as offset='log(exposure)'."
                )
            elif len(self._offset_column_names) != 1:
                raise ValueError(
                    "The offset must evaluate to exactly one column. "
                    f"It produced {self._offset_column_names!r}. "
                    "Pass a column name or a single numeric expression to offset."
                )

        absorbs_intercept = any(
            specification.intercept
            for specification in self._fixed_effect_specification_by_column.values()
        )
        if absorbs_intercept or self._drop_intercept:
            if self._independent_column_names is not None:
                self._independent_column_names = [
                    col for col in self._independent_column_names if col != "Intercept"
                ]
            if self._instruments_column_names is not None:
                self._instruments_column_names = [
                    col for col in self._instruments_column_names if col != "Intercept"
                ]
        # Singleton detection only for fixed effects without slopes.
        intercept_columns = [
            column
            for column, specification in self._fixed_effect_specification_by_column.items()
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
        rows = "row" if n_dropped == 1 else "rows"
        warnings.warn(f"Dropped {n_dropped} {rows} {reason}")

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

    def _with_data(
        self, data: pd.DataFrame, *, column_id_by_name: Mapping[Hashable, int]
    ) -> ModelMatrix:
        """Return a shallow copy that stores `data` in place of its own columns.

        The formula metadata and the dropped-row bookkeeping stay shared with
        this object. `data` holds columns of this model matrix on its rows, and
        `column_id_by_name` holds the ids of these columns in a batch.
        """
        model_matrix = copy.copy(self)
        model_matrix._data = data
        model_matrix._column_id_by_name = column_id_by_name
        return model_matrix

    def _as_first_stage(self) -> ModelMatrix:
        """Return the model matrix of the first stage of this IV model.

        No term is evaluated again. The endogenous regressor becomes the dependent
        variable, and the instrument matrix the design matrix. Fixed effects,
        varying slopes and weights stay as they are. The rows are the estimation
        sample, numbered from zero, so none of them counts as dropped.
        """
        # reset_index would copy the values under pandas 2.
        data = self._data.copy(deep=False)
        data.index = pd.RangeIndex(len(data))
        first_stage = self._with_data(data, column_id_by_name=self._column_id_by_name)
        first_stage._dependent_column_names = self._endogenous_column_names
        first_stage._independent_column_names = self._instruments_column_names
        first_stage._endogenous_column_names = None
        first_stage._instruments_column_names = None
        first_stage._dropped_row_index = frozenset()
        first_stage._dropped_by_stage = DroppedRowCounts()
        first_stage._model_spec = _first_stage_model_spec(self._model_spec)
        return first_stage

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
                column: specification.name
                for column, specification in self._fixed_effect_specification_by_column.items()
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
        return tuple(
            self._fixed_effect_specification_by_column[column]
            for column in self._fixed_effects_column_names or []
        )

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
        effects = []
        for column in self._fixed_effects_column_names:
            specification = self._fixed_effect_specification_by_column[column]
            effects.append(
                Effect(
                    levels=np.ascontiguousarray(self._data[column], dtype=np.uint32),
                    intercept=specification.intercept,
                    slopes=[
                        np.ascontiguousarray(
                            self._data[self._slope_column_by_term[slope]],
                            dtype=np.float64,
                        )
                        for slope in specification.slopes
                    ],
                )
            )
        return effects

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
        """Key the columns of one frame by their rendered term and name.

        Distinct terms can encode columns with equal names, e.g. ``i(f3, X2)``
        and ``i(f3, np.exp(X2 / 5))``. Columns with equal keys can still hold
        other values in another model, see `_column_ids`.
        """
        columns = {
            "dependent": self._dependent_column_names,
            "independent": self._independent_column_names,
            "endogenous": self._endogenous_column_names,
            "instruments": self._instruments_column_names,
        }[role]
        if columns is None:
            return ()
        stage, side = _ROLE_PATHS[role]
        term_by_column: dict[str, str] = {}
        for term, _, encoded_columns in self._model_spec[stage][side].structure:
            for column in encoded_columns:
                term_by_column[column] = render_term(term)
        return tuple((term_by_column[column], column) for column in columns)

    def _column_ids(self, names: Iterable[Hashable]) -> tuple[int, ...]:
        """Return the ids of the named columns in the batch.

        Two models of a batch have a column with the same id only if its values
        are equal, so results computed from it can be shared.
        """
        return tuple(self._column_id_by_name[name] for name in names)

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
    def model_spec(self) -> _ModelSpecMapping:
        """
        Get the underlying formulaic model specification.

        Returns
        -------
        Mapping[str, formulaic.ModelSpec]
            Formulaic specifications keyed by model-matrix role.
        """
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
    ensure_full_rank: bool = True,
    context: int | Mapping[str, Any] | None = None,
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
        Formulaic expression that evaluates to one numeric offset column. The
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
        If `True`, Formulaic selects contrast coding that avoids structural
        redundancy, such as a complete set of category indicators plus an
        intercept. It does not check empirical numerical rank: duplicate numeric
        regressors or regressors absorbed by fixed effects can remain collinear.
        Estimators perform their own numerical collinearity checks later.
    context : int, Mapping[str, Any], or None, default=None
        Additional context variables for formulaic during model matrix creation.
        `None` uses the data and pyfixest's own transforms only, and does not
        read the caller's locals. An integer is a stack frame depth. A mapping
        supplies names directly, such as custom transformations.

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
    # reset_index would copy the values under pandas 2.
    data = data.copy(deep=False)
    data.index = pd.RangeIndex(len(data))
    n_observations: Final[int] = data.shape[0]
    formula_formulaic = _get_formulaic_formula(
        formula=formula, data=data, weights=weights, offset=offset
    )
    captured_context = {} if context is None else capture_context(context)
    evaluation_context = FORMULAIC_TRANSFORMS | {**captured_context}
    model_matrix = formula_formulaic.get_model_matrix(
        data=data,
        ensure_full_rank=ensure_full_rank,
        na_action="drop",
        output="pandas",
        context=evaluation_context,
    )
    drop_rows = _dropped_rows(
        kept=model_matrix[_ModelMatrixKey.main]["lhs"].index,
        n_observations=n_observations,
    )
    return ModelMatrix(
        model_matrix,
        drop_rows=drop_rows,
        drop_singletons=drop_singletons,
        drop_intercept=drop_intercept,
        fixed_effect_specifications=formula.fixed_effect_specifications,
    )


def create_design_with_fixed_effects_as_regressors(
    formula: str,
    data: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    output: Literal["numpy", "sparse"],
) -> tuple[np.ndarray, np.ndarray | csc_matrix, tuple[str, ...]]:
    """Build a design matrix with the fixed effects of `formula` as `C()` terms.

    Parameters
    ----------
    formula : str
        A formula with fixed effects, as in `"Y ~ X1 | f1 + f2"`.
    data : pd.DataFrame
        The estimation sample.
    context : Mapping[str, Any]
        The context the fit stores.
    output : {"numpy", "sparse"}
        Whether the design matrix is a NumPy array or a sparse matrix.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | csc_matrix, tuple[str, ...]]
        The dependent variable, the design matrix and its column names.
    """
    regressors, fixed_effects = formula.split("|")
    categorical = "+".join(f"C({term})" for term in fixed_effects.split("+"))
    dependent, design_matrix = formulaic.Formula(
        f"{regressors} + {categorical}"
    ).get_model_matrix(data, output=output, context=FORMULAIC_TRANSFORMS | {**context})
    column_names = design_matrix.model_spec.column_names
    if output == "sparse":
        return dependent.toarray().flatten(), csc_matrix(design_matrix), column_names
    return dependent.flatten(), unwrap_model_matrix(design_matrix), column_names


def _dropped_rows(kept: pd.Index, n_observations: int) -> frozenset[int]:
    """Row labels in `range(n_observations)` that `kept` does not contain.

    `create_model_matrix` resets the data index beforehand, so row labels and
    row positions coincide and the complement can be taken with a mask.
    """
    is_kept = np.zeros(n_observations, dtype=bool)
    is_kept[kept.to_numpy()] = True
    return frozenset(np.flatnonzero(~is_kept).tolist())


def _first_stage_model_spec(model_spec: _ModelSpecMapping) -> _ModelSpecMapping:
    """Return the model specification of the first stage of an IV model.

    Formulaic stores how it encoded a factor, such as the levels of a categorical,
    only in the part of the formula that it evaluates first. An instrument `C(g)`
    can therefore have its levels in the main equation. They are copied, because
    predictions of the first stage need them.
    """
    main = model_spec[_ModelMatrixKey.main]
    instrumental_variable = model_spec[_ModelMatrixKey.instrumental_variable]
    shared = {
        key: model_spec[key]
        for key in (
            _ModelMatrixKey.fixed_effects,
            _ModelMatrixKey.fixed_effect_slopes,
            _ModelMatrixKey.weights,
        )
        if key in model_spec
    }
    encoder_state: dict[str, Any] = {}
    for part in (
        main.lhs,
        main.rhs,
        instrumental_variable.lhs,
        instrumental_variable.rhs,
        *shared.values(),
    ):
        encoder_state |= part.encoder_state

    def with_encoder_state(part: formulaic.ModelSpec) -> formulaic.ModelSpec:
        factors = {factor.expr for factor in part.factors}
        return part.update(
            encoder_state={
                factor: state
                for factor, state in encoder_state.items()
                if factor in factors
            }
        )

    return cast(
        _ModelSpecMapping,
        formulaic.ModelSpecs(
            **{
                _ModelMatrixKey.main: formulaic.ModelSpecs(
                    lhs=with_encoder_state(instrumental_variable.lhs),
                    rhs=with_encoder_state(instrumental_variable.rhs),
                ),
                **shared,
            }
        ),
    )


def _get_formulaic_formula(
    formula: Formula,
    data: pd.DataFrame,
    weights: str | None = None,
    offset: str | None = None,
) -> formulaic.Formula:
    formula_kwargs: dict[str, formulaic.Formula] = {
        _ModelMatrixKey.main: formula.second_stage
    }
    if formula.is_fixed_effects:
        formula_kwargs.update(
            {_ModelMatrixKey.fixed_effects: formula.formulaic_fixed_effects}
        )
    if formula.has_varying_slopes:
        formula_kwargs[_ModelMatrixKey.fixed_effect_slopes] = (
            formula.fixed_effect_slopes
        )
    if formula.is_instrumental_variable:
        formula_kwargs.update(
            {
                _ModelMatrixKey.instrumental_variable: formula.as_first_stage().second_stage
            }
        )
    if weights is not None:
        data[weights] = _get_weights(data, weights)
        formula_kwargs[_ModelMatrixKey.weights] = formulaic.formula.SimpleFormula(
            [Term([Factor(weights, eval_method=Factor.EvalMethod.LOOKUP)])]
        )
    if offset is not None:
        # Offsets accept expressions as well as column names. Parse this user
        # input once; the model's already-parsed stages stay intact.
        formula_kwargs[_ModelMatrixKey.offset] = formulaic.Formula(
            offset,
            _parser=DefaultFormulaParser(
                feature_flags=FORMULAIC_FEATURE_FLAG, include_intercept=False
            ),
        )
    return formulaic.Formula(formula_kwargs)
