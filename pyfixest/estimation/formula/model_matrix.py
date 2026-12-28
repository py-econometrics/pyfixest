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
from pyfixest.estimation.formula.structured_design import (
    finite_rows,
    structured_design,
)
from pyfixest.estimation.formula.utils import _get_weights, capture_context
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts
from pyfixest.estimation.internals.structured_matrix import StructuredMatrix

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
    design : XtX.Design, optional
        The regressors as factor codes. The rows of `model_matrix` must be rows of
        this design, and its regressors are ignored. `independent` builds the
        dense regressors when it is first read.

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
        design: Any | None = None,
    ) -> None:
        self._design = design
        self._drop_intercept = drop_intercept
        self._fixed_effect_specifications = fixed_effect_specifications
        self._model_spec = cast(_ModelSpecMapping, model_matrix.model_spec)
        self._collect_columns(model_matrix)
        self._collect_data(model_matrix)
        if design is not None:
            self._use_design(design)
        # formulaic's `na_action="drop"` removed `drop_rows` for missing values;
        # the later stages add the rows they drop.
        self._dropped_row_index = drop_rows
        self._dropped_by_stage = DroppedRowCounts(missing=len(drop_rows))
        self._process(drop_singletons=drop_singletons)
        # A batch replaces these by the positions in its own stored columns.
        self._storage_position_by_name: Mapping[Hashable, int] = {
            name: position for position, name in enumerate(self._data.columns)
        }

    def _use_design(self, design: Any) -> None:
        """Take the regressors from `design`, for the rows that both keep."""
        self._data = self._data.loc[self._data.index.isin(design.index)]
        if len(self._data) < len(design):
            design = design[pd.Index(design.index).get_indexer(self._data.index)]
        self._design = design
        self._independent_column_names = list(design.columns)
        main = _ModelMatrixKey.main
        specs = cast(Any, self._model_spec)
        self._model_spec = specs._update(
            **{main: specs[main]._update(rhs=design.model_spec)}
        )

    def _build_dense_design(self) -> None:
        """Replace the factor codes by the dense regressors."""
        if self._design is not None:
            dense = pd.DataFrame(self._design.to_formulaic("pandas").__wrapped__)
            new = ~dense.columns.isin(self._data.columns)
            self._data = pd.concat([self._data, dense.loc[:, new]], axis=1)
            self._design = None

    def __copy__(self) -> ModelMatrix:
        """Share the factor codes with a shallow copy."""
        model_matrix = object.__new__(type(self))
        model_matrix.__dict__.update(self.__dict__)
        return model_matrix

    def __getstate__(self) -> dict[str, Any]:
        """Deep copy and pickle the dense regressors, which do not need XtX."""
        self._build_dense_design()
        return self.__dict__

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
        if self._design is not None:
            is_finite_row = is_finite_row & finite_rows(self._design)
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
        if self._design is not None:
            self._design = self._design[~is_dropped]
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
        if self._design is not None:
            filtered._design = self._design[~self._data.index.isin(rows)]
        filtered._dropped_row_index = self._dropped_row_index.union(rows)
        n_dropped = len(self._data) - len(filtered._data)
        counts = self._dropped_by_stage
        filtered._dropped_by_stage = replace(
            counts, **{stage: getattr(counts, stage) + n_dropped}
        )
        return filtered

    def _with_data(
        self, data: pd.DataFrame, *, storage_position_by_name: Mapping[Hashable, int]
    ) -> ModelMatrix:
        """Return a shallow copy that stores `data` in place of its own columns.

        The formula metadata and the dropped-row bookkeeping stay shared with
        this object. `data` holds columns of this model matrix on its rows, and
        `storage_position_by_name` says where a batch stores each column.
        """
        model_matrix = copy.copy(self)
        model_matrix._data = data
        model_matrix._storage_position_by_name = storage_position_by_name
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
        self._build_dense_design()
        return self._data.loc[:, self._independent_column_names or []]

    @property
    def regressor_names(self) -> list[str]:
        """Column names of `independent`, without building it."""
        return list(self._independent_column_names or [])

    @property
    def regressors(self) -> NDArray[np.float64] | StructuredMatrix:
        """The values of `independent`, as factor codes if they are available."""
        if self._design is None:
            return self.independent.to_numpy(dtype=np.float64)
        matrix = StructuredMatrix(self._design)
        names = self.regressor_names
        if len(names) == matrix.shape[1]:
            return matrix
        return matrix.without_columns(~np.isin(self._design.columns, names))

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
        other values in another model, see `_storage_positions`.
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

    def _storage_positions(self, names: Iterable[Hashable]) -> tuple[int, ...]:
        """Return the positions at which the batch stores the named columns.

        Two models of a batch have a column at the same position only if its
        values are equal, so results computed from it can be shared.
        """
        return tuple(self._storage_position_by_name[name] for name in names)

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
    defer_design: bool = False,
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
    defer_design : bool, default=False
        If `True`, keep the regressors of a large design with categorical factors
        as factor codes until `independent` is read. This needs the optional
        package XtX, and a formula without fixed effects or instruments.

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
    data = data.reset_index(drop=True)
    n_observations: Final[int] = data.shape[0]
    formula_formulaic = _get_formulaic_formula(
        formula=formula, data=data, weights=weights, offset=offset
    )
    captured_context = {} if context is None else capture_context(context)
    evaluation_context = FORMULAIC_TRANSFORMS | {**captured_context}
    design = None
    if (
        defer_design
        and ensure_full_rank
        and not (formula.is_fixed_effects or formula.is_instrumental_variable)
    ):
        design = structured_design(
            formula.second_stage.rhs, data, context=evaluation_context
        )
    if design is not None:
        main = formulaic.Formula(lhs=formula.second_stage.lhs, rhs=["1"])
        formula_formulaic = formula_formulaic._update(**{_ModelMatrixKey.main: main})
    model_matrix = formula_formulaic.get_model_matrix(
        data=data,
        ensure_full_rank=ensure_full_rank,
        na_action="drop",
        output="pandas",
        context=evaluation_context,
    )
    kept = model_matrix[_ModelMatrixKey.main]["lhs"].index
    if design is not None:
        kept = kept[kept.isin(design.index)]
    drop_rows = _dropped_rows(
        kept=kept,
        n_observations=n_observations,
    )
    return ModelMatrix(
        model_matrix,
        drop_rows=drop_rows,
        drop_singletons=drop_singletons,
        drop_intercept=drop_intercept,
        fixed_effect_specifications=formula.fixed_effect_specifications,
        design=design,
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
