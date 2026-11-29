"""Estimator inputs materialized by the `formula` engine.

One native fit materializes the whole model. The IV block is a child formula
whose dependent role holds the endogenous regressor and whose independent
role holds the instruments. Column provenance, not column labels, identifies
intercepts, categorical encodings, and bare input columns.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal

import formula as engine
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from numpy.typing import NDArray
from within import Effect

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.errors import FormulaSyntaxError, IVIdentificationError
from pyfixest.estimation.formula.parse import (
    Formula,
    mentioned_names,
    split_top_level,
)
from pyfixest.estimation.internals.literals import DropStageOptions
from pyfixest.estimation.internals.model_state import DroppedRowCounts

Role = engine.Role
INTERCEPT = "Intercept"


def to_polars(data: pd.DataFrame, *sources: str) -> pl.DataFrame:
    """Hand the columns that the formulas mention to the engine.

    Other columns are neither converted nor required to be convertible.
    """
    names = set().union(*(mentioned_names(source) for source in sources))
    return pl.DataFrame(
        [pl.from_pandas(data[name]) for name in data.columns if name in names]
    )


# A row is valid if no column holds a null or a non-finite value. The engine
# leaves a null where an input is missing or a level is unseen, and keeps
# every row. One expression checks all columns in parallel.
_IS_VALID = pl.all_horizontal(pl.all().is_not_null(), cs.float().is_finite())
_ROW = "__pyfixest_row__"


def _valid_rows(frame: pl.DataFrame) -> NDArray[np.bool_]:
    """Mark the rows without a null or a non-finite value."""
    if not frame.width:
        return np.ones(frame.height, dtype=bool)
    return frame.select(_IS_VALID).to_series().to_numpy()


def _to_pandas(frame: pl.DataFrame) -> pd.DataFrame:
    """Return engine columns as floats, with nulls as NaN."""
    return frame.cast(pl.Float64).to_pandas()


def _columns(fit: engine.FittedFormula, role: engine.Role) -> list:
    """Return the columns of one role, which is absent when it has no terms."""
    try:
        return fit.columns(role)
    except KeyError:
        return []


def _children(fit: engine.FittedFormula) -> list[engine.FittedFormula]:
    """Return the bracketed child formulas among the regressors."""
    try:
        children = fit.children(Role.Independent)
    except KeyError:
        return []
    return [children[position] for position in range(len(children))]


def _is_intercept(column: engine.FormulaColumn) -> bool:
    return not column.term


def _is_categorical(column: engine.FormulaColumn) -> bool:
    """Whether a `C()` encoding, written or implied by the dtype, built the column."""
    return any(
        contribution.factor.call is not None and contribution.factor.call.name == "C"
        for contribution in column.contributions
    )


def _is_bare(column: engine.FormulaColumn) -> bool:
    """Whether the column passes one input column through unchanged."""
    contributions = column.contributions
    return (
        len(contributions) == 1
        and contributions[0].factor.column is not None
        and contributions[0].key is None
    )


def _input_names(factor: engine.Factor) -> set[str]:
    """Name the input columns a factor reads, through nested transforms."""
    if factor.column is not None:
        return {factor.column}
    if factor.call is None:
        return set()
    return set().union(*(_input_names(item) for item in factor.call.inputs))


@dataclass(frozen=True)
class FixedEffectSpecification:
    """One absorbed term and the levels its group codes stand for.

    Attributes
    ----------
    name : str
        The term as the engine spells it, e.g. `f1`, `f1:f2`, `f1[x]`.
    column : str
        Name of the engine's group-code column.
    intercept : bool
        Whether every level has its own intercept.
    slopes : tuple[str, ...]
        Names of the engine's loading columns, one per varying slope.
    encoding : formula.FixedEffectEncoding
        The engine's fitted mapping between group codes and grouping values.
    """

    name: str
    column: str
    intercept: bool
    slopes: tuple[str, ...]
    encoding: engine.FixedEffectEncoding = field(repr=False, compare=False)

    @cached_property
    def levels(self) -> pd.DataFrame:
        """Original grouping values, one column per variable, indexed by group code.

        Built on first use: only `fixef()` and prediction decode group codes.
        """
        levels = self.encoding.levels.to_pandas()
        levels.index = self.encoding.codes.to_series().to_numpy()
        return levels

    @property
    def n_codes(self) -> int:
        """Size of a coefficient vector indexed by group code."""
        return int(self.levels.index.max()) + 1 if len(self.levels) else 0

    def decode(self, *, codes: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return the original grouping values of the requested codes."""
        return tuple(
            self.levels.loc[codes, column].to_numpy() for column in self.levels
        )


@dataclass(frozen=True)
class FittedDesign:
    """Fitted formula state that replays the design on new data.

    Attributes
    ----------
    main : formula.FittedFormula
        The fitted model formula, including its IV child.
    offset : formula.FittedFormula or None
        The fitted one-sided offset formula of a GLM.
    fixed_effects : tuple[FixedEffectSpecification, ...]
        The absorbed terms in formula order.
    """

    main: engine.FittedFormula
    offset: engine.FittedFormula | None = None
    fixed_effects: tuple[FixedEffectSpecification, ...] = ()
    _predictor_roles: tuple[engine.Role, ...] = field(default=(), repr=False)

    def __deepcopy__(self, memo):
        """Share the read-only fitted state; the engine's fits are immutable."""
        return self

    @property
    def offset_column(self) -> str:
        """Name of the evaluated offset column."""
        assert self.offset is not None
        return _columns(self.offset, Role.Independent)[0].data.name

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Materialize regressors, group codes, and offset for new rows.

        The result has one row per input row on the input index. A row with a
        missing input, an unseen category, or an unseen fixed-effect level is
        NaN in every column.
        """
        sources = [self.main.formula]
        if self.offset is not None:
            sources.append(self.offset.formula)
        native = to_polars(data, *sources)
        frames: list[pl.DataFrame] = []
        if self._predictor_roles:
            predictors = self.main.select(list(self._predictor_roles)).transform(native)
            frames.append(predictors.frame())
            for child in _children(predictors):
                frames.append(child.select(Role.Dependent).frame())
        if self.offset is not None:
            frames.append(self.offset.transform(native).frame())
        columns = {
            column.name: column for frame in frames for column in frame.get_columns()
        }
        frame = pl.DataFrame(list(columns.values()))
        result = _to_pandas(frame).rename(columns=_intercept_renames(self.main))
        result.index = data.index
        result.loc[~_valid_rows(frame)] = np.nan
        return result

    def requires_refit_after_permutation(self, variable: str) -> bool:
        """Whether permuting `variable` changes more than its own regressor column.

        The fast randomization-inference solver replaces only a bare regressor
        of the main equation. Any other column built from the variable, such
        as an interaction, a transform, the response, a fixed effect, or an IV
        stage, must be rebuilt by refitting.
        """
        fits = [self.main, *_children(self.main)]
        for fit in fits:
            for role in (Role.Dependent, Role.Independent, Role.FixedEffect):
                for column in _columns(fit, role):
                    reads = set().union(
                        *(_input_names(c.factor) for c in column.contributions)
                    )
                    is_own_regressor = (
                        fit is self.main
                        and role == Role.Independent
                        and _is_bare(column)
                    )
                    if variable in reads and not is_own_regressor:
                        return True
        return False


def fit_formulas(
    formulas: Sequence[Formula], data: pd.DataFrame
) -> dict[Formula, engine.FittedFormula]:
    """Materialize several models on the same rows in one engine pass.

    The engine builds each distinct term once and shares its columns across
    the models that use it.
    """
    sources = [formula.source for formula in formulas]
    fits = engine.parse(sources).fit(to_polars(data, *sources))
    if len(fits) != len(formulas):
        raise ValueError("The formulas of one estimation must be distinct.")
    return {formula: fits[position] for position, formula in enumerate(formulas)}


def _intercept_renames(fit: engine.FittedFormula) -> dict[str, str]:
    """Label the engine's intercept column as pyfixest's `Intercept`."""
    return {
        column.data.name: INTERCEPT
        for column in _columns(fit, Role.Independent)
        if _is_intercept(column)
    }


class ModelMatrix:
    """
    Estimator inputs of one model, materialized by the `formula` engine.

    Obtain this component from `fit.model_matrix`. Its properties expose the
    model frames as Polars DataFrames on the rows of the estimation sample;
    `rows` gives their positions in the input data and `to_pandas()` returns a
    frame as pandas on those positions.
    See the [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Parameters
    ----------
    formula : Formula
        One expanded model specification.
    data : pd.DataFrame
        The input data. Rows are identified by position.
    weights : str or None
        Name of the column of non-negative observation weights.
    offset : str or None
        One-sided formula that evaluates to one numeric offset column.
    drop_singletons : bool
        Whether to remove singleton fixed-effect groups.
    drop_intercept : bool
        Whether to remove the intercept.
    fitted : formula.FittedFormula or None
        The formula as already fitted on `data` by `fit_formulas`, which
        materializes all models of a multiple estimation in one pass. Without
        it the formula is fitted here.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.model_matrix.dependent.head()
    ```

    Estimator-level row filters such as GLM separation call `without_rows`,
    which returns a filtered copy instead of mutating the instance.
    """

    def __init__(
        self,
        *,
        formula: Formula,
        data: pd.DataFrame,
        weights: str | None = None,
        offset: str | None = None,
        drop_singletons: bool = False,
        drop_intercept: bool = False,
        fitted: engine.FittedFormula | None = None,
    ) -> None:
        main = fit_formulas([formula], data)[formula] if fitted is None else fitted
        series: dict[str, pl.Series] = {}

        def collect(columns: list) -> list[str]:
            names = []
            for column in columns:
                name = INTERCEPT if _is_intercept(column) else column.data.name
                series.setdefault(name, column.data.alias(name))
                names.append(name)
            return names

        dependent = _columns(main, Role.Dependent)
        _require_one_numeric(dependent, "dependent")
        self._dependent = collect(dependent)
        regressors = _columns(main, Role.Independent)
        exogenous = collect(regressors)
        self._independent = exogenous
        self._endogenous: list[str] | None = None
        self._instruments: list[str] | None = None

        children = _children(main)
        if len(children) > 1:
            raise FormulaSyntaxError(
                "Only one instrumental-variable block is supported."
            )
        if children:
            child = children[0]
            if child.fixed_effects or _children(child):
                raise FormulaSyntaxError(
                    "Fixed effects and nested blocks inside the IV block are not "
                    "supported; add fixed effects to the main formula."
                )
            endogenous = _columns(child, Role.Dependent)
            _require_one_numeric(endogenous, "endogenous")
            self._endogenous = collect(endogenous)
            # The main formula sets the intercept of both stages.
            excluded = collect(
                [c for c in _columns(child, Role.Independent) if not _is_intercept(c)]
            )
            included = [name for name in exogenous if name not in self._endogenous]
            if not set(excluded) - set(included):
                raise IVIdentificationError(
                    "The instruments add no explanatory power: all instruments "
                    "are covariates."
                )
            self._independent = list(dict.fromkeys(exogenous + self._endogenous))
            self._instruments = list(dict.fromkeys(included + excluded))
        if drop_intercept:
            self._independent = [n for n in self._independent if n != INTERCEPT]
            if self._instruments is not None:
                self._instruments = [n for n in self._instruments if n != INTERCEPT]

        self._categorical = frozenset(
            column.data.name for column in regressors if _is_categorical(column)
        )

        specifications = []
        for name in split_top_level(formula.fixed_effects_key or "", "+"):
            if not name:
                continue
            effect = main.fixed_effect(name)
            loadings = effect.loadings.get_columns()
            for column in (effect.codes, *loadings):
                series[column.name] = column
            specifications.append(
                FixedEffectSpecification(
                    name=name,
                    column=effect.codes.name,
                    intercept=effect.intercept,
                    slopes=tuple(column.name for column in loadings),
                    encoding=effect.encoding,
                )
            )
        self._fixed_effect_specifications = tuple(specifications)

        fitted_offset = None
        self._offset: list[str] | None = None
        if offset is not None:
            fitted_offset = engine.parse(f"{offset} - 1").fit(to_polars(data, offset))[
                0
            ]
            columns = _columns(fitted_offset, Role.Independent)
            if len(columns) != 1 or _is_categorical(columns[0]):
                raise ValueError("The offset must evaluate to one numeric column.")
            self._offset = collect(columns)
        self._weights: list[str] | None = None
        if weights is not None:
            values = _get_weights(data, weights)
            series[weights] = pl.Series(weights, values.to_numpy(dtype=float))
            self._weights = [weights]

        self._model_spec = FittedDesign(
            main=main,
            offset=fitted_offset,
            fixed_effects=self._fixed_effect_specifications,
            _predictor_roles=tuple(
                role
                for role, present in (
                    (Role.Independent, bool(regressors)),
                    (Role.FixedEffect, bool(specifications)),
                )
                if present
            ),
        )
        # One query keeps the valid rows, numbers them by their position in
        # the input data, and casts to what the estimators read: float designs
        # and signed group codes.
        codes = [spec.column for spec in specifications]
        frame = pl.DataFrame(list(series.values()))
        self._data = (
            frame.lazy()
            .with_row_index(_ROW)
            .filter(_IS_VALID)
            .with_columns(
                pl.exclude([_ROW, *codes]).cast(pl.Float64),
                pl.col(codes).cast(pl.Int32),
            )
            .collect()
        )
        self._rows = self._data.drop_in_place(_ROW).to_numpy().astype(np.intp)
        is_dropped = np.ones(frame.height, dtype=bool)
        is_dropped[self._rows] = False
        self._dropped_row_index = frozenset(np.flatnonzero(is_dropped).tolist())
        self._dropped_by_stage = DroppedRowCounts(missing=int(is_dropped.sum()))
        self._frames: dict[str, pl.DataFrame | None] = {}
        self._process(drop_singletons=drop_singletons)

    def _process(self, drop_singletons: bool) -> None:
        if self._weights is not None:
            # fixest drops zero-weight rows before removing singletons
            is_zero_weight = (self._data[self._weights[0]] == 0).to_numpy()
            self._drop(is_zero_weight, "rows with zero weight", stage="zero_weight")
        # Singleton detection only for fixed effects with group intercepts.
        intercepts = [
            spec.column for spec in self._fixed_effect_specifications if spec.intercept
        ]
        if drop_singletons and intercepts:
            self._drop(
                detect_singletons(self._data[intercepts].to_numpy()),
                "singleton fixed effect(s)",
                stage="singleton",
            )

    def _drop(
        self, is_dropped: NDArray[np.bool_], reason: str, *, stage: DropStageOptions
    ) -> None:
        """Drop the masked rows and count them under `stage`.

        `reason` completes the warning "{n} {reason} dropped from the model."
        """
        n_dropped = int(is_dropped.sum())
        if not n_dropped:
            return
        self._dropped_row_index = self._dropped_row_index.union(
            self._rows[is_dropped].tolist()
        )
        counts = self._dropped_by_stage
        self._dropped_by_stage = replace(
            counts, **{stage: getattr(counts, stage) + n_dropped}
        )
        self._data = self._data.filter(~is_dropped)
        self._rows = self._rows[~is_dropped]
        self._frames = {}
        warnings.warn(f"{n_dropped} {reason} dropped from the model.")

    def without_rows(self, rows: list[int], *, stage: DropStageOptions) -> ModelMatrix:
        """Return a shallow copy without `rows`, counted under `stage`.

        An empty `rows` sequence returns this instance unchanged.
        """
        if not rows:
            return self
        is_dropped = np.isin(self._rows, rows)
        filtered = copy.copy(self)
        filtered._data = self._data.filter(~is_dropped)
        filtered._rows = self._rows[~is_dropped]
        filtered._frames = {}
        filtered._dropped_row_index = self._dropped_row_index.union(rows)
        counts = self._dropped_by_stage
        filtered._dropped_by_stage = replace(
            counts, **{stage: getattr(counts, stage) + int(is_dropped.sum())}
        )
        return filtered

    def _frame(self, role: str) -> pl.DataFrame | None:
        """Select the columns of one role once; later calls reuse the frame."""
        if role not in self._frames:
            columns = getattr(self, f"_{role}")
            if columns is None:
                self._frames[role] = None
            else:
                # An empty list would select rows, not columns.
                self._frames[role] = self._data[columns] if columns else pl.DataFrame()
        return self._frames[role]

    @property
    def rows(self) -> NDArray[np.intp]:
        """Positions in the input data of the rows in the estimation sample."""
        return self._rows

    def to_pandas(self, frame: pl.DataFrame) -> pd.DataFrame:
        """Return one of this matrix's frames as pandas, indexed by `rows`."""
        return frame.to_pandas().set_axis(self._rows, axis="index")

    def to_numpy(
        self,
        role: Literal["dependent", "independent", "endogenous", "instruments"],
    ) -> NDArray[np.float64]:
        """Return one frame as a writable `(n_rows, n_columns)` float array.

        A frame without columns keeps its rows, which a Polars frame cannot.
        """
        columns = getattr(self, f"_{role}")
        if not columns:
            return np.empty((self.n_rows, 0))
        # Column-major, as the demeaner reads it; copied only if Polars
        # returns a read-only view of its own buffer.
        return np.require(
            self._data[columns].to_numpy(order="fortran"),
            requirements=["F_CONTIGUOUS", "WRITEABLE"],
        )

    @property
    def dependent(self) -> pl.DataFrame:
        """The dependent variable."""
        frame = self._frame("dependent")
        assert frame is not None
        return frame

    @property
    def independent(self) -> pl.DataFrame:
        """The regressors of the main equation, endogenous regressor included."""
        frame = self._frame("independent")
        assert frame is not None
        return frame

    @property
    def endogenous(self) -> pl.DataFrame | None:
        """The endogenous regressor, or None without an IV block."""
        return self._frame("endogenous")

    @property
    def instruments(self) -> pl.DataFrame | None:
        """Included and excluded instruments, or None without an IV block."""
        return self._frame("instruments")

    @property
    def weights(self) -> pl.DataFrame | None:
        """The observation weights, or None."""
        return self._frame("weights")

    @property
    def offset(self) -> pl.DataFrame | None:
        """The evaluated GLM offset, or None."""
        return self._frame("offset")

    @property
    def fixed_effects(self) -> pl.DataFrame | None:
        """Integer group codes, one column per absorbed term, or None."""
        if not self._fixed_effect_specifications:
            return None
        if "fixed_effects" not in self._frames:
            self._frames["fixed_effects"] = pl.DataFrame(
                [
                    self._data.get_column(spec.column).alias(spec.name)
                    for spec in self._fixed_effect_specifications
                ]
            )
        return self._frames["fixed_effects"]

    @property
    def fixed_effect_specifications(self) -> tuple[FixedEffectSpecification, ...]:
        """The absorbed terms in the column order of `fixed_effects`."""
        return self._fixed_effect_specifications

    @property
    def effects(self) -> list[Effect] | None:
        """Group codes, intercept flags, and slope covariates for the `within` solver."""
        if not self._fixed_effect_specifications:
            return None
        return [
            Effect(
                levels=self._data[spec.column].to_numpy().astype(np.uint32),
                intercept=spec.intercept,
                slopes=[
                    self._data[slope].to_numpy(writable=True) for slope in spec.slopes
                ],
            )
            for spec in self._fixed_effect_specifications
        ]

    @property
    def categorical_columns(self) -> tuple[str, ...]:
        """Regressors built by a categorical encoding: `C()`, `i()`, or a string column."""
        return tuple(name for name in self._independent if name in self._categorical)

    def column_keys(
        self, role: Literal["dependent", "independent", "endogenous", "instruments"]
    ) -> tuple[str, ...]:
        """Key the columns of one frame for the cache of demeaned columns.

        The engine quotes input columns whose names read like expressions, so
        a label identifies a column's values across models fitted on the same
        rows.
        """
        return tuple(getattr(self, f"_{role}") or ())

    @property
    def model_spec(self) -> FittedDesign:
        """The fitted formula state, which replays the design on new data."""
        return self._model_spec

    @property
    def n_rows(self) -> int:
        """Number of rows kept after every filtering stage."""
        return self._data.height

    @property
    def dropped_row_index(self) -> frozenset[int]:
        """Positions of the dropped rows in the input data."""
        return self._dropped_row_index

    @property
    def dropped_by_stage(self) -> DroppedRowCounts:
        """Dropped rows by filtering stage."""
        return self._dropped_by_stage

    def first_stage_formula(self) -> Formula:
        """Regress the endogenous regressor on included and excluded instruments.

        The engine's own term algebra builds the formula: the child's terms
        come first, so the main formula's intercept setting wins, and the
        child block is subtracted from the main regressors.
        """
        main = self._model_spec.main
        child = _children(main)[0]
        endogenous, instruments = split_top_level(child.formula, "~")
        regressors, *fixed_effects = split_top_level(
            split_top_level(main.formula, "~")[1], "|"
        )
        source = f"{endogenous} ~ {instruments} + {regressors} - [{child.formula}]"
        if fixed_effects:
            source += f" | {fixed_effects[0]}"
        return Formula.parse(source)[0]


def _require_one_numeric(columns: list, role: str) -> None:
    if len(columns) != 1 or _is_categorical(columns[0]):
        raise TypeError(f"The model needs exactly one numeric {role} variable.")


def _get_weights(data: pd.DataFrame, weights: str) -> pd.Series:
    try:
        values = pd.to_numeric(data[weights], errors="raise")
    except ValueError:
        raise ValueError(f"The weights column '{weights}' must be numeric.")
    if not (values.dropna() >= 0.0).all():
        raise ValueError(
            f"The weights column '{weights}' must have only non-negative values."
        )
    return values
