"""Fit formulas with the `formulars` engine and replay them on new data."""

from __future__ import annotations

import warnings
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import formulars as engine
import numpy as np
import pandas as pd
import polars as pl
from formulars import FittedFixedEffect
from numpy.typing import DTypeLike

from pyfixest.errors import FactorEvaluationError
from pyfixest.estimation.formula.parse import Formula, Role, input_columns, models
from pyfixest.estimation.formula.utils import _get_weights
from pyfixest.utils.dev_utils import _find_stack_level

INTERCEPT = "Intercept"


@dataclass(frozen=True)
class FittedDesign:
    """The fitted state of one model's formula, without its training data.

    Attributes
    ----------
    regressors : tuple[formulars.FittedFormula, ...]
        The fitted formulas whose columns form the design matrix.
    main : formulars.FittedFormula
        The fitted formula that holds the fixed effects.
    offset : formulars.FittedFormula or None
        The fitted offset expression.
    names : tuple[str, ...]
        The names of the regressors.
    categorical_names : tuple[str, ...]
        The names of the regressors that belong to a level of a factor.
    schema : dict[str, pl.DataType]
        The dtypes of the input columns.
    """

    regressors: tuple[engine.FittedFormula, ...]
    main: engine.FittedFormula
    offset: engine.FittedFormula | None
    names: tuple[str, ...]
    categorical_names: tuple[str, ...]
    schema: dict[str, pl.DataType]

    @property
    def fixed_effects(self) -> tuple[FittedFixedEffect, ...]:
        """The fixed effects, whose `encoding` holds the levels of the codes."""
        return self.main.fixed_effects


@dataclass(frozen=True, slots=True)
class DesignColumns:
    """The names of one model's columns by role, and its fitted state."""

    names_by_role: dict[str, list[str]]
    state: FittedDesign


class FittedSample:
    """All formulas of one sample split, fitted on their common sample.

    A row that one formula, the weights or the offset cannot use is outside the
    common sample of all.

    Attributes
    ----------
    rows : NDArray[np.intp]
        Positions of the rows of the common sample.
    dropped_row_index : frozenset[int]
        Positions of all other rows.
    n_missing : int
        Number of dropped rows with a missing input value.
    n_not_finite : int
        Number of other dropped rows, with an infinite or undefined value.
    """

    def __init__(
        self,
        formulas: Iterable[Formula],
        data: pd.DataFrame,
        *,
        weights: str | None,
        offset: str | None,
        full_rank: bool = True,
    ) -> None:
        sources = [formula.source for formula in formulas]
        self._weights = self._offset = None
        if weights is not None:
            data = data.assign(**{weights: _get_weights(data, weights)})
            self._weights = "`{}` - 1".format(weights.replace("`", "``"))
            sources.append(self._weights)
        if offset is not None:
            self._offset = f"{offset} - 1"
            sources.append(self._offset)
        with _engine_errors():
            self._parsed = engine.parse(sources)
            names = set().union(*map(input_columns, models(self._parsed)))
            if INTERCEPT in names:
                raise ValueError(f"Rename the column `{INTERCEPT}` of `data`.")
            self._data = _to_polars(data, names)
            self._fitted = self._parsed.fit(self._data, full_rank=full_rank)
        self._position_by_text = {
            str(formula): i for i, formula in enumerate(models(self._parsed))
        }
        self._is_valid = self._fitted.is_valid()
        is_valid = self._is_valid.to_numpy()
        is_missing = self._data.select(pl.any_horizontal(pl.all().is_null()))
        self.rows = np.flatnonzero(is_valid)
        self.dropped_row_index = frozenset(np.flatnonzero(~is_valid).tolist())
        self.n_missing = int((~is_valid & is_missing.to_series().to_numpy()).sum())
        self.n_not_finite = len(self.dropped_row_index) - self.n_missing
        if self.n_not_finite:
            _warn(f"Dropped {self.n_not_finite} rows with an infinite value.")

    def values(self, column: pl.Series, *, dtype: DTypeLike) -> np.ndarray:
        """Return a column on the rows of the common sample."""
        return column.filter(self._is_valid).to_numpy().astype(dtype)

    def _fitted_formula(self, source: str) -> engine.FittedFormula:
        # The fitted text differs, as in `C(g)` for a string column `g`.
        return self._fitted[self._position_by_text[str(self._parsed[source])]]

    def columns_of(
        self, formula: Formula, *, drop_intercept: bool = False
    ) -> tuple[DesignColumns, dict[str, pl.Series]]:
        """Collect the columns of one model by name, null outside the sample.

        The engine fits the instrument block apart from the other regressors.
        The controls and the block's columns together are the instruments.
        """
        main = self._fitted_formula(formula.source)
        absorbed = [str(t) for t in main.terms(Role.Independent) if not t.columns]
        if absorbed:
            _warn(f"The terms {absorbed} were dropped, because others span them.")
        controls = [
            column
            for column in _columns(main, Role.Independent)
            if not (drop_intercept and column.data.name == "1")
        ]
        columns = {
            "dependent": _columns(main, Role.Dependent),
            "independent": controls,
        }
        regressors = [_select(main, Role.Independent)]
        for block in main.children(Role.Independent):
            endogenous = _columns(block, Role.Dependent)
            known = {"1", *(column.data.name for column in controls)}
            instruments = controls + [
                column
                for column in _columns(block, Role.Independent)
                if column.data.name not in known
            ]
            if formula.is_first_stage:
                columns = {"dependent": endogenous, "independent": instruments}
                # A prediction of the first stage does not know the endogenous
                # regressor, which `main` reads as well.
                terms = [str(term) for term in main.terms(Role.Independent)]
                source = " + ".join(terms) + ("" if "1" in terms else " - 1")
                regressors = [
                    main.select_terms(source, Role.Independent) if terms else None,
                    _select(block, Role.Independent),
                ]
            else:
                columns["independent"] = controls + [
                    column for column in endogenous if column.data.name not in known
                ]
                columns |= {"endogenous": endogenous, "instruments": instruments}
        offset = None
        if self._weights is not None:
            weights = self._fitted_formula(self._weights)
            columns["weights"] = _columns(weights, Role.Independent)
        if self._offset is not None:
            offset = self._fitted_formula(self._offset)
            columns["offset"] = _columns(offset, Role.Independent)
        for role in ("dependent", "endogenous", "weights", "offset"):
            if role in columns and list(map(_is_level, columns[role])) != [False]:
                raise TypeError(
                    f"The {role} of `{formula.source}` must be one numeric column."
                )
        column_by_name = {
            _name(column): column.data for part in columns.values() for column in part
        }
        names_by_role = {role: list(map(_name, part)) for role, part in columns.items()}
        if main.fixed_effects:
            series = [
                series
                for effect in main.fixed_effects
                for series in (effect.codes, *effect.loadings.get_columns())
            ]
            column_by_name |= {column.name: column for column in series}
            names_by_role["fixed_effects"] = [column.name for column in series]
        empty = self._data.head(0)
        inputs = input_columns(formula.parsed)
        if self._offset is not None:
            inputs |= input_columns(self._parsed[self._offset])
        design = DesignColumns(
            names_by_role=names_by_role,
            state=FittedDesign(
                # Replaying on no rows keeps the state and frees the data.
                regressors=tuple(
                    part.transform(empty) for part in regressors if part is not None
                ),
                main=main.transform(empty),
                offset=None if offset is None else offset.transform(empty),
                names=tuple(names_by_role["independent"]),
                categorical_names=tuple(
                    _name(column)
                    for column in columns["independent"]
                    if _is_level(column)
                ),
                schema={
                    name: dtype
                    for name, dtype in self._data.schema.items()
                    if name in inputs
                },
            ),
        )
        return design, column_by_name


def fixed_effect_levels(effect: FittedFixedEffect) -> pd.DataFrame:
    """Return the fitted levels in sorted order, indexed by their codes."""
    levels = effect.encoding.levels.to_pandas()
    levels.index = effect.encoding.codes.to_series().to_numpy()
    return levels.sort_values(list(levels))


def replay_design_matrix(design: FittedDesign, data: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the fitted design matrix on `data`, without the rows it cannot use.

    A row cannot be used if it has a missing or infinite value, or a level that
    the fit did not see.
    """
    replayed = [_replay(part, design, data) for part in design.regressors]
    is_valid = np.logical_and.reduce(
        [np.ones(len(data), dtype=bool), *(part.is_valid() for part in replayed)]
    )
    columns = {
        INTERCEPT if series.name == "1" else series.name: series.cast(pl.Float64)
        for part in replayed
        for series in part.frame()
    }
    return pd.DataFrame(
        {name: columns[name].to_numpy()[is_valid] for name in design.names},
        index=data.index[is_valid],
    )


def replay_fixed_effect_codes(design: FittedDesign, data: pd.DataFrame) -> pd.DataFrame:
    """Encode the fixed effects of `data` as in the fit; unseen levels are `NaN`."""
    replayed = _replay(design.main.select(Role.FixedEffect), design, data)
    return pd.DataFrame(
        {
            effect.codes.name: effect.codes.cast(pl.Float64).to_numpy()
            for effect in replayed.fixed_effects
        },
        index=data.index,
    )


def replay_offset(design: FittedDesign, data: pd.DataFrame) -> np.ndarray:
    """Evaluate the fitted offset on `data`; it is `NaN` where it is undefined."""
    assert design.offset is not None, "the model was fitted without an offset"
    (offset,) = _replay(design.offset, design, data).frame()
    return offset.cast(pl.Float64).to_numpy()


def _replay(
    fitted: engine.FittedFormula, design: FittedDesign, data: pd.DataFrame
) -> engine.FittedFormula:
    """Evaluate a fitted formula on `data`.

    The engine requires the dtypes of the fit. Numbers become floats and levels
    text where the fit has them so; the engine rejects any other difference.
    """
    with _engine_errors():
        frame = _to_polars(data, design.schema)
        for column in frame:
            dtype = design.schema[column.name]
            if dtype.is_float():
                frame = frame.with_columns(column.cast(dtype))
            elif isinstance(dtype, pl.Enum | pl.String):
                levels = column.cast(pl.String).cast(dtype, strict=False)
                frame = frame.with_columns(levels)
        if not frame.width:
            # A constant reads no column, but the engine needs the number of rows.
            frame = pl.DataFrame({"row": np.arange(len(data))})
        return fitted.transform(frame)


@contextmanager
def _engine_errors() -> Generator[None]:
    """Raise what the engine or polars reject as `FactorEvaluationError`."""
    try:
        yield
    except (SyntaxError, TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        raise FactorEvaluationError(str(exc)) from exc


def _to_polars(data: pd.DataFrame, names: Iterable[str]) -> pl.DataFrame:
    """Convert the columns `names`; the engine reports a missing one."""
    columns = {}
    for name in names:
        if name not in data.columns:
            continue
        values = data[name]
        if isinstance(values.dtype, pd.CategoricalDtype):
            # An Enum keeps the order of the levels, whose first is the reference.
            values = values.cat.rename_categories(str)
            levels = pl.Enum(list(values.cat.categories))
            columns[name] = pl.from_pandas(values).cast(levels)
        else:
            columns[name] = pl.from_pandas(values)
    return pl.DataFrame(columns)


def _columns(
    fitted: engine.FittedFormula, role: engine.Role
) -> Sequence[engine.FormulaColumn]:
    """Return the columns of one role, none for a role without terms."""
    return list(fitted.columns(role)) if fitted.terms(role) else []


def _select(
    fitted: engine.FittedFormula, role: engine.Role
) -> engine.FittedFormula | None:
    return fitted.select(role) if fitted.terms(role) else None


def _name(column: engine.FormulaColumn) -> str:
    return INTERCEPT if column.data.name == "1" else column.data.name


def _is_level(column: engine.FormulaColumn) -> bool:
    """Whether a column belongs to a level of a factor."""
    calls = [part.factor.call for part in column.contributions]
    return any(call is not None and call.name == "C" for call in calls)


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=_find_stack_level())
