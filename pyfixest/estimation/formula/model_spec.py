"""Evaluate formulas with `formulars`, and replay fitted formulas on other data."""

from __future__ import annotations

import re
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import formulars
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from formulars import Role
from numpy.typing import NDArray

from pyfixest.errors import FactorEvaluationError
from pyfixest.estimation.formula.parse import input_columns

INTERCEPT = "Intercept"


@dataclass(frozen=True)
class FittedDesign:
    """The fitted formula of a model, which holds none of its data.

    Attributes
    ----------
    formula : formulars.FittedFormula
        The fitted formula. For an IV model, it lacks the endogenous regressor.
    offset : formulars.FittedFormula or None
        The fitted offset expression.
    dtypes : dict[str, pl.DataType]
        The dtypes of the input columns in the fit.
    """

    formula: formulars.FittedFormula
    offset: formulars.FittedFormula | None
    dtypes: dict[str, pl.DataType]

    @property
    def factor_columns(self) -> tuple[str, ...]:
        """The regressors that belong to a level of a categorical variable."""
        if not self.formula.terms(Role.Independent):
            return ()
        return tuple(
            column.name
            for column in self.formula.columns(Role.Independent)
            if is_level(column)
        )


class EvaluatedFormulas:
    """Formulas evaluated on one sample: the rows that all of them can use.

    Attributes
    ----------
    is_valid : pl.Series
        Whether a row of the data is in the sample. Outside of it, a formula has
        a missing value, or one that is infinite or undefined, such as `log(-1)`.
    n_missing : int
        Number of rows outside the sample with a missing input value.
    n_infinite : int
        Number of the other rows outside the sample.
    """

    def __init__(self, sources: list[str], data: pd.DataFrame) -> None:
        with _as_evaluation_error():
            self._parsed = formulars.parse(sources)
            formulas = [self._parsed[i] for i in range(len(self._parsed))]
            names = set().union(*map(_inputs, formulas))
            if INTERCEPT in names:
                raise ValueError(f"Rename the column `{INTERCEPT}` of `data`.")
            self._data = _numbers_to_float(_to_polars(data, names), formulas)
            self._built = self._parsed.fit(self._data)
        self._position_by_text = {str(f): i for i, f in enumerate(formulas)}
        self.is_valid = self._built.is_valid()
        is_missing = self._data.select(
            pl.any_horizontal(pl.all().is_null())
        ).to_series()
        self.n_missing = int((is_missing & ~self.is_valid).sum())
        self.n_infinite = int((~self.is_valid).sum()) - self.n_missing

    def n_complete(self, sources: Iterable[str]) -> int:
        """Count the rows in which no input of some of the formulas is missing."""
        inputs = set().union(*(_inputs(self._parsed[source]) for source in sources))
        return self._data.select(sorted(inputs)).drop_nulls().height

    def __getitem__(self, source: str) -> formulars.BuiltFormula:
        # The text of a built formula can differ, as in `C(g)` for a string `g`, and
        # formulas that differ only in the order of their terms are built once.
        return self._built[self._position_by_text[str(self._parsed[source])]]

    def fitted_design(self, source: str, *, offset: str | None) -> FittedDesign:
        """Return the state of a formula and the offset without the data."""
        inputs = _inputs(self._parsed[source], Role.Independent, Role.FixedEffect)
        if offset is not None:
            inputs |= _inputs(self._parsed[offset])
        return FittedDesign(
            formula=self[source].fitted,
            offset=None if offset is None else self[offset].fitted,
            dtypes={name: self._data.schema[name] for name in inputs},
        )


def role_columns(built: formulars.BuiltFormula, role: Role) -> dict[str, pl.Series]:
    """Return the columns of one role by name, none for a role without terms."""
    if not built.fitted.terms(role):
        return {}
    return {
        INTERCEPT if column.name == "1" else column.name: column
        for column in built.select(role).design()
    }


def is_level(column: formulars.FormulaColumn) -> bool:
    """Whether a column belongs to a level of a categorical variable."""
    calls = [part.factor.call for part in column.contributions]
    return any(call is not None and call.name == "C" for call in calls)


def factor_levels(design: FittedDesign) -> dict[str, dict[str, object]]:
    """Return the levels that each cell of categorical variables stands for.

    For example, ``C(f1)[`1`]:C(f2)[`0`]`` gives `{"f1": 1, "f2": 0}`. Regressors
    with another part, such as the slope ``C(f1)[`1`]:X1``, are left out.
    """
    levels: dict[str, dict[str, object]] = {}
    for column in design.formula.columns(Role.Independent):
        parts = [(part.factor.call, part.key) for part in column.contributions]
        if parts and all(call is not None and call.name == "C" for call, _ in parts):
            levels[column.name] = {
                str(call.inputs[0]): key for call, key in parts if call is not None
            }
    return levels


def fixed_effect_codes(effect: formulars.BuiltFixedEffect) -> pl.Series:
    """Return codes that number the levels in sorted order, not as they occur."""
    sorted_levels = effect.levels.select(pl.arg_sort_by(effect.levels.columns))
    return sorted_levels.to_series().arg_sort().gather(effect.codes)


def fixed_effect_levels(design: FittedDesign) -> dict[str, pd.DataFrame]:
    """Return the levels of each fixed effect.

    Returns
    -------
    dict[str, pd.DataFrame]
        One frame per fixed effect, by its name. Row `i` holds the values of the
        level with the code `i`, in one column per interacted variable.
    """
    no_rows = pl.DataFrame(schema=design.dtypes)
    fixed_effects = design.formula.select(Role.FixedEffect).transform(no_rows)
    return {
        str(effect.effect): effect.levels.sort(effect.levels.columns).to_pandas()
        for effect in fixed_effects.fixed_effects
    }


def replay_design(
    design: FittedDesign, data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the fitted regressors and fixed effects on `data`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The regressors, and the codes of the fit with one column per fixed effect.
        Both lack the rows that cannot be evaluated: those with a missing or
        infinite value, or with a level that the fit did not see.
    """
    roles = [
        role
        for role in (Role.Independent, Role.FixedEffect)
        if design.formula.terms(role)
    ]
    if not roles:
        return pd.DataFrame(index=data.index), pd.DataFrame(index=data.index)
    replayed = _replay(design.formula.select(roles), design, data)
    is_valid = replayed.is_valid()
    index = data.index[is_valid.to_numpy()]
    regressors = {
        name: column.filter(is_valid).cast(pl.Float64).to_numpy()
        for name, column in role_columns(replayed, Role.Independent).items()
    }
    codes = {
        str(effect.effect): fixed_effect_codes(effect).filter(is_valid).to_numpy()
        for effect in replayed.fixed_effects
    }
    return pd.DataFrame(regressors, index=index), pd.DataFrame(codes, index=index)


def replay_offset(design: FittedDesign, data: pd.DataFrame) -> NDArray[np.float64]:
    """Evaluate the fitted offset on `data`; it is `NaN` where it is undefined."""
    assert design.offset is not None, "the model was fitted without an offset"
    (offset,) = _replay(design.offset, design, data).design()
    return offset.cast(pl.Float64).to_numpy()


def _replay(
    fitted: formulars.FittedFormula, design: FittedDesign, data: pd.DataFrame
) -> formulars.BuiltFormula:
    with _as_evaluation_error():
        frame = _to_polars(data, design.dtypes)
        frame = frame.select(
            _as_dtype(column, design.dtypes[column.name]) for column in frame
        )
        if not frame.width:
            # An intercept reads no column, but needs the number of rows.
            frame = pl.DataFrame(height=len(data))
        return fitted.transform(frame)


def _as_dtype(column: pl.Series, dtype: pl.DataType) -> pl.Series:
    """Convert a column to the dtype of the fit, which `formulars` requires.

    A value without a counterpart, such as `1.5` for integers or a text that is no
    number, becomes missing, as any other level that the fit did not see.
    """
    if isinstance(column.dtype, pl.Enum) and dtype.is_numeric():
        # Polars converts only text to a number.
        column = column.cast(pl.String).replace({"False": "0", "True": "1"})
        if dtype.is_integer():
            # A float level is written as "1.0".
            column = column.str.strip_suffix(".0")
    if column.dtype == dtype or dtype.is_float():
        return column.cast(dtype, strict=False)
    if isinstance(dtype, pl.Enum):
        # Polars converts only text to an Enum.
        text = column.cast(pl.String)
        spellings = [text]
        if column.dtype.is_float():
            # The number 1.0 equals the level "1".
            spellings.append(text.str.strip_suffix(".0"))
        elif column.dtype.is_integer():
            # The number 1 equals the level "1.0".
            spellings.append(text + ".0")
        levels = [spelling.cast(dtype, strict=False) for spelling in spellings]
        return pl.select(pl.coalesce(levels)).to_series()
    converted = column.cast(dtype, strict=False)
    is_same = converted.cast(column.dtype, strict=False) == column
    return pl.select(pl.when(is_same).then(converted).alias(column.name)).to_series()


def _numbers_to_float(
    frame: pl.DataFrame, formulas: list[formulars.Formula]
) -> pl.DataFrame:
    """Convert Booleans to 0/1, and integers that no formula reads as levels to floats.

    `formulars` would treat a Boolean as categorical, and accept only integers in
    new data for a column that was an integer in the fit.
    """
    categorical = input_columns(
        factor
        for formula in formulas
        for role in (Role.Dependent, Role.Independent)
        for term in formula.terms(role)
        for factor in term.factors
        if factor.call is not None and factor.call.name == "C"
    )
    grouping = input_columns(
        factor
        for formula in formulas
        for effect in formula.fixed_effects
        for factor in effect.group
    )
    return frame.with_columns(cs.boolean().cast(pl.Int64)).with_columns(
        cs.integer().exclude(categorical | grouping).cast(pl.Float64)
    )


def _inputs(formula: formulars.Formula, *roles: Role) -> set[str]:
    """Name the data columns that some roles of a formula read, by default all."""
    return input_columns(
        factor
        for role in roles or (Role.Dependent, Role.Independent, Role.FixedEffect)
        for term in formula.terms(role)
        for factor in term.factors
    )


def _to_polars(data: pd.DataFrame, names: Iterable[str]) -> pl.DataFrame:
    """Convert the columns `names` to polars."""
    if missing := sorted(set(names) - set(data.columns)):
        raise ValueError(
            f"The formula uses the columns {missing}, which are not in the data. "
            "Check their spelling, or add them to `data` (`newdata` in `predict()`)."
        )
    columns = {}
    for name in names:
        values = data[name]
        if isinstance(values.dtype, pd.PeriodDtype):
            values = values.astype("string")
        elif isinstance(values.dtype, pd.SparseDtype):
            values = values.sparse.to_dense()
        if isinstance(values.dtype, pd.CategoricalDtype):
            # An Enum keeps the order of the levels, whose first is the reference.
            values = values.cat.rename_categories(str)
            levels = pl.Enum(list(values.cat.categories))
            columns[name] = pl.from_pandas(values).cast(levels)
            continue
        try:
            columns[name] = pl.from_pandas(values)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"The column `{name}` with dtype {values.dtype} cannot be read: "
                f"{exc}. Convert it to one type, for example with "
                "`.astype('string')`."
            ) from exc
    return pl.DataFrame(columns)


@contextmanager
def _as_evaluation_error() -> Generator[None]:
    """Raise what `formulars` or polars reject as `FactorEvaluationError`."""
    try:
        yield
    except (SyntaxError, TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        solution = ""
        if "incompatible with input dtype Enum" in str(exc):
            solution = (
                "\nQuote the levels of a categorical column, for example `ref='1'`."
            )
        elif match := re.search(
            r"value (True|False) has dtype Boolean.* input dtype Int64", str(exc)
        ):
            level = match[1]
            solution = (
                "\nBooleans are read as 0 and 1: "
                f"write `{int(level == 'True')}` instead of `{level}`."
            )
        raise FactorEvaluationError(f"{exc}{solution}") from exc
