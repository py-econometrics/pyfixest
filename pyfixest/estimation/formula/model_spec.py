"""Evaluate formulas with `formulars`, and replay fitted formulas on other data."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import formulars
import numpy as np
import pandas as pd
import polars as pl
from formulars import Role
from numpy.typing import NDArray

from pyfixest.errors import FactorEvaluationError

INTERCEPT = "Intercept"


@dataclass(frozen=True)
class FittedDesign:
    """The fitted formula of a model, which holds none of its data.

    Attributes
    ----------
    formula : formulars.FittedFormula
        The fitted formula. Its regressors lack the endogenous one of an IV model.
    offset : formulars.FittedFormula or None
        The fitted offset expression.
    """

    formula: formulars.FittedFormula
    offset: formulars.FittedFormula | None

    @property
    def input_names(self) -> set[str]:
        """The data columns that a prediction reads."""
        names = set() if self.offset is None else self.offset.input_names
        if roles := _predictor_roles(self.formula):
            names |= self.formula.select(roles).input_names
        return names

    @property
    def factor_columns(self) -> tuple[str, ...]:
        """The coefficients that belong to a level of a categorical variable."""
        return tuple(column.short_name for column in regressors(self) if column.levels)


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
            names = self._parsed.input_names
            if INTERCEPT in names:
                raise ValueError(f"Rename the column `{INTERCEPT}` of `data`.")
            self._data = _to_polars(data, names)
            self._built = self._parsed.fit(self._data)
        self._position_by_text = {str(f): i for i, f in enumerate(formulas)}
        self.is_valid = self._built.is_valid()
        is_missing = self._data.select(
            pl.any_horizontal(pl.all().is_null())
        ).to_series()
        self.n_missing = int((is_missing & ~self.is_valid).sum())
        self.n_infinite = int((~self.is_valid).sum()) - self.n_missing

    def incomplete_columns(self, sources: Iterable[str]) -> set[str]:
        """Name the columns with missing values that some of the formulas read."""
        inputs = set().union(*(self._parsed[source].input_names for source in sources))
        return {name for name in inputs if self._data[name].null_count()}

    def __getitem__(self, source: str) -> formulars.BuiltFormula:
        # The text of a built formula can differ, as in `C(g)` for a string `g`, and
        # formulas that differ only in the order of their terms are built once.
        return self._built[self._position_by_text[str(self._parsed[source])]]

    def fitted_design(self, source: str, *, offset: str | None) -> FittedDesign:
        """Return the state of a formula and the offset without the data."""
        return FittedDesign(
            formula=self[source].fitted,
            offset=None if offset is None else self[offset].fitted,
        )


def role_columns(built: formulars.BuiltFormula, role: Role) -> dict[str, pl.Series]:
    """Return the columns of one role by name, none for a role without terms."""
    if not built.fitted.terms(role):
        return {}
    return {column.name: column for column in built.select(role).design()}


def coefficient_names(fitted: formulars.FittedFormula) -> dict[str, str]:
    """Return the names that the columns of a formula have in the results.

    The column ``C(f1, omit=1)[`2`]`` has the coefficient `f1::2`. Other columns can
    have the same coefficient name, but not the same column name.
    """
    return {
        column.name: column.short_name if column.contributions else INTERCEPT
        for role in (Role.Dependent, Role.Independent)
        for term in fitted.terms(role)
        for column in term.columns
    }


def regressors(design: FittedDesign) -> list[formulars.FormulaColumn]:
    """Return the regressors, without the endogenous one of an IV model."""
    terms = design.formula.terms(Role.Independent)
    return [column for term in terms for column in term.columns]


def factor_levels(design: FittedDesign) -> Mapping[str, Mapping[str, object]]:
    """Return the levels that each cell of categorical variables stands for.

    For example, `f1::1:f2::0` gives `{"f1": 1, "f2": 0}`. Regressors with another
    part, such as the slope `f1::1:X1`, are left out.
    """
    return {
        column.short_name: column.levels
        for column in regressors(design)
        if 0 < len(column.levels) == len(column.contributions)
    }


def coefficient_parts(design: FittedDesign) -> dict[str, list[tuple[str, object]]]:
    """Return the variables and levels in the name of each coefficient.

    For example, `f1::1:X1` gives `[("f1", 1), ("X1", None)]`.
    """
    return {
        column.short_name: [
            (str(call.inputs[0]), part.key)
            if (call := part.factor.call) and call.name == "C"
            else (str(part), None)
            for part in column.contributions
        ]
        for column in regressors(design)
    }


def find_regressor(design: FittedDesign, name: str) -> tuple[str, str] | None:
    """Find a regressor that is a column of the data itself.

    `name` is the coefficient or the data column; they differ for a column such as
    `T.x`, whose coefficient has backticks. The result has both, in this order. It is
    `None` for other regressors, such as interactions and transformations.
    """
    for column in regressors(design):
        factors = [part.factor.column for part in column.contributions]
        if len(factors) == 1 and factors[0] and name in (column.name, factors[0]):
            return column.name, factors[0]
    return None


def fixed_effect_levels(design: FittedDesign) -> dict[str, pd.DataFrame]:
    """Return the levels of each fixed effect.

    Returns
    -------
    dict[str, pd.DataFrame]
        One frame per fixed effect, by its name. Row `i` holds the values of the
        level with the code `i`, in one column per interacted variable.
    """
    return {
        str(effect.effect): effect.levels.to_pandas()
        for effect in design.formula.fixed_effects
    }


def fixed_effect_level_names(design: FittedDesign) -> dict[str, list[str]]:
    """Return the names that the levels of each fixed effect have as regressors.

    The name of the level with the code `i`, such as `f1::1`, is at position `i`.
    """
    return {
        str(effect.effect): effect.level_names()
        for effect in design.formula.fixed_effects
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
    roles = _predictor_roles(design.formula)
    if not roles:
        return pd.DataFrame(index=data.index), pd.DataFrame(index=data.index)
    replayed = _replay(design.formula.select(roles), data)
    is_valid = replayed.is_valid()
    index = data.index[is_valid.to_numpy()]
    names = coefficient_names(design.formula)
    values = {
        names[name]: column.filter(is_valid).cast(pl.Float64).to_numpy()
        for name, column in role_columns(replayed, Role.Independent).items()
    }
    codes = {
        str(effect.effect): effect.codes.filter(is_valid).to_numpy()
        for effect in replayed.fixed_effects
    }
    return pd.DataFrame(values, index=index), pd.DataFrame(codes, index=index)


def replay_offset(design: FittedDesign, data: pd.DataFrame) -> NDArray[np.float64]:
    """Evaluate the fitted offset on `data`; it is `NaN` where it is undefined."""
    assert design.offset is not None, "the model was fitted without an offset"
    (offset,) = _replay(design.offset, data).design()
    return offset.cast(pl.Float64).to_numpy()


def _predictor_roles(formula: formulars.FittedFormula) -> list[Role]:
    return [
        role for role in (Role.Independent, Role.FixedEffect) if formula.terms(role)
    ]


def _replay(
    fitted: formulars.FittedFormula, data: pd.DataFrame
) -> formulars.BuiltFormula:
    with _as_evaluation_error():
        frame = _to_polars(data, fitted.input_names)
        if not frame.width:
            # An intercept reads no column, but needs the number of rows.
            frame = pl.DataFrame(height=len(data))
        return fitted.transform(frame)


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
        raise FactorEvaluationError(str(exc)) from exc
