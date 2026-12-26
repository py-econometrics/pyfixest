"""Fit formulas with the `formulars` engine and replay the fitted state.

`FittedSample` holds all formulas of one sample split, fitted together. A
fitted model keeps a `FittedDesign`, in `fit.model.model_spec`. The `replay_`
functions evaluate a role of it on a frame the model was not fitted on, with
the encodings of the fit, and return pandas frames.
"""

from __future__ import annotations

import contextlib
import warnings
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import formulars as engine
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from numpy.typing import DTypeLike
from pandas.api.types import (
    infer_dtype,
    is_numeric_dtype,
    is_object_dtype,
)

from pyfixest.errors import FormulaSyntaxError, IVIdentificationError
from pyfixest.estimation.formula.errors import (
    FactorEvaluationError,
    FixedEffectEvaluationError,
)
from pyfixest.estimation.formula.labels import (
    INTERCEPT,
    WrittenTerms,
    categorical_input,
    factors_of,
    fitted_term,
    term_key,
)
from pyfixest.estimation.formula.parse import Formula, split_terms
from pyfixest.estimation.formula.utils import (
    VariableUses,
    _get_weights,
    convert_level_literals,
    find_calls,
    split_factors,
    split_top_level,
    unquote,
    variables_in,
)
from pyfixest.utils.dev_utils import _find_stack_level

_Role = engine.Role

# The name of the weights in the frame the engine sees.
_WEIGHTS = "__pyfixest_weights__"


@dataclass(frozen=True, slots=True)
class LabeledColumn:
    """One column of a fitted formula on every row of its input.

    Attributes
    ----------
    name : str
        The engine's name, which identifies the column among all formulas that
        were fitted together.
    label : str
        The name pyfixest shows.
    data : pl.Series
        The values, null in the rows outside the common sample.
    is_categorical : bool
        Whether a categorical encoding produced the column.
    """

    name: str
    label: str
    data: pl.Series
    is_categorical: bool = False


@dataclass(frozen=True)
class FixedEffectSpecification:
    """One absorbed term and the levels its codes stand for.

    Attributes
    ----------
    name : str
        The term in fixest syntax, e.g. `f1`, `f1:f2`, `f1[z]`, or `f1[[z]]`.
    column : str
        The engine's name of the column of codes.
    intercept : bool
        Whether every level has its own intercept.
    slopes : tuple[str, ...]
        The engine's names of the varying-slope columns.
    slope_inputs : frozenset[str]
        The input columns of the varying slopes.
    codes : pl.DataFrame
        The codes of the fitted levels, in one column.
    levels : pl.DataFrame
        The level of each code, with one column per input.
    """

    name: str
    column: str
    intercept: bool
    slopes: tuple[str, ...]
    slope_inputs: frozenset[str]
    codes: pl.DataFrame = field(repr=False, compare=False)
    levels: pl.DataFrame = field(repr=False, compare=False)

    @cached_property
    def _levels(self) -> pd.DataFrame:
        """One row per code; built on first use, since most fits never need it."""
        levels = self.levels.to_pandas()
        levels.index = self.codes.to_series().to_numpy()
        return levels.sort_index()

    @property
    def variables(self) -> tuple[str, ...]:
        """The input columns that form the levels."""
        # The engine quotes a name such as `fe space`.
        return tuple(unquote(name) for name in self.levels.columns)

    @property
    def inputs(self) -> set[str]:
        """The input columns, with those of the varying slopes."""
        return {*self.variables, *self.slope_inputs}

    @property
    def code_index(self) -> pd.Index:
        """The codes of all fitted levels."""
        return self._levels.index

    def sorted_codes(self) -> np.ndarray:
        """Return the codes in the order of their levels."""
        return self._levels.sort_values(list(self._levels)).index.to_numpy()

    def decode(self, *, codes: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return the original level values of the requested codes."""
        return tuple(
            self._levels.loc[codes, column].to_numpy() for column in self._levels
        )


@dataclass(frozen=True)
class FittedDesign:
    """The fitted state of one model's formula, without its training data.

    Attributes
    ----------
    regressors : tuple[formulars.FittedFormula, ...]
        The fitted formulas whose columns form the design matrix: one, or the
        second stage and the instruments for an IV first stage.
    main : formulars.FittedFormula
        The fitted formula that holds the fixed effects.
    offset : formulars.FittedFormula or None
        The fitted offset expression.
    labels : dict[str, str]
        The names pyfixest shows, by the engine's column names.
    i_columns : tuple[str, ...]
        The labels of the regressors that `i()` produced.
    fixed_effects : tuple[FixedEffectSpecification, ...]
        The fixed effects in the order of their columns.
    schema : dict[str, pl.DataType]
        The dtypes of this model's input columns, to which new data are
        converted.
    categories : dict[str, pd.Index]
        The levels of the input columns that pandas stores as levels, with
        their types. The engine knows them as text.
    level_inputs : frozenset[str]
        The input columns that the regressors read as levels.
    regressor_inputs, offset_inputs : frozenset[str]
        The input columns of the regressors and of the offset.
    regressor_levels : dict[str, pl.Series]
        The levels of each input column that is a categorical regressor.
    """

    regressors: tuple[engine.FittedFormula, ...]
    main: engine.FittedFormula
    offset: engine.FittedFormula | None
    labels: dict[str, str]
    i_columns: tuple[str, ...]
    fixed_effects: tuple[FixedEffectSpecification, ...]
    schema: dict[str, pl.DataType]
    categories: dict[str, pd.Index]
    level_inputs: frozenset[str]
    regressor_inputs: frozenset[str]
    offset_inputs: frozenset[str]
    regressor_levels: dict[str, pl.Series]

    def __deepcopy__(self, memo: dict[int, object]) -> FittedDesign:
        """Return the object itself, since the fitted state is immutable."""
        return self


@dataclass(frozen=True, slots=True)
class DesignColumns:
    """The columns of one model by role; None for a role the model lacks."""

    dependent: list[LabeledColumn]
    independent: list[LabeledColumn]
    endogenous: list[LabeledColumn] | None
    instruments: list[LabeledColumn] | None
    fixed_effects: list[LabeledColumn] | None
    weights: list[LabeledColumn] | None
    offset: list[LabeledColumn] | None
    state: FittedDesign

    def __post_init__(self) -> None:
        """Reject a design that an estimator cannot read.

        A role needs distinct labels, and the outcome, the endogenous regressor
        and the offset are one numeric column each.
        """
        for columns in self.columns_by_role.values():
            labels = [column.label for column in columns]
            duplicated = sorted(name for name, n in Counter(labels).items() if n > 1)
            if duplicated:
                raise FormulaSyntaxError(
                    f"The formula produces duplicate column names {duplicated}, so "
                    "some columns would be silently dropped. Remove or rename the "
                    "repeated terms."
                )
        for columns, message in (
            (
                self.dependent,
                "The model must contain exactly one numeric dependent variable. "
                "The formula produced columns {labels!r}. "
                "Use one numeric dependent expression per model.",
            ),
            (
                self.endogenous,
                "The model must contain exactly one numeric endogenous regressor. "
                "The instrument block produced columns {labels!r}. "
                "Use one numeric endogenous expression.",
            ),
            (
                self.offset,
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

    @property
    def columns_by_role(self) -> dict[str, list[LabeledColumn]]:
        """The columns of the roles that the model has."""
        columns_by_role = {
            "dependent": self.dependent,
            "independent": self.independent,
            "endogenous": self.endogenous,
            "instruments": self.instruments,
            "weights": self.weights,
            "offset": self.offset,
            "fixed_effects": self.fixed_effects,
        }
        return {
            role: columns
            for role, columns in columns_by_role.items()
            if columns is not None
        }


class FittedSample:
    """All formulas of one sample split, fitted on their common sample.

    The engine fits the formulas in one call. A row with a missing value in
    any of them, or that a transformation cannot evaluate in any of them, is
    outside the common sample of all. Weights and offset are fitted as formulas
    of their own, so their missing values count as well.

    Attributes
    ----------
    rows : NDArray[np.intp]
        Positions of the rows of the common sample.
    dropped_row_index : frozenset[int]
        Positions of all other rows.
    n_missing : int
        Number of dropped rows with a missing input value.
    n_not_finite : int
        Number of other dropped rows: an infinite input, or a value that is
        infinite or undefined, such as `log(0)` or `log(-1)`.
    """

    def __init__(
        self,
        fitted: engine.FittedFormulas,
        position_by_source: dict[str, int],
        data: pl.DataFrame,
        *,
        categories: dict[str, pd.Index],
        fitted_text: dict[str, str],
        parsed_text_by_fitted: dict[str, str],
        uses: VariableUses,
        weights: str | None,
        weights_dtype: np.dtype,
        offset: str | None,
    ) -> None:
        self._fitted = fitted
        self._fitted_text = fitted_text
        self._parsed_text_by_fitted = parsed_text_by_fitted
        self._position_by_source = position_by_source
        self._data = data
        self._categories = categories
        self._weights_label = weights
        self.weights_dtype = weights_dtype
        self._weights = None if weights is None else _one_sided(_WEIGHTS)
        self._offset = offset
        is_valid = fitted.is_valid().to_numpy()
        self._is_valid = None if is_valid.all() else pl.Series(is_valid)
        is_missing = (
            data.select(pl.any_horizontal(pl.all().is_null())).to_series().to_numpy()
        )
        self._is_learned_from = pl.Series(self._has_usable_inputs(uses))
        self.rows = np.flatnonzero(is_valid)
        self.dropped_row_index = frozenset(np.flatnonzero(~is_valid).tolist())
        n_dropped = len(self.dropped_row_index)
        self.n_missing = int((~is_valid & is_missing).sum())
        self.n_not_finite = n_dropped - self.n_missing
        self._levels_by_variable: dict[str, pl.Series] = {}

    @classmethod
    def fit(
        cls,
        formulas: Iterable[Formula],
        data: pd.DataFrame,
        *,
        weights: str | None,
        offset: str | None,
        full_rank: bool = True,
    ) -> FittedSample:
        """Fit the formulas, the weights and the offset in one call.

        An IV model is fitted as two formulas, its second and its first stage.
        """
        formulas = list(dict.fromkeys(formulas))
        sources = [source for formula in formulas for source in formula.fitted_sources]
        offset_source = None
        weights_dtype = np.dtype(np.float64)
        if weights is not None:
            # A column of its own, as the weights may also be a factor.
            if _WEIGHTS in data.columns:
                raise ValueError(
                    f"The data has a column named {_WEIGHTS!r}, the name under "
                    "which pyfixest stores the weights. Rename the column."
                )
            values = _get_weights(data, weights)
            if isinstance(values.dtype, np.dtype):
                # The model matrix stores the weights as the data has them.
                weights_dtype = values.dtype
            data = data.assign(**{_WEIGHTS: values.astype(float)})
            sources.append(_one_sided(_WEIGHTS))
        if offset is not None:
            offset_source = _one_sided(offset)
            sources.append(offset_source)
        uses = _combined_uses(sources)
        _require_columns(uses, data.columns)
        for formula in formulas:
            _reject_levels_of_numbers(formula.written_terms, data)
        frame, categories = _to_polars(data, uses)
        fitted_text = {
            source: _with_quoted_levels(source, frame, categories) for source in sources
        }
        parsed_text_by_fitted = {
            fitted_call.text: parsed_call.text
            for source, text in fitted_text.items()
            for fitted_call, parsed_call in zip(
                find_calls(text), find_calls(source), strict=True
            )
        }
        # The engine keeps one of several formulas with the same terms, and finds
        # it by the text of any of them.
        parsed = engine.parse(list(fitted_text.values()))
        position_by_text = {str(parsed[i]): i for i in range(len(parsed))}
        position_by_source = {
            source: position_by_text[str(parsed[text])]
            for source, text in fitted_text.items()
        }
        try:
            fitted = parsed.fit(frame, full_rank=full_rank)
        except ValueError as exc:
            raise FactorEvaluationError(str(exc)) from exc
        return cls(
            fitted,
            position_by_source,
            frame,
            categories=categories,
            fitted_text=fitted_text,
            parsed_text_by_fitted=parsed_text_by_fitted,
            uses=uses,
            weights=weights,
            weights_dtype=weights_dtype,
            offset=offset_source,
        )

    def _fitted_formula(self, source: str) -> engine.FittedFormula:
        """Look a formula up by position.

        The text of a fitted formula can differ from that of the parsed one:
        the engine writes a string or boolean regressor `g` as `C(g)` once it
        knows the dtype.
        """
        return self._fitted[self._position_by_source[source]]

    def values(self, column: pl.Series, *, dtype: DTypeLike) -> np.ndarray:
        """Return a column on the rows of the common sample."""
        if self._is_valid is not None:
            column = column.filter(self._is_valid)
        return column.to_numpy().astype(dtype)

    def warn_about_dropped_rows(self, formulas: Iterable[Formula]) -> None:
        """Report the rows with an infinite value, and what models lose to others.

        A model loses a row if only another model of the call cannot use it.
        """
        if self._is_valid is None:
            return
        if self.n_not_finite:
            rows = "row" if self.n_not_finite == 1 else "rows"
            warnings.warn(
                f"Dropped {self.n_not_finite} {rows} with an infinite value or one "
                "that a transformation cannot evaluate.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )
        is_dropped = ~self._is_valid.to_numpy()
        is_learned_from = self._is_learned_from.to_numpy()
        lost: dict[str, int] = {}
        for formula in formulas:
            sources = formula.fitted_sources
            sources += [s for s in (self._weights, self._offset) if s is not None]
            fitted = [self._fitted_formula(source) for source in sources]
            has_inputs = self._has_usable_inputs(_combined_uses(sources))
            can_evaluate = np.logical_and.reduce(
                [one.is_valid().to_numpy() for one in fitted]
            )
            # The engine empties a row in all formulas if an input of any is
            # unusable. Replaying shows whether this model can evaluate it.
            is_emptied = is_dropped & has_inputs & ~is_learned_from
            if is_emptied.any():
                rows = self._data.filter(pl.Series(is_emptied))
                with contextlib.suppress(ValueError):
                    can_evaluate[is_emptied] = np.logical_and.reduce(
                        [one.transform(rows).is_valid().to_numpy() for one in fitted]
                    )
                if not can_evaluate[is_emptied].all():
                    # A factor that was learned without a row may not know its
                    # level. Fitted alone, the model shows which rows it can use.
                    texts = [self._fitted_text[source] for source in sources]
                    alone = engine.parse(texts).fit(self._data)
                    can_evaluate = alone.is_valid().to_numpy()
            lost[formula.render()] = int((is_dropped & has_inputs & can_evaluate).sum())
        shown = [f"'{name}' loses {n}" for name, n in lost.items() if n > 0]
        if shown:
            models = "; ".join(shown[:5]) + ("; ..." if len(shown) > 5 else "")
            warnings.warn(
                "All models of a multiple estimation use the same rows, so a row "
                f"that one of them cannot use is dropped from all: {models}. Fit "
                "the models in separate calls to keep these rows.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )

    def _has_usable_inputs(self, uses: VariableUses) -> np.ndarray:
        """Find the rows without missing inputs and without infinite numbers.

        An infinite value is a level of a factor, but not a number.
        """
        data = self._data.select(sorted(uses.all))
        is_infinite = (cs.float() & cs.by_name(*uses.numeric)).is_infinite()
        return (
            data.select(
                ~pl.any_horizontal(
                    pl.lit(False), pl.all().is_null(), is_infinite.fill_null(False)
                )
            )
            .to_series()
            .to_numpy()
        )

    def _levels(self, variable: str) -> pl.Series:
        """Return the levels of a column among the rows the engine learns from."""
        if variable not in self._levels_by_variable:
            values = self._data[variable].filter(self._is_learned_from)
            self._levels_by_variable[variable] = values.unique()
        return self._levels_by_variable[variable]

    def _count_levels(self, variable: str) -> int:
        return len(self._levels(variable))

    def columns_of(
        self, formula: Formula, *, drop_intercept: bool = False
    ) -> DesignColumns:
        """Collect the columns of one model under pyfixest's names.

        The regressors and instruments have no intercept if a fixed effect
        absorbs it or `drop_intercept` is set. The engine encodes the factors
        before that, so they still omit their reference level.

        The instruments of an IV model are its controls, as the second stage
        encodes them, followed by the columns of the excluded instruments. The
        engine encodes a term with fewer factors first, so in a formula with
        both, an instrument could replace a column of a control.
        """
        model = formula.first_stage_of or formula
        main = self._fitted_formula(model.as_second_stage().source)
        regressors = (main,)
        dependent, _ = self._labeled(main, _Role.Dependent, model)
        independent, i_columns = self._labeled(main, _Role.Independent, model)
        if formula.first_stage_of is None:
            self._report_redundant_terms(model, main)
            self._report_levels_left_out(model, main)
        endogenous = instruments = None
        if model.is_instrumental_variable:
            first_stage = self._fitted_formula(model.as_first_stage().source)
            endogenous, _ = self._labeled(first_stage, _Role.Dependent, model)
            _require_endogenous(endogenous, independent)
            in_first_stage, i_columns_first_stage = self._labeled(
                first_stage, _Role.Independent, model
            )
            endogenous_names = {column.name for column in endogenous}
            controls = _control_terms(main, first_stage)
            excluded = _names_of_other_terms(first_stage, controls)
            instruments = [
                *(c for c in independent if c.name not in endogenous_names),
                *(c for c in in_first_stage if c.name in excluded),
            ]
            if formula.first_stage_of is not None:
                dependent, independent = endogenous, instruments
                endogenous = instruments = None
                # The controls are replayed without the endogenous regressor,
                # which a prediction of the first stage does not know.
                regressors = (first_stage,)
                if controls:
                    source = " + ".join(controls) + ("" if "1" in controls else " - 1")
                    selected = main.select_terms(source, role=_Role.Independent)
                    regressors = (selected, first_stage)
                labels = {column.label for column in independent}
                i_columns = [
                    label
                    for label in dict.fromkeys([*i_columns, *i_columns_first_stage])
                    if label in labels
                ]
            elif redundant := self._terms_without_columns(
                first_stage, model, model.instruments
            ):
                _warn_redundant("instruments", redundant)

        empty = self._data.head(0)
        offset = None if self._offset is None else self._fitted_formula(self._offset)
        fixed_effect_columns: list[LabeledColumn] = []
        specifications: list[FixedEffectSpecification] = []
        for name, effect in zip(model.fixed_effects, main.fixed_effects, strict=True):
            slopes = effect.loadings.get_columns()
            fixed_effect_columns += [
                LabeledColumn(name=series.name, label=series.name, data=series)
                for series in (effect.codes, *slopes)
            ]
            specifications.append(
                FixedEffectSpecification(
                    name=name,
                    column=effect.codes.name,
                    intercept=effect.intercept,
                    slopes=tuple(series.name for series in slopes),
                    slope_inputs=VariableUses.of(f"| {name}").numeric,
                    codes=effect.encoding.codes,
                    levels=effect.encoding.levels,
                )
            )
        # The first stage lists the controls and the instruments.
        sources = formula.fitted_sources[-1 if formula.first_stage_of else 0 :]
        regressor_inputs = frozenset(
            variable
            for source in sources[: len(regressors)]
            for variable in variables_in(_regressors_of(source))
        )
        offset_inputs = variables_in(self._offset or "")
        inputs = regressor_inputs.union(
            offset_inputs, *(effect.inputs for effect in specifications)
        )
        label_by_name = {column.name: column.label for column in independent}
        if drop_intercept or any(effect.intercept for effect in specifications):
            independent = _without_intercept(independent)
            if instruments is not None:
                instruments = _without_intercept(instruments)
        return DesignColumns(
            dependent=dependent,
            independent=independent,
            endogenous=endogenous,
            instruments=instruments,
            fixed_effects=fixed_effect_columns or None,
            weights=self._auxiliary(self._weights, label=self._weights_label),
            offset=self._auxiliary(self._offset),
            state=FittedDesign(
                # Replaying on no rows keeps the state and frees the data.
                regressors=tuple(fitted.transform(empty) for fitted in regressors),
                main=main.transform(empty),
                offset=None if offset is None else offset.transform(empty),
                labels=label_by_name,
                i_columns=tuple(i_columns),
                fixed_effects=tuple(specifications),
                schema={
                    name: dtype
                    for name, dtype in self._data.schema.items()
                    if name in inputs
                },
                categories={
                    name: levels
                    for name, levels in self._categories.items()
                    if name in inputs
                },
                level_inputs=frozenset(
                    variable
                    for source in sources[: len(regressors)]
                    for variable in VariableUses.of(_regressors_of(source)).categorical
                ),
                regressor_inputs=regressor_inputs,
                offset_inputs=offset_inputs,
                regressor_levels={
                    variable: self._levels(variable)
                    for fitted in regressors
                    for term in _terms(fitted, _Role.Independent)
                    for factor in term.factors
                    if (variable := categorical_input(factor)) is not None
                },
            ),
        )

    def _report_redundant_terms(
        self, formula: Formula, fitted: engine.FittedFormula
    ) -> None:
        """Report the regressors that the engine left out.

        The fixed effects absorb them, or the other regressors span them. The
        engine does not say which columns the terms would have.
        """
        redundant = self._terms_without_columns(fitted, formula, formula.exogenous)
        if not redundant:
            return
        has_regressors = any(
            column.contributions for column in _columns(fitted, _Role.Independent)
        )
        if formula.absorbs_intercept and not has_regressors:
            raise ValueError(
                f"All regressors are collinear: {redundant}. Check for terms that "
                "the fixed effects absorb."
            )
        _warn_redundant("terms", redundant)

    def _terms_without_columns(
        self, fitted: engine.FittedFormula, formula: Formula, terms: Iterable[str]
    ) -> list[str]:
        """Return those of `terms` that have no column in the fitted formula."""
        with_columns = {
            term_key(factor.text for factor in factors)
            for factors in (
                factors_of(column, self._parsed_text_by_fitted)
                for column in _columns(fitted, _Role.Independent)
            )
        }
        return [
            formula.written_terms.term(term)
            for term in terms
            if term_key(split_factors(term)) not in with_columns
        ]

    def _report_levels_left_out(
        self, formula: Formula, fitted: engine.FittedFormula
    ) -> None:
        """Report that `x + i(g, x)` has no slope for the first level of `g`."""
        for term in _terms(fitted, _Role.Independent):
            left_out = formula.written_terms.levels_left_out(
                term,
                levels_of=self._levels,
                parsed_text_by_fitted=self._parsed_text_by_fitted,
            )
            if left_out is not None:
                call, levels = left_out
                shown = ", ".join(
                    f"{level!r}" if isinstance(level, str) else f"{level}"
                    for level in levels
                )
                warnings.warn(
                    f"`{call}` leaves out the level {shown} of "
                    "its first variable, because other terms of the formula already "
                    "span it. The other coefficients are differences from this "
                    "level. Choose the level with `ref=`.",
                    UserWarning,
                    stacklevel=_find_stack_level(),
                )

    def _labeled(
        self, fitted: engine.FittedFormula, role: engine.Role, formula: Formula
    ) -> tuple[list[LabeledColumn], list[str]]:
        """Label the columns of one role, and list the labels `i()` produced."""
        columns = _columns(fitted, role)
        if any(c.data.name == INTERCEPT for c in columns):
            raise FormulaSyntaxError(
                f"A column of the data is called {INTERCEPT!r}, the name of the "
                "constant. Rename the column."
            )
        columns, labels, i_columns = formula.written_terms.label_columns(
            columns,
            count_levels=self._count_levels,
            parsed_text_by_fitted=self._parsed_text_by_fitted,
        )
        return [
            LabeledColumn(
                name=column.data.name,
                label=label,
                data=column.data,
                is_categorical=_is_categorical(column),
            )
            for column, label in zip(columns, labels, strict=True)
        ], i_columns

    def _auxiliary(
        self, source: str | None, *, label: str | None = None
    ) -> list[LabeledColumn] | None:
        """Return the columns of the weights or the offset."""
        if source is None:
            return None
        return [
            LabeledColumn(
                name=column.data.name,
                label=label or column.data.name,
                data=column.data,
                is_categorical=_is_categorical(column),
            )
            for column in _columns(self._fitted_formula(source), _Role.Independent)
        ]


def replay_design_matrix(design: FittedDesign, data: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the fitted design matrix on `data`.

    Returns
    -------
    pd.DataFrame
        The design matrix without the rows that have a missing value, a level
        that the fit did not see, or an infinite or undefined value such as
        `log(0)` or `log(-1)`.

    Warns
    -----
    UserWarning
        If a categorical regressor has a level that the fit did not see.
    """
    parts = []
    for fitted in design.regressors:
        try:
            independent = fitted.select(_Role.Independent)
        except KeyError:
            continue
        part = _replay(
            independent, design, data, names=design.regressor_inputs, hint=None
        )
        parts.append(part)
    if not parts:
        return pd.DataFrame(index=data.index)
    replayed = pd.concat(parts, axis=1, join="inner")
    replayed = replayed.loc[:, ~replayed.columns.duplicated()]
    for variable, levels in design.regressor_levels.items():
        known = _to_fitted_dtype(
            data[variable],
            design.schema[variable],
            error=FactorEvaluationError,
            is_level=True,
            categories=design.categories.get(variable),
        ).is_in(levels.implode())
        unknown = ~known.fill_null(False).to_numpy()
        unseen = unknown & data[variable].notna().to_numpy()
        if unseen.any():
            _warn_unseen_levels(
                f"categorical variable `{variable}`", data.loc[unseen, [variable]]
            )
        # A factor without columns leaves no trace of its level in the row.
        replayed = replayed.drop(index=data.index[unknown], errors="ignore")
    return replayed[list(design.labels)].rename(columns=design.labels)


def replay_fixed_effect_codes(
    design: FittedDesign, data: pd.DataFrame, *, hint: str | None = None
) -> pd.DataFrame:
    """Encode the fixed effects of `data` with the codes of the fit.

    Returns
    -------
    pd.DataFrame
        One column of codes per fixed effect and one row per row of `data`.
        A missing value and a level that the fit did not see are `NaN`.
    """
    codes: dict[str, np.ndarray] = {}
    for effect in design.fixed_effects:
        missing = [name for name in effect.variables if name not in data.columns]
        if missing:
            raise FixedEffectEvaluationError(
                _with_hint(
                    f"Column `{missing[0]}` required by fixed effect "
                    f"`{effect.name}` is missing.",
                    hint,
                )
            )
    names = {name for effect in design.fixed_effects for name in effect.inputs}
    frame = _to_fitted_dtypes(
        data,
        names,
        design,
        error=FixedEffectEvaluationError,
        unconverted={
            name for effect in design.fixed_effects for name in effect.variables
        },
    )
    # Each effect is replayed alone: a missing value or an unseen level of one
    # effect would otherwise remove the codes of the others.
    for effect in design.fixed_effects:
        selected = design.main.select_terms(effect.name, role=_Role.FixedEffect)
        try:
            (replayed,) = selected.transform(frame).fixed_effects
        except ValueError as exc:
            raise FixedEffectEvaluationError(_with_hint(str(exc), hint)) from exc
        codes[effect.column] = replayed.codes.cast(pl.Float64).to_numpy()
        levels = data[list(effect.variables)]
        unseen = np.isnan(codes[effect.column]) & levels.notna().all(axis=1).to_numpy()
        if unseen.any():
            _warn_unseen_levels(f"fixed effect `{effect.name}`", levels[unseen])
    return pd.DataFrame(codes, index=data.index)


def _warn_unseen_levels(source: str, rows: pd.DataFrame) -> None:
    values = rows.drop_duplicates()
    warnings.warn(
        f"{len(values)} unseen level(s) for {source}: {values.iloc[:20]}\n"
        "Predictions for affected observations will be NaN",
        UserWarning,
        stacklevel=_find_stack_level(),
    )


def replay_offset(
    design: FittedDesign, data: pd.DataFrame, *, hint: str | None = None
) -> pd.DataFrame:
    """Evaluate the fitted offset on `data`.

    Returns
    -------
    pd.DataFrame
        The offset in one column, without the rows where it is missing.
    """
    assert design.offset is not None, "the model was fitted without an offset"
    return _replay(design.offset, design, data, names=design.offset_inputs, hint=hint)


def fixed_effect_encodings(
    design: FittedDesign,
) -> dict[str, FixedEffectSpecification]:
    """Return the fitted levels of each fixed effect, by its column of codes."""
    return {effect.column: effect for effect in design.fixed_effects}


def i_columns(design: FittedDesign) -> tuple[str, ...]:
    """Return the design-matrix columns that terms with `i()` produced."""
    return design.i_columns


def _replay(
    fitted: engine.FittedFormula,
    design: FittedDesign,
    data: pd.DataFrame,
    *,
    names: Iterable[str],
    hint: str | None,
) -> pd.DataFrame:
    """Evaluate one role, which reads the columns `names`, and keep its valid rows."""
    missing = sorted(set(names) - set(data.columns))
    if missing:
        raise FactorEvaluationError(
            _with_hint(f"`{missing[0]}` is not a column of the data.", hint)
        )
    frame = _to_fitted_dtypes(data, names, design, error=FactorEvaluationError)
    try:
        replayed = fitted.transform(frame)
    except ValueError as exc:
        raise FactorEvaluationError(_with_hint(str(exc), hint)) from exc
    is_valid = replayed.is_valid()
    result = replayed.frame().cast(pl.Float64).filter(is_valid).to_pandas()
    result.index = data.index[is_valid.to_numpy()]
    return result


def _with_hint(message: str, hint: str | None) -> str:
    return message if hint is None else f"{message} {hint}"


def _columns(
    fitted: engine.FittedFormula, role: engine.Role
) -> Sequence[engine.FormulaColumn]:
    """Return the columns of one role, none for a role without terms."""
    try:
        return fitted.columns(role)
    except KeyError as exc:
        if "does not contain role" not in str(exc):
            raise
        return []


def _terms(
    fitted: engine.FittedFormula, role: engine.Role
) -> Sequence[engine.FittedTerm]:
    """Return the terms of one role, none for a role without terms."""
    try:
        return fitted.terms(role)
    except KeyError:
        return []


def _control_terms(
    main: engine.FittedFormula, first_stage: engine.FittedFormula
) -> list[str]:
    """Return the fitted regressors of an IV model without the endogenous one."""
    endogenous = split_top_level(str(first_stage.formula), "~")[0].strip()
    terms = split_terms(_regressors_of(str(main.formula)))
    return [term for term in terms if term != endogenous]


def _names_of_other_terms(
    fitted: engine.FittedFormula, terms: Iterable[str]
) -> set[str]:
    """Name the columns of `fitted` that belong to none of the fitted `terms`.

    Both sides are in the engine's fitted spelling, where `C(k)` is a factor and
    `k` is a number.
    """
    keys = {frozenset(split_factors(term)) for term in terms}
    return {
        column.data.name
        for column in _columns(fitted, _Role.Independent)
        if column.contributions and fitted_term(column) not in keys
    }


def _warn_redundant(kind: str, terms: list[str]) -> None:
    warnings.warn(
        f"The {kind} {terms} were dropped, because the fixed effects or the other "
        "terms already span them.",
        UserWarning,
        stacklevel=_find_stack_level(),
    )


def _require_endogenous(
    endogenous: list[LabeledColumn], independent: list[LabeledColumn]
) -> None:
    """Reject an endogenous regressor that the engine left out as redundant."""
    kept = {column.name for column in independent}
    # A factor is rejected later, as an endogenous regressor that is no number.
    missing = [
        column.label
        for column in endogenous
        if column.name not in kept and not column.is_categorical
    ]
    if missing:
        raise IVIdentificationError(
            f"The endogenous regressor '{missing[0]}' is fully explained by the "
            "fixed effects or the exogenous regressors. "
            "See https://pyfixest.org/tutorials/instrumental-variables.html"
        )


def _without_intercept(columns: list[LabeledColumn]) -> list[LabeledColumn]:
    return [column for column in columns if column.label != INTERCEPT]


def _is_categorical(column: engine.FormulaColumn) -> bool:
    return any(
        categorical_input(contribution.factor) is not None
        for contribution in column.contributions
    )


def _with_quoted_levels(
    source: str, data: pl.DataFrame, categories: dict[str, pd.Index]
) -> str:
    """Spell the numbers and Booleans that name levels as their column needs.

    The engine sees the levels of a pandas Categorical as text, and takes only
    `True` and `False` as levels of a Boolean.
    """

    def convert(variable: str, literal: str) -> str:
        if variable in categories:
            level = _level_named(literal, categories[variable])
            return f"'{literal if level is None else level}'"
        if data.schema.get(variable) == pl.Boolean and literal in ("0", "1"):
            return str(literal == "1")
        return literal

    return convert_level_literals(source, convert)


def _level_named(literal: str, levels: pd.Index) -> str | None:
    """Return the text of the level that a number or Boolean of a formula names.

    A level of text is named by its exact spelling. A number names the level
    with the same value: 1.0 names the level 1, but not the text '001'.
    """
    if infer_dtype(levels) == "string":
        return literal if literal in levels else None
    value: bool | int | float
    if literal.lower() in ("true", "false"):
        value = literal.lower() == "true"
    else:
        try:
            value = int(literal)
        except ValueError:
            value = float(literal)
    for level in levels.tolist():
        if isinstance(level, bool | int | float) and level == value:
            return str(level)
    return None


def _one_sided(expression: str) -> str:
    """Return the canonical formula that evaluates one expression."""
    try:
        (formula,) = engine.parse(f"{expression} - 1")
    except (SyntaxError, ValueError) as exc:
        raise FormulaSyntaxError(str(exc)) from exc
    return str(formula)


def _regressors_of(source: str) -> str:
    """Return the part of a formula between `~` and `|`."""
    return split_top_level(split_top_level(source, "~")[-1], "|")[0]


def _combined_uses(sources: Iterable[str]) -> VariableUses:
    """Combine the uses of the input columns in several formulas."""
    uses = [VariableUses.of(source) for source in sources]
    return VariableUses(
        numeric=frozenset().union(*(use.numeric for use in uses)),
        categorical=frozenset().union(*(use.categorical for use in uses)),
        fixed_effects=frozenset().union(*(use.fixed_effects for use in uses)),
    )


def _require_columns(uses: VariableUses, columns: pd.Index) -> None:
    """Name a missing column and say how the formula uses it."""
    missing = sorted(uses.all.difference(columns))
    if not missing:
        return
    if missing[0] in uses.fixed_effects:
        raise FixedEffectEvaluationError(
            f"The fixed effect `{missing[0]}` is not a column of the data."
        )
    if missing[0].isdigit():
        raise FactorEvaluationError(
            f"The formula uses the number {missing[0]} as a variable. To scale a "
            f"variable, write `I({missing[0]} * x)`."
        )
    raise FactorEvaluationError(f"`{missing[0]}` is not a column of the data.")


def _reject_levels_of_numbers(written_terms: WrittenTerms, data: pd.DataFrame) -> None:
    """Reject `i(g, x, ref2=1)` for a number `x`, which the engine reads as `C(x)`."""
    for second, variables in written_terms.second_variables_read_as_levels():
        if variables.issubset(data.columns) and all(
            is_numeric_dtype(_with_boolean_dtype(data[name])) for name in variables
        ):
            raise FactorEvaluationError(
                "`ref2` and `bin2` apply only to a categorical second variable of "
                f"i(), but `{second}` is numeric and gives continuous slopes. To "
                f"interact two factors, write `C({second})`, as in "
                f"`i(g, C({second}), ref2=...)`."
            )


def _to_polars(
    data: pd.DataFrame, uses: VariableUses
) -> tuple[pl.DataFrame, dict[str, pd.Index]]:
    """Hand the engine the columns its formulas name, with the dtypes it needs.

    The engine decides by dtype whether a column is a number or a factor. A
    Boolean is a number in pyfixest, and any other column that pandas does not
    store as a number is a factor. The levels of a column that pandas stores
    as levels are returned as well, by its name.
    """
    columns = []
    categories: dict[str, pd.Index] = {}
    for name in uses.all:
        values = _with_boolean_dtype(data[name])
        if _is_stored_as_levels(values):
            column, categories[str(name)] = _levels_to_polars(values)
        else:
            column = pl.from_pandas(values)
        if name in uses.numeric:
            if column.dtype == pl.Boolean and name in uses.categorical:
                raise FactorEvaluationError(
                    f"The Boolean column `{name}` enters both as a number and as a "
                    "factor. Add a copy with the values 0 and 1 to the data, and use "
                    "it where the column is a number."
                )
            if column.dtype == pl.Boolean or (
                column.dtype.is_integer() and name not in uses.categorical
            ):
                # New data may hold fractions where the fitted column has none.
                column = column.cast(pl.Float64)
        columns.append(column.alias(str(name)))
    return pl.DataFrame(columns), categories


def _with_boolean_dtype(values: pd.Series) -> pd.Series:
    """Recognize Booleans that pandas stores as objects, as next to a missing value."""
    if is_object_dtype(values) and infer_dtype(values, skipna=True) == "boolean":
        return values.astype("boolean")
    return values


def _is_stored_as_levels(values: pd.Series) -> bool:
    """Whether pandas stores a column as levels, other than plain strings."""
    if isinstance(values.dtype, pd.CategoricalDtype | pd.PeriodDtype):
        return True
    return is_object_dtype(values) and infer_dtype(values, skipna=True) != "string"


def _levels_to_polars(values: pd.Series) -> tuple[pl.Series, pd.Index]:
    """Keep the order of the levels, whose first one is the reference level.

    Returns the column, whose levels are text, and the levels themselves.
    """
    if not isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype("category")
    categories = values.cat.categories
    levels = [str(level) for level in categories]
    if len(set(levels)) < len(levels):
        raise FactorEvaluationError(
            f"Column `{values.name}` has levels of different types with the same "
            "text, such as 1 and '1'. Convert the column to one type."
        )
    # The code of a missing value is -1, which selects the last entry.
    text = np.array([*levels, None], dtype=object)[values.cat.codes]
    return pl.Series(text.tolist(), dtype=pl.Enum(levels)), categories


def _fitted_level_text(values: pd.Series, levels: pd.Index) -> pl.Series:
    """Spell new values as the fitted levels they equal, and as null without one.

    Values and levels are compared with their types: 1.0 is the level 1, but
    the text '1' is not, and neither is a number that only rounds to a level.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        codes, new = values.cat.codes.to_numpy(), values.cat.categories
    else:
        codes, new = pd.factorize(values)
    positions = levels.get_indexer(new)
    # pandas compares integers with floats as floats, which rounds large ones.
    known = levels.tolist()
    for i, (position, value) in enumerate(zip(positions, new.tolist(), strict=True)):
        if position >= 0 and known[position] != value:
            positions[i] = -1
    text = np.array([*map(str, known), None], dtype=object)
    return pl.Series(
        text[np.where(codes < 0, -1, positions[codes])].tolist(), dtype=pl.String
    )


def _to_fitted_dtypes(
    data: pd.DataFrame,
    names: Iterable[str],
    design: FittedDesign,
    *,
    error: type[FactorEvaluationError],
    unconverted: Collection[str] = (),
) -> pl.DataFrame:
    """Convert new data to the dtypes of the fit, which the engine requires.

    A number in a column of `unconverted` must have the dtype of the fit.
    """
    columns = [
        _to_fitted_dtype(
            data[name],
            design.schema[name],
            error=error,
            convert=name not in unconverted,
            is_level=name in unconverted or name in design.level_inputs,
            categories=design.categories.get(name),
        )
        for name in names
    ]
    if not columns:
        # A constant reads no column, and the engine counts the rows of a column.
        columns = [pl.Series("__pyfixest_rows__", np.zeros(len(data)))]
    return pl.DataFrame(columns)


def _to_fitted_dtype(
    values: pd.Series,
    dtype: pl.DataType,
    *,
    error: type[FactorEvaluationError],
    is_level: bool,
    categories: pd.Index | None,
    convert: bool = True,
) -> pl.Series:
    """Convert one column, unless that would change its values.

    Without `convert`, a number is neither cast to another numeric dtype nor
    taken for a level. A value of a column that is read as levels (`is_level`)
    becomes null if the conversion would change it.
    """
    values = _with_boolean_dtype(values)
    name = str(values.name)
    if isinstance(dtype, pl.Enum | pl.String):
        is_text = isinstance(dtype, pl.String) or not convert
        if not (is_numeric_dtype(values) and is_text):
            if categories is not None:
                text = _fitted_level_text(values, categories)
            elif _is_stored_as_levels(values):
                text = _levels_to_polars(values)[0].cast(pl.String)
            else:
                text = pl.from_pandas(values.astype("string")).cast(pl.String)
            # A level the fit did not see becomes null.
            return text.cast(dtype, strict=False).alias(name)
    else:
        try:
            column = pl.from_pandas(values)
        except (TypeError, pl.exceptions.PolarsError):
            column = pl.Series(values.astype("string").to_list(), dtype=pl.String)
        if column.dtype in (dtype, pl.Null):
            return column.cast(dtype).alias(name)
        if dtype == pl.Boolean and column.dtype.is_numeric() and convert:
            # 0 and 1 are the two Booleans; another number is no level.
            return column.replace_strict(
                [0, 1], [False, True], default=None, return_dtype=pl.Boolean
            ).alias(name)
        is_number = column.dtype.is_numeric() or column.dtype == pl.Boolean
        if dtype.is_numeric() and is_number and convert:
            converted = column.cast(dtype, strict=False)
            is_same = converted.cast(column.dtype, strict=False) == column
            if is_level:
                # A value that the dtype of the fit cannot hold is an unseen level.
                converted = converted.zip_with(is_same, pl.Series([None], dtype=dtype))
            elif dtype.is_integer() and not is_same.fill_null(True).all():
                raise error(
                    f"Column `{name}` holds fractions, but the fit stored it as "
                    "integers, because another model of the same call reads it "
                    "as a factor. Fit the model in a call of its own to predict "
                    "at these values."
                )
            return converted.alias(name)
    raise error(
        f"Column `{name}` has dtype {values.dtype}, but the model was fitted on "
        f"dtype {dtype}. Pass it to predict() with the dtype of the estimation data."
    )
