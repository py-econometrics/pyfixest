"""Materialize regression roles with the Rust formula engine.

One native fit materializes the whole model: the IV block is a child formula
whose dependent role holds the endogenous regressors and whose independent
role holds the excluded instruments. Column provenance, not column labels,
identifies intercepts, fixed-effect groupings, and bare input columns.

The adapter relies on behavior of the pinned ``formula`` revision that its
public API does not document. ``tests/test_formula_engine.py`` checks each
assumption, so a revision that changes one fails there first:

- A missing input, an unseen category, or an unseen fixed-effect level yields
  null in every column of the affected term, after both ``fit`` and
  ``transform``. Row validity is therefore the absence of nulls, provided
  every term emits a column.
- ``transform`` reuses the fixed-effect codes assigned by ``fit``.
- A term's fitted state depends only on its own input columns, so equal labels
  fitted on equal input data hold equal values across specifications, and a
  child formula's term shares its label and values with the parent's.
- ``str(Formula)`` renders a canonical formula: top-level ``+`` separates
  terms, the intercept is the term ``1`` or a trailing ``- 1``, quoted names
  keep their backticks, and categorical columns are labelled
  ``<canonical C() call>[<level>]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import formula
import numpy as np
import pandas as pd
import polars as pl

from pyfixest.errors import IVIdentificationError
from pyfixest.estimation.formula.linear import LinearFormula, categorical_calls
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import FixedEffectSpecification
from pyfixest.estimation.formula.transforms.fixed_effects_encoding import (
    FIXED_EFFECT_ENCODING_STATE_KEY,
)
from pyfixest.estimation.formula.utils import _get_weights
from pyfixest.estimation.internals.model_state import DroppedRowCounts


def to_polars(data: pd.DataFrame) -> pl.DataFrame:
    """Convert pandas input without carrying its index into formula evaluation."""
    # Pandas also permits numeric categories, which Polars categorical does not.
    converted = data.copy(deep=False)
    for column in data.select_dtypes(include="category"):
        dtype = data[column].cat.categories.dtype
        if pd.api.types.is_integer_dtype(dtype):
            converted[column] = data[column].astype("Int64")
        elif pd.api.types.is_bool_dtype(dtype):
            converted[column] = data[column].astype("boolean").astype("Int64")
        else:
            converted[column] = data[column].astype(dtype)
    # Native numeric expressions require a primitive numeric dtype.
    for column in data.select_dtypes(include="bool"):
        converted[column] = data[column].astype("Int64")
    return pl.from_pandas(converted, include_index=False)


def _numeric_frame(fit: formula.FittedFormula) -> pd.DataFrame:
    """Preserve missing indicator values as numeric NaNs when crossing to pandas."""
    frame = fit.frame()
    indicators = [name for name, dtype in frame.schema.items() if dtype == pl.Boolean]
    return frame.with_columns(pl.col(indicators).cast(pl.Float64)).to_pandas()


def _input_names(factor: formula.Factor) -> set[str]:
    """Name the input columns a factor reads, through nested transforms."""
    if factor.name is not None:
        return {factor.name}
    if factor.transform is None:
        return set()
    return set().union(*(_input_names(item) for item in factor.transform.inputs))


def _is_bare(column: formula.FormulaColumn) -> bool:
    """Whether a column passes one input column through unchanged."""
    if len(column.contributions) != 1:
        return False
    contribution = column.contributions[0]
    factor = contribution.factor
    return (
        factor.name is not None
        and factor.transform is None
        and contribution.key is None
    )


@dataclass(frozen=True)
class FittedRole:
    """Retain native roles so prediction reuses their fitted transforms.

    Each part is a fitted formula selected to one role. The parts' frames are
    joined and restricted to ``column_names`` in that order; a column several
    parts emit is taken once.
    """

    parts: tuple[tuple[formula.FittedFormula, formula.Role], ...]
    column_names: tuple[str, ...]
    factor_contrasts: dict[str, Any] = field(default_factory=dict)
    transform_state: dict[str, Any] = field(default_factory=dict)
    renames: dict[str, str] = field(default_factory=dict)

    def __deepcopy__(self, memo):
        """Share read-only fitted state; native transforms return new fits."""
        return self

    def formula_columns(self) -> list[formula.FormulaColumn]:
        """Return the provenance of each retained column, in column order."""
        by_name = {}
        for fit, role in self.parts:
            for column in fit.columns(role):
                name = self.renames.get(column.data.name, column.data.name)
                by_name.setdefault(name, column)
        return [by_name[name] for name in self.column_names]

    @cached_property
    def bare_columns(self) -> frozenset[str]:
        """Columns that pass an input column through unchanged."""
        return frozenset(
            name
            for name, column in zip(
                self.column_names, self.formula_columns(), strict=True
            )
            if _is_bare(column)
        )

    def _frame(
        self, fits: list[formula.FittedFormula], index: pd.Index
    ) -> pd.DataFrame:
        frames = [_numeric_frame(fit) for fit in fits]
        result = pd.concat(frames, axis=1) if frames else pd.DataFrame()
        result = result.loc[:, ~result.columns.duplicated()].rename(
            columns=self.renames
        )
        result = result.reindex(columns=list(self.column_names))
        result.index = index
        return result

    def fitted_frame(self, index: pd.Index) -> pd.DataFrame:
        """Return the training-sample columns on the given row index."""
        return self._frame([fit for fit, _ in self.parts], index)

    def get_model_matrix(
        self,
        data: pd.DataFrame,
        *,
        na_action: str = "drop",
        context: Any = None,
        output: str = "pandas",
    ) -> pd.DataFrame:
        """Transform new rows with the training fit and preserve row positions."""
        if context:
            raise NotImplementedError("The formula engine does not support context.")
        if output != "pandas":
            raise ValueError("Fitted formula roles produce pandas frames.")
        if not self.parts:
            return pd.DataFrame(index=data.index)
        native = to_polars(data)
        result = self._frame(
            [fit.transform(native) for fit, _ in self.parts], data.index
        )
        return result.dropna() if na_action == "drop" else result


@dataclass(frozen=True)
class FittedStage:
    """Fitted response and design roles belonging to one regression equation."""

    lhs: FittedRole
    rhs: FittedRole


@dataclass(frozen=True)
class FixedEffectLevels:
    """Decode native group codes for public fixed-effect estimates."""

    name: str
    values: pd.DataFrame

    @property
    def code_index(self) -> pd.Index:
        """Allocate coefficient storage for the native integer-code range."""
        return pd.RangeIndex(
            int(self.values.index.max()) + 1 if len(self.values) else 0
        )

    def decode(self, *, codes: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return original grouping values in the requested code order."""
        return tuple(
            self.values.loc[codes, column].to_numpy() for column in self.values
        )


def _role(
    fit: formula.FittedFormula,
    role: formula.Role,
    *,
    drop: frozenset[str] = frozenset(),
) -> FittedRole:
    """Select one native role, leaving out the columns named in ``drop``."""
    try:
        selected = fit.select(role)
    except KeyError:
        return FittedRole((), ())
    names = tuple(
        column.data.name
        for column in selected.columns(role)
        if column.data.name not in drop
    )
    return FittedRole(((selected, role),), names)


def _join(*roles: FittedRole) -> FittedRole:
    """Combine roles, taking each column once in first-appearance order."""
    names = tuple(dict.fromkeys(name for role in roles for name in role.column_names))
    return FittedRole(tuple(part for role in roles for part in role.parts), names)


def _validate(
    role: FittedRole, frame: pd.DataFrame, data: pd.DataFrame, source: str | None
) -> None:
    """Reject non-numeric designs and categorical terms that mark no rows."""
    for column in frame:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(
                f"Formula column `{column}` must be numeric; use C() to encode categories."
            )
        if column in data and isinstance(data[column].dtype, pd.CategoricalDtype):
            raise TypeError(f"Use C({column}) explicitly for a categorical regressor.")
    for call in categorical_calls(source or ""):
        # Nulls mark invalid rows only in emitted columns. A C() term with
        # no column could not mark missing or unseen categories.
        if not any(f"{call}[" in column for column in role.column_names):
            raise ValueError(
                f"`{call}` encodes no columns: the estimation data contain no "
                "level other than its reference. Remove the term or choose "
                "another reference."
            )


def _reject_categorical_response(role: FittedRole) -> None:
    for column in role.formula_columns():
        for contribution in column.contributions:
            transform = contribution.factor.transform
            if transform is not None and transform.name == "C":
                raise TypeError(
                    "The dependent and endogenous variables must be numeric."
                )


def requires_refit_after_permutation(
    model_spec: Mapping[str, Any], variable: str
) -> bool:
    """Whether permuting ``variable`` changes more than its own regressor column.

    The fast randomization-inference solver replaces only a bare main-equation
    regressor. Any other column built from the variable, such as an
    interaction, a transform, the response, a fixed effect, or an IV stage,
    must be rebuilt by refitting.
    """
    regressors = model_spec["second_stage"].rhs
    roles = [
        role
        for spec in model_spec.values()
        for role in ((spec.lhs, spec.rhs) if isinstance(spec, FittedStage) else (spec,))
    ]
    for role in roles:
        for column in role.formula_columns():
            reads = set().union(*(_input_names(c.factor) for c in column.contributions))
            if variable in reads and not (role is regressors and _is_bare(column)):
                return True
    return False


class LinearModelMatrix(ModelMatrix):
    """Apply pyfixest's sample and solver contracts to native formula frames."""

    def __init__(
        self,
        *,
        specification: LinearFormula,
        data: pd.DataFrame,
        weights: str | None,
        drop_singletons: bool,
        drop_intercept: bool,
    ) -> None:
        from formulaic.parser.types import Factor, Term

        data = data.copy(deep=False)
        data.index = pd.RangeIndex(len(data))
        for role_name, source in (
            ("dependent", specification.dependent),
            ("endogenous", specification.endogenous),
        ):
            if source is None:
                continue
            name = source.strip("`").replace("``", "`")
            if name in data and (
                isinstance(data[name].dtype, pd.CategoricalDtype)
                or not pd.api.types.is_numeric_dtype(data[name])
            ):
                raise TypeError(f"The {role_name} variable must be numeric.")
        fits = formula.parse(specification.source).fit(to_polars(data))
        if len(fits) != 1:
            raise NotImplementedError(
                "Expand stepwise specifications before constructing a model matrix."
            )
        main = fits[0]
        lhs = _role(main, formula.Role.Dependent)
        exogenous = _role(main, formula.Role.Independent)
        fe_spec = _role(main, formula.Role.FixedEffect)
        _reject_categorical_response(lhs)
        dependent = lhs.fitted_frame(data.index)
        independent = exogenous.fitted_frame(data.index)
        _validate(exogenous, independent, data, specification.exogenous)

        rhs = exogenous
        first_stage = None
        if specification.is_instrumental_variable:
            child = main.children(formula.Role.Independent)[0]
            endog_spec = _role(child, formula.Role.Dependent)
            _reject_categorical_response(endog_spec)
            # The main formula sets the intercept of both stages.
            intercepts = frozenset(
                column.data.name
                for column in child.columns(formula.Role.Independent)
                if not column.term
            )
            excluded = _role(child, formula.Role.Independent, drop=intercepts)
            rhs = _join(exogenous, endog_spec)
            included = FittedRole(
                exogenous.parts,
                tuple(
                    name
                    for name in exogenous.column_names
                    if name not in endog_spec.column_names
                ),
            )
            instrument_spec = _join(included, excluded)
            first_stage = FittedStage(endog_spec, instrument_spec)
            independent = rhs.fitted_frame(data.index)
            instruments = instrument_spec.fitted_frame(data.index)
            _validate(
                excluded,
                instruments[list(excluded.column_names)],
                data,
                specification.instruments,
            )
            if not set(excluded.column_names) - set(included.column_names):
                raise IVIdentificationError(
                    "The instruments add no explanatory power: all instruments are covariates."
                )

        effects = main.fixed_effects
        fixed_effects = pd.DataFrame(
            {effect.codes.name: effect.codes.to_numpy() for effect in effects},
            index=data.index,
        )
        self._model_spec: dict[str, FittedStage | FittedRole] = {
            "second_stage": FittedStage(lhs, rhs)
        }
        frames = [dependent, independent]
        self._dependent_column_names = list(dependent.columns)
        self._independent_column_names = list(independent.columns)
        self._endogenous_column_names = self._instruments_column_names = None
        self._weights_column_names = self._offset_column_names = None
        self._fixed_effects_column_names = None
        self._fixed_effect_specification_by_column = {}
        self._slope_column_by_term = {}
        self._drop_intercept = drop_intercept
        if len(fixed_effects.columns):
            renames = {}
            for index, column in enumerate(fixed_effects):
                name = f"__formula_fe_{index}"
                while name in data or name in independent or name in dependent:
                    name += "_"
                renames[column] = name
            fixed_effects = fixed_effects.rename(columns=renames)
            fe_spec = FittedRole(
                fe_spec.parts, tuple(fixed_effects.columns), renames=renames
            )
            for column, effect, fitted_term in zip(
                fixed_effects.columns,
                effects,
                main.terms(formula.Role.FixedEffect),
                strict=True,
            ):
                encoding = effect.encoding
                levels = encoding.levels.to_pandas()
                levels.index = encoding.codes.to_series().to_numpy()
                slope_terms = []
                grouped = fitted_term.factors[0].transform
                assert grouped is not None
                for loading, factor in zip(
                    effect.loadings, grouped.inputs[1:], strict=True
                ):
                    term = Term(
                        [Factor(str(factor), eval_method=Factor.EvalMethod.PYTHON)]
                    )
                    slope_terms.append(term)
                    if term not in self._slope_column_by_term:
                        name = f"__formula_slope_{len(self._slope_column_by_term)}"
                        while name in data or name in independent or name in dependent:
                            name += "_"
                        self._slope_column_by_term[term] = name
                        frames.append(
                            pd.DataFrame({name: loading.to_numpy()}, index=data.index)
                        )
                description = FixedEffectSpecification(
                    levels=Term(
                        [
                            Factor(name, eval_method=Factor.EvalMethod.LOOKUP)
                            for name in levels.columns
                        ]
                    ),
                    intercept=effect.intercept,
                    slopes=tuple(slope_terms),
                )
                self._fixed_effect_specification_by_column[column] = description
                fe_spec.transform_state[column] = {
                    FIXED_EFFECT_ENCODING_STATE_KEY: FixedEffectLevels(
                        description.name, levels
                    )
                }
            self._fixed_effects_column_names = list(fixed_effects.columns)
            self._model_spec["fe"] = fe_spec
            frames.append(fixed_effects)
        self._fixed_effect_specifications = tuple(
            self._fixed_effect_specification_by_column.values()
        )
        if first_stage is not None:
            self._model_spec["first_stage"] = first_stage
            self._endogenous_column_names = list(first_stage.lhs.column_names)
            self._instruments_column_names = list(instruments.columns)
            frames.append(instruments)
        self.specification = specification
        if weights is not None:
            weight_frame = _get_weights(data, weights).to_frame()
            self._weights_column_names = [weights]
            frames.append(weight_frame)
        joined = pd.concat(frames, axis=1)
        missing = joined.isna().any(axis=1)
        self._data = joined.loc[~missing, ~joined.columns.duplicated()]
        self._dropped_row_index = frozenset(data.index[missing].tolist())
        self._dropped_by_stage = DroppedRowCounts(missing=int(missing.sum()))
        self._process(drop_singletons=drop_singletons)

    def column_keys(self, role):
        """Key columns by label so different specifications share demeaned columns.

        Models sharing a demeaning cache transform the same input rows, and a
        native term's state depends only on its own inputs, so a label fixes
        the column's values. An input column and an expression can share a
        label, e.g. a data column named ``log(x)``; the key keeps them apart.
        """
        frame = getattr(self, role)
        if frame is None:
            return ()
        stage, side = {
            "dependent": ("second_stage", "lhs"),
            "independent": ("second_stage", "rhs"),
            "endogenous": ("first_stage", "lhs"),
            "instruments": ("first_stage", "rhs"),
        }[role]
        bare_columns = getattr(self._model_spec[stage], side).bare_columns
        return tuple(
            ("column" if column in bare_columns else "expression", column)
            for column in frame
        )
