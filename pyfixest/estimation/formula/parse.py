"""Model formulas, which the `formulars` engine parses and expands."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property

import formulars as engine

from pyfixest.errors import (
    FormulaSyntaxError,
    IVIdentificationError,
    UnderDeterminedIVError,
)
from pyfixest.estimation.formula.utils import _preprocess

Role = engine.Role


def _columns_read(factors: Iterable[engine.Factor]) -> set[str]:
    names: set[str] = set()
    for factor in factors:
        if factor.column is not None:
            names.add(factor.column)
        elif factor.call is not None:
            names |= _columns_read(factor.call.inputs)
    return names


def models(formulas: engine.Formulas) -> list[engine.Formula]:
    """List the expanded models, which the engine declares only by index."""
    return [formulas[position] for position in range(len(formulas))]


def input_columns(formula: engine.Formula) -> set[str]:
    """Name the data columns that a formula reads."""
    return _columns_read(
        factor
        for part in (formula, *models(formula.children(Role.Independent)))
        for role in (Role.Dependent, Role.Independent, Role.FixedEffect)
        for term in part.terms(role)
        for factor in term.factors
    )


@dataclass(frozen=True)
class Formula:
    r"""
    One model of a formula, as the `formulars` engine spells it.

    Use `parse()` instead of calling the class directly. This is an internal
    API: formulas are written as strings and passed to `feols()`. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Attributes
    ----------
    source : str
        The engine's text, which identifies the model.
    is_first_stage : bool
        Whether this is the first stage of the IV model `source`.

    Examples
    --------
    ```{python}
    from pyfixest.estimation.formula.parse import Formula

    Formula.parse("Y ~ X1 + csw(X2, X3) | f1")
    ```

    See Also
    --------
    [create_model_matrix()](/reference/estimation.formula.model_matrix.create_model_matrix.qmd) : Materialize a parsed formula.
    [Formula syntax](/tutorials/formula-syntax.qmd) : User-facing formulas, fixed effects, IV, and stepwise models.
    """

    source: str
    is_first_stage: bool = False

    @cached_property
    def parsed(self) -> engine.Formula:
        """The engine's formula."""
        return engine.parse(self.source)[0]

    @cached_property
    def instrument_blocks(self) -> list[engine.Formula]:
        """The blocks `[endogenous ~ instruments]`; estimable formulas have at most one."""
        return models(self.parsed.children(Role.Independent))

    @property
    def is_instrumental_variable(self) -> bool:
        """Whether the formula is the second stage of an IV model."""
        return bool(self.instrument_blocks) and not self.is_first_stage

    @property
    def fixed_effects_key(self) -> str | None:
        """The text of the fixed effects, equal for all models of a batch."""
        return " + ".join(map(str, self.parsed.fixed_effects)) or None

    @property
    def is_fixed_effects(self) -> bool:
        """Whether the formula has fixed effects."""
        return bool(self.parsed.fixed_effects)

    @property
    def has_varying_slopes(self) -> bool:
        """Whether any fixed effect has varying slopes, as in `f1[z]`."""
        return any(effect.loadings for effect in self.parsed.fixed_effects)

    @property
    def has_intercept(self) -> bool:
        """Whether the regressors include the intercept."""
        return "1" in map(str, self.parsed.terms(Role.Independent))

    def needs_variable_beyond_its_own_term(self, variable: str) -> bool:
        """Whether `variable` enters other than as the regressor `variable`."""
        terms = self.parsed.terms
        return any(
            variable in _columns_read(term.factors) and str(term) != variable
            for term in [*terms(Role.Dependent), *terms(Role.Independent)]
        )

    def render(self) -> str:
        """Return the readable public name of the model."""
        return f"{self.source} (first stage)" if self.is_first_stage else self.source

    def as_first_stage(self) -> Formula:
        """Return the first stage of an IV model."""
        return replace(self, is_first_stage=True)

    def _without_instrument_constant(self) -> Formula:
        """Drop the instrument block's constant if the model has none.

        The engine gives the block a constant of its own, so the levels of a
        factor among the instruments would be coded against it.
        """
        absorbs_constant = any(fe.intercept for fe in self.parsed.fixed_effects)
        if self.has_intercept or absorbs_constant:
            return self
        source = self.source
        for block in self.instrument_blocks:
            source = source.replace(f"[{block}]", f"[{block} - 1]")
        return Formula(str(engine.parse(source)[0]))

    def _validate(self) -> None:
        """Reject what the engine reads but no estimator can fit."""
        n_dependent = len(self.parsed.terms(Role.Dependent))
        if n_dependent != 1:
            raise FormulaSyntaxError(
                f"`{self.source}` has {n_dependent} dependent variables instead of "
                "one. Use sw(y1, y2) for separate models."
            )
        if not self.instrument_blocks:
            return
        block = self.instrument_blocks[0]
        if len(self.instrument_blocks) > 1 or len(block.terms(Role.Dependent)) != 1:
            raise FormulaSyntaxError(
                f"`{self.source}` needs a single block `[endogenous ~ instruments]` "
                "with one endogenous regressor."
            )
        instruments = {str(term) for term in block.terms(Role.Independent)} - {"1"}
        if not instruments:
            raise UnderDeterminedIVError(f"`{self.source}` has no instrument.")
        if instruments <= set(map(str, self.parsed.terms(Role.Independent))):
            raise IVIdentificationError(
                f"All instruments of `{self.source}` are also exogenous regressors."
            )

    @staticmethod
    def parse(formula: str) -> list[Formula]:
        r"""
        Parse a formula into one `Formula` per expanded model.

        Parameters
        ----------
        formula : str
            Model formula with the dependent variable and regressors separated by
            `~`, optional fixed effects after `|`, and an optional instrument
            block `[endogenous ~ instruments]`. Stepwise operators `sw()`,
            `sw0()`, `csw()`, `csw0()`, and `mvsw()` expand into several models.

        Returns
        -------
        list[Formula]
            One `Formula` per expanded model, in expansion order.

        Raises
        ------
        FormulaSyntaxError
            The formula is malformed or has an unsupported structure.
        UnderDeterminedIVError
            The instrument block has no instrument.
        IVIdentificationError
            Every instrument is also an exogenous regressor.

        Examples
        --------
        ```{python}
        from pyfixest.estimation.formula.parse import Formula

        formulas = Formula.parse("Y ~ X1 + csw(X2, X3) | f1")
        [formula.render() for formula in formulas]
        ```

        See Also
        --------
        [Formula syntax](/tutorials/formula-syntax.qmd) : Write formulas for public estimation functions.
        """
        try:
            parsed = engine.parse(_preprocess(formula))
        except (SyntaxError, ValueError) as exc:
            raise FormulaSyntaxError(str(exc)) from exc
        formulas = [
            Formula(str(model))._without_instrument_constant()
            for model in models(parsed)
        ]
        for model in formulas:
            model._validate()
        if len({model.is_instrumental_variable for model in formulas}) > 1:
            raise FormulaSyntaxError(
                "One call cannot mix IV and non-IV models. Fit them in separate calls."
            )
        return formulas
