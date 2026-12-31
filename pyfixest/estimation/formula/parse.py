"""Model formulas, which `formulars` parses and expands."""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property

import formulars
from formulars import Role

from pyfixest.errors import (
    FormulaSyntaxError,
    IVIdentificationError,
    UnderDeterminedIVError,
)


def input_columns(factors: Iterable[formulars.Factor]) -> set[str]:
    """Name the data columns that factors read, also inside of transformations."""
    names: set[str] = set()
    for factor in factors:
        if factor.column is not None:
            names.add(factor.column)
        elif factor.call is not None:
            names |= input_columns(factor.call.inputs)
    return names


def regressor_name(column: str) -> str:
    """Return the coefficient name of a data column, in backticks if it needs them."""
    quoted = "`{}`".format(column.replace("`", "``"))
    return str(formulars.parse(f"0 + {quoted}")[0].terms(Role.Independent)[0])


def regressor_column(name: str) -> str:
    """Return the data column that a user names with or without backticks."""
    if len(name) > 2 and name.startswith("`") and name.endswith("`"):
        return name[1:-1].replace("``", "`")
    return name


def _terms(formula: formulars.Formula, role: Role) -> list[str]:
    return [str(term) for term in formula.terms(role)]


@dataclass(frozen=True)
class Formula:
    r"""
    The formula of one model, in the spelling of `formulars`.

    Use `parse()` instead of calling the class directly. It expands the multiple
    estimation operators (`sw`, `sw0`, `csw`, `csw0`, `mvsw`) into one `Formula`
    per model. This is an internal API: formulas are written as strings and
    passed to `feols()`. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Attributes
    ----------
    source : str
        The text of the formula. Equal models have equal texts.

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

    @cached_property
    def parsed(self) -> formulars.Formula:
        """The parsed formula."""
        return formulars.parse(self.source)[0]

    @cached_property
    def _instrument_blocks(self) -> list[formulars.Formula]:
        """The blocks `[endogenous ~ instruments]`; a valid formula has at most one."""
        blocks = self.parsed.children(Role.Independent)
        return [blocks[i] for i in range(len(blocks))]

    def render(self) -> str:
        """Return the readable public name of the model.

        `formulars` writes `Y ~ X1 | f1` as `Y ~ X1 - 1 | f1`, and `Y ~ 1 | f1` as
        `Y ~ -1 | f1`. The name leaves out the `- 1` unless it matters, as in
        `Y ~ X1 - 1 | f1[[X2]]`.
        """
        # A fixed effect with an intercept removes the constant by itself.
        if not any(effect.intercept for effect in self.parsed.fixed_effects):
            return self.source
        fixed_effects = f" | {self.fixed_effects_key}"
        regression = self.source.removesuffix(fixed_effects).removesuffix(" - 1")
        if regression.endswith(" ~ -1"):
            regression = regression.removesuffix("-1") + "1"
        return regression + fixed_effects

    @property
    def fixed_effects_key(self) -> str | None:
        """The text of the fixed effects, equal for models that can share a batch."""
        return " + ".join(map(str, self.parsed.fixed_effects)) or None

    @property
    def is_instrumental_variable(self) -> bool:
        """Whether the formula has an instrument block."""
        return bool(self._instrument_blocks)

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
        return "1" in _terms(self.parsed, Role.Independent)

    def needs_variable_beyond_its_own_term(self, variable: str) -> bool:
        """Whether the column `variable` enters other than as a regressor itself.

        True when the dependent variable or another exogenous term, such as an
        interaction or a transform, is evaluated from `variable`.
        """
        terms = self.parsed.terms
        name = regressor_name(variable)
        return any(
            variable in input_columns(term.factors) and str(term) != name
            for term in [*terms(Role.Dependent), *terms(Role.Independent)]
        )

    def without_instruments(self) -> Formula:
        """Return the formula with the exogenous regressors only."""
        if not self.is_instrumental_variable:
            return self
        (dependent,) = _terms(self.parsed, Role.Dependent)
        return self._regression(dependent, _terms(self.parsed, Role.Independent))

    def as_first_stage(self) -> Formula:
        """Return the regression of the endogenous regressor on all instruments.

        The controls come first: they must survive collinearity selection before
        the excluded instruments.
        """
        (block,) = self._instrument_blocks
        (endogenous,) = _terms(block, Role.Dependent)
        return self._regression(
            endogenous,
            [
                *_terms(self.parsed, Role.Independent),
                *_terms(block, Role.Independent),
            ],
        )

    def _regression(self, dependent: str, regressors: list[str]) -> Formula:
        """Build a formula with the intercept and the fixed effects of this one."""
        # Each instrument block has a constant of its own, which does not count.
        constant = "1" if self.has_intercept else "0"
        slopes = [term for term in regressors if term != "1"]
        source = f"{dependent} ~ {' + '.join([constant, *slopes])}"
        if self.is_fixed_effects:
            source += f" | {self.fixed_effects_key}"
        return Formula(str(formulars.parse(source)[0]))

    def _validate(self) -> None:
        """Reject what `formulars` reads but no estimator can fit."""
        if len(self.parsed.children(Role.Dependent)):
            raise FormulaSyntaxError(
                f"`{self.source}` has an instrument block on the left-hand side. Write "
                "it among the regressors, as in `Y ~ X1 + [X2 ~ Z1]`."
            )
        dependent = _terms(self.parsed, Role.Dependent)
        if len(dependent) != 1:
            raise FormulaSyntaxError(
                f"`{self.source}` must have exactly one dependent variable; got "
                f"{dependent}. Use a formula such as `y ~ x | group`, and "
                "`sw(y1, y2) ~ x` for separate models. "
                "See https://pyfixest.org/tutorials/formula-syntax.html#basic-syntax"
            )
        if not self.is_instrumental_variable:
            return
        endogenous = [
            term
            for block in self._instrument_blocks
            for term in _terms(block, Role.Dependent)
        ]
        if len(self._instrument_blocks) > 1 or len(endogenous) != 1:
            raise FormulaSyntaxError(
                f"`{self.source}` must have a single block "
                "`[endogenous ~ instruments]` with one endogenous regressor; got "
                f"{len(self._instrument_blocks)} block(s) and the endogenous "
                f"regressors {endogenous}. "
                "See https://github.com/py-econometrics/pyfixest/issues/791"
            )
        block = self._instrument_blocks[0]
        if block.fixed_effects or any(
            len(block.children(role)) for role in (Role.Dependent, Role.Independent)
        ):
            raise FormulaSyntaxError(
                f"The instrument block of `{self.source}` can contain only one "
                "endogenous regressor and its instruments. Write fixed effects after "
                "the regressors, as in `Y ~ X1 + [X2 ~ Z1] | f1`, and do not nest "
                "blocks."
            )
        exogenous = _terms(self.parsed, Role.Independent)
        if endogenous[0] in exogenous:
            raise FormulaSyntaxError(
                f"`{endogenous[0]}` is endogenous in `{self.source}`, so it cannot "
                "also be an exogenous regressor. Remove it from the regressors "
                "outside the brackets, for example by writing `X2 + X1:X2` instead "
                "of `X1*X2`."
            )
        instruments = {*_terms(block, Role.Independent)} - {"1"}
        if not instruments:
            raise UnderDeterminedIVError(
                f"The IV system `{self.source}` is underdetermined. Supply at least "
                "one instrument for the endogenous regressor."
            )
        if instruments <= set(exogenous):
            raise IVIdentificationError(
                f"The instrument block of `{self.source}` contains only exogenous "
                "regressors. Supply an instrument with independent first-stage "
                "variation. "
                "See https://pyfixest.org/tutorials/instrumental-variables.html"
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
            One `Formula` per distinct expanded model, in expansion order (a
            one-element list when the formula has no stepwise operators).
            Parsing validates formula structure only; data evaluation and rank
            checks happen during model-matrix construction and estimation.

        Raises
        ------
        FormulaSyntaxError
            The formula is malformed or has an unsupported structure, such as
            multiple instrument blocks or more than one endogenous regressor.
        UnderDeterminedIVError
            The instrument block has no instrument (for example, `[X1 ~ 0]`).
        IVIdentificationError
            Every term on the right-hand side of the instrument block already
            appears among the exogenous regressors, leaving no independent
            instrument.

        Examples
        --------
        ```{python}
        from pyfixest.estimation.formula.parse import Formula

        formulas = Formula.parse("Y ~ X1 + csw(X2, X3) | f1")
        [formula.render() for formula in formulas]
        ```

        See Also
        --------
        [Formula](/reference/estimation.formula.parse.Formula.qmd) : Inspect a parsed formula.
        [Formula syntax](/tutorials/formula-syntax.qmd) : Write formulas for public estimation functions.
        """
        parsed = _parse(formula)
        formulas = [Formula(str(parsed[i])) for i in range(len(parsed))]
        for model in formulas:
            model._validate()
        if len({model.is_instrumental_variable for model in formulas}) > 1:
            raise FormulaSyntaxError(
                "A multiple estimation call cannot mix IV and non-IV models; got "
                f"{[model.source for model in formulas]}. Fit the IV and non-IV "
                "models in separate calls."
            )
        return formulas


def parse_offset(offset: str) -> str:
    """Return the formula that has the offset as its only column."""
    parsed = _parse(offset)
    terms = [term for term in _terms(parsed[0], Role.Independent) if term != "1"]
    source = f"{' + '.join(terms)} - 1"
    if (
        len(parsed) != 1
        or len(terms) != 1
        or str(parsed[0]) not in (f"1 + {terms[0]}", source)
    ):
        raise FormulaSyntaxError(
            f"offset={offset!r} must be one numeric expression. Pass a column or a "
            "transformation such as `log(x)`, and write a sum as `I(x1 + x2)`."
        )
    return source


def _parse(formula: str) -> formulars.Formulas:
    with suppress(SyntaxError, ValueError):
        return formulars.parse(formula)
    try:
        # The message shows one line, and `_solution` needs the whole formula.
        return formulars.parse(" ".join(formula.splitlines()))
    except (SyntaxError, ValueError) as exc:
        raise FormulaSyntaxError(f"{exc}{_solution(str(exc))}") from exc


_NOT_AVAILABLE = "Add the transformed variable to the data as a column."
# What to write instead of syntax that `formulars` rejects, by the message. The
# formula in it has a `§` where `formulars` stopped reading. The first match counts.
_SOLUTIONS = (
    (
        r"\|[^~\n]*§[^~\n]*~",
        "Write instruments in brackets among the regressors: "
        "`Y ~ X1 + [X2 ~ Z1] | f1` instead of `Y ~ X1 | f1 | X2 ~ Z1`.",
    ),
    (r"§\s*\|", "Put all fixed effects in one part, as in `Y ~ X1 | f1 + f2`."),
    (r"\|.*\^\s*§", "Write interacted fixed effects as `f1:f2` instead of `f1^f2`."),
    (
        r"[|(,+]\s*[01]§(.|\n)*invalid fixed-effect",
        "Leave out `| 0` for a model without fixed effects, and write `sw0(f1)` "
        "instead of `sw(0, f1)`.",
    ),
    (
        r"invalid fixed-effect",
        "Fixed effects are columns such as `f1`, interactions `f1:f2`, or varying "
        "slopes `f1[x]`. Write `f1 + f2 + f1:f2` instead of `f1*f2`, and add a "
        "transformed variable to the data as a column.",
    ),
    (
        r"transform `Treatment`|\bcontr§\.",
        "Write `i(f1, ref=...)` to choose the reference level; other contrasts are "
        "not available.",
    ),
    (r"transform `standardize`", "Write `scale(...)`."),
    (
        r"unknown transform `(\w+)`",
        "`{0}()` is not available in formulas. " + _NOT_AVAILABLE,
    ),
    (r"\bnp§\.(log|exp|sqrt)\(", "Write `{0}(...)` without `np.`."),
    (
        r"\b([^\W\d]\w*)§((?:\.\w+)+)\(",
        "`{0}{1}()` is not available in formulas. " + _NOT_AVAILABLE,
    ),
    (
        r"\b([^\W\d]\w*)§((?:\.\w+)+)",
        "Write a column name with a dot in backticks: `` `{0}{1}` ``.",
    ),
    (
        r"§\s*([<>]|[=!]=)",
        "Add the comparison to the data as a 0/1 column, for example "
        "`data['d'] = (data['x'] > 0).astype(int)`.",
    ),
    (
        r"\[[^\]\n]*~(.|\n)*operation is not supported",
        "Add the instrument block with `+`, as in `Y ~ X1 + [X2 ~ Z1]`. To interact "
        "the endogenous variable, add the product to the data as a column.",
    ),
    (
        r"expected a scalar value",
        "Pass a number or a quoted text, as in `i(f1, X1, ref='a')`. Insert other "
        'Python values with an f-string, as in `f"Y ~ i(f1, bin={{bins}})"`.',
    ),
    (r"§[^|\n]*%|/§/", "This operator is not available. " + _NOT_AVAILABLE),
    (r"\w +§\(", "Remove the space before `(`."),
)


def _solution(error: str) -> str:
    """Return a line that says what to write instead, if we know."""
    # The message has the line of the formula, a caret below the position, and why.
    line, caret, *reasons = [*error.split("\n"), ""]
    position = caret.find("^")
    if position < 0:
        return ""
    text = "\n".join([f"{line[:position]}§{line[position:]}", *reasons])
    for pattern, solution in _SOLUTIONS:
        if match := re.search(pattern, text):
            return "\n" + solution.format(*match.groups())
    return ""
