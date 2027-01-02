"""Model formulas, which `formulars` parses and expands."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

import formulars
from formulars import Role

from pyfixest.errors import (
    FormulaSyntaxError,
    IVIdentificationError,
    UnderDeterminedIVError,
)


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
        return any(
            variable in term.input_names
            and [factor.column for factor in term.factors] != [variable]
            for term in [*terms(Role.Dependent), *terms(Role.Independent)]
        )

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
                "outside the brackets, for example by writing `X1 + X1:X2` instead "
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
        [formula.source for formula in formulas]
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


def column_term(name: str) -> str:
    """Return the formula that has the column `name` of the data as its column."""
    escaped = name.replace("`", "``")
    return str(formulars.parse_term(f"`{escaped}`"))


def parse_offset(offset: str) -> str:
    """Return the formula that has the value of `offset` as its column."""
    try:
        return str(formulars.parse_term(offset))
    except SyntaxError as exc:
        raise FormulaSyntaxError(
            f"offset={offset!r} must be one numeric expression. Pass a column or a "
            "transformation such as `log(x)`, write a sum as `I(x1 + x2)`, and put a "
            "name with spaces or other special characters in backticks."
            f"\n{exc.msg}{_solution(offset, exc)}"
        ) from exc


def _parse(formula: str) -> formulars.Formulas:
    try:
        return formulars.parse(formula)
    except SyntaxError as exc:
        raise FormulaSyntaxError(f"{exc.msg}{_solution(formula, exc)}") from exc


_NOT_AVAILABLE = "Add the transformed variable to the data as a column."
# What to write instead of syntax that `formulars` rejects, by the message. The
# formula in it has a `§` where `formulars` stopped reading. The first match counts.
_SOLUTIONS = (
    (
        r"\|[^~\n]*§[^~\n]*~",
        "Write instruments in brackets among the regressors: "
        "`Y ~ X1 + [X2 ~ Z1] | f1` instead of `Y ~ X1 | f1 | X2 ~ Z1`.",
    ),
    (
        r"§\s*\|(.|\n)*expected a formula operator or end of input",
        "Put all fixed effects in one part, as in `Y ~ X1 | f1 + f2`.",
    ),
    (r"\|.*\^\s*§", "Write interacted fixed effects as `f1:f2` instead of `f1^f2`."),
    (
        r"[|(,+]\s*[01]§(.|\n)*invalid fixed-effect",
        "Leave out `| 0` for a model without fixed effects, and write `sw0(f1)` "
        "instead of `sw(0, f1)`.",
    ),
    (
        r"transform `Treatment`|\bcontr§\.",
        "Write `C(f1, ref=...)` to choose the reference level; other contrasts are "
        "not available.",
    ),
    (
        r"unexpected keywords for transform `C`: .*\blevels\b",
        "Write `C(f1, ref=...)` to choose the reference level. To set the order of all "
        "levels, make the column a pandas `Categorical`.",
    ),
    (
        r"must contain an arithmetic operation",
        "Write `X1` instead of `I(X1)`, or `I(X1**2)` for its square.",
    ),
    (
        r"unknown transform `(\w+)`",
        "`{0}()` is not available in formulas. " + _NOT_AVAILABLE,
    ),
    (
        r"\bnp§\.(abs|exp|log|log1p|log2|log10|sqrt)\(",
        "Write `{0}(...)` without `np.`.",
    ),
    (
        r"\b([^\W\d]\w*)§((?:\.\w+)+)\(",
        "`{0}{1}()` is not available in formulas. " + _NOT_AVAILABLE,
    ),
    (
        r"\b([^\W\d]\w*)§((?:\.\w+)+)",
        "Write a column name with a dot in backticks: `` `{0}{1}` ``.",
    ),
    (
        r"invalid fixed-effect",
        "Fixed effects are columns such as `f1`, interactions `f1:f2`, or varying "
        "slopes `f1[x]`. Write `f1 + f2 + f1:f2` instead of `f1*f2`, and add a "
        "transformed variable to the data as a column.",
    ),
    (
        r"§\s*([<>]|[=!]=)",
        "Add the comparison to the data as a column that keeps missing values, for "
        "example `data['d'] = (data['x'] > 0).where(data['x'].notna())`.",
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
    (r"^[^|§]*§%in%", "Write `C(f1)/X1` instead of `X1 %in% C(f1)`."),
    (r"§[^|\n]*%|/§/", "This operator is not available. " + _NOT_AVAILABLE),
    (r"\w +§\(", "Remove the space before `(`."),
)


def _solution(formula: str, error: SyntaxError) -> str:
    """Return a line that says what to write instead, if we know."""
    assert error.lineno is not None and error.offset is not None
    lines = formula.split("\n")
    line = lines[error.lineno - 1]
    before = " ".join([*lines[: error.lineno - 1], line[: error.offset - 1]])
    after = " ".join([line[error.offset - 1 :], *lines[error.lineno :]])
    for pattern, solution in _SOLUTIONS:
        if match := re.search(pattern, f"{before}§{after}\n{error.msg}"):
            return "\n" + solution.format(*match.groups())
    return ""
