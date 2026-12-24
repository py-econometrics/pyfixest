"""Model formulas, parsed by the `formulars` engine.

The engine owns the grammar: stepwise expansion, operators, transformations,
instrument blocks and fixed effects. It exports an unfitted formula only as
text, so `Formula` reads the facts pyfixest needs before it sees any data from
the engine's canonical spelling.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace

import formulars as engine

from pyfixest.errors import (
    FormulaSyntaxError,
    IVIdentificationError,
    UnderDeterminedIVError,
)
from pyfixest.estimation.formula.labels import WrittenTerms, repeated_factor
from pyfixest.estimation.formula.syntax_hints import syntax_hint
from pyfixest.estimation.formula.utils import (
    MULTIPLE_ESTIMATION_OPERATORS,
    _preprocess,
    find_calls,
    split_top_level,
    tokenize,
    unquote,
    variables_in,
)
from pyfixest.utils.dev_utils import _find_stack_level


def split_terms(source: str) -> list[str]:
    """Split one side of a canonical formula into its terms.

    The canonical spelling lists terms with `+` and marks a missing intercept
    with a final `- 1`, or with `-1` where there are no terms.
    """
    source = source.removesuffix("-1").removesuffix("- 1").strip()
    return [term for term in split_top_level(source, "+") if term]


def _reject_repeated_stepwise_calls(formula: str) -> None:
    """Reject `sw(x, z) + sw(x, z)`, which has two readings.

    fixest varies equal calls together. The engine fits every combination.
    """
    calls = Counter(
        "".join(token for _, token in tokenize(call.text) if not token.isspace())
        for call in find_calls(formula)
        if call.name in MULTIPLE_ESTIMATION_OPERATORS
    )
    repeated = next((call for call, n in calls.items() if n > 1), None)
    if repeated is not None:
        raise FormulaSyntaxError(
            f"The formula contains `{repeated}` more than once. Put the terms that "
            "change together into one call, such as `sw(x + w:x, z + w:z)`, or fit "
            "each model with a formula of its own."
        )


def _count_steps(formula: str) -> int | None:
    """Count the models that the stepwise calls ask for; None if calls are nested."""
    calls = [
        call
        for call in find_calls(formula)
        if call.name in MULTIPLE_ESTIMATION_OPERATORS
    ]
    n_models, end = 1, 0
    for call in sorted(calls, key=lambda call: call.start):
        if call.start < end:
            return None
        end = call.end
        n_steps = len(split_top_level(call.text[call.text.index("(") + 1 : -1], ","))
        with_empty_step = call.name.endswith("0")
        n_models *= 2**n_steps if call.name == "mvsw" else n_steps + with_empty_step
    return n_models


def _reject_empty_bins(formula: str) -> None:
    """Reject `i(g, bin={})`, which the engine reads as `i(g)`."""
    for call in find_calls(formula):
        arguments = split_top_level(call.text[call.text.find("(") + 1 : -1], ",")
        if call.name in ("i", "C") and any(
            re.fullmatch(r"bin2?\s*=\s*\{\s*\}", argument) for argument in arguments
        ):
            raise FormulaSyntaxError(
                f"The binning of `{call.text}` is empty. Map each new level to the "
                "values it bins, as in {'low': ['a', 'b']}."
            )


def _parses(formula: str) -> bool:
    """Whether pyfixest reads a formula, with all its own checks."""
    try:
        Formula.parse(formula)
    except (FormulaSyntaxError, IVIdentificationError, UnderDeterminedIVError):
        return False
    return True


def _with_main_effects_first(source: str, written_terms: WrittenTerms) -> str:
    """Order the regressors by their number of factors, as pyfixest reports them.

    The engine keeps the written order. `i(g, x)` counts as one factor.
    """
    *dependent, right = split_top_level(source, "~")
    regressors, *fixed_effects = split_top_level(right, "|")
    terms = sorted(
        split_terms(regressors),
        key=lambda term: (
            1 if term.startswith("[") else written_terms.count_factors(term)
        ),
    )
    if not terms:
        return source
    ordered = " + ".join(terms) + ("" if "1" in terms else " - 1")
    return " | ".join([" ~ ".join([*dependent, ordered]), *fixed_effects])


def _has_varying_slopes(fixed_effect: str) -> bool:
    return fixed_effect.endswith("]")


@dataclass(frozen=True, slots=True, repr=False)
class Formula:
    r"""
    One model of a formula, in the canonical spelling of the `formulars` engine.

    Use `parse()` instead of calling the class directly. It expands the
    multiple estimation operators (`sw`, `sw0`, `csw`, `csw0`, `mvsw`) into one
    `Formula` per model. This is an internal API. Formulas are written as
    strings and passed to `feols()`. See the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd).

    Attributes
    ----------
    source : str
        The engine's canonical text, which identifies the model.
    first_stage_of : Formula or None
        The IV formula, if this formula is its first stage.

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
    written_terms: WrittenTerms = field(compare=False)
    first_stage_of: Formula | None = None

    def __post_init__(self) -> None:
        if self.n_dependent_terms > 1:
            raise FormulaSyntaxError(
                "Formula must have exactly one term on the left hand side. "
                f"Received {split_terms(self._sides[0])}. "
                "Use one dependent expression or use sw(y1, y2) for separate models."
            )
        if self._instrument_blocks:
            self._validate_instrumental_variable_specification()

    def _validate_instrumental_variable_specification(self) -> None:
        blocks = self._instrument_blocks
        if len(blocks) > 1:
            raise FormulaSyntaxError(
                "Multiple instrument blocks are not supported. "
                "Use a single `[endogenous ~ instruments]` block. "
                f"Received {len(blocks)} instrument blocks:\n {self.source}"
            )
        endogenous, instruments = self.endogenous, self.instruments
        if len(endogenous) > 1:
            raise FormulaSyntaxError(
                "Multiple endogenous regressors are currently not supported. "
                f"The instrument block contains {endogenous}. "
                "Use a single endogenous regressor in [endogenous ~ instruments]. "
                "See https://github.com/py-econometrics/pyfixest/issues/791"
            )
        if len(endogenous) > len(instruments):
            raise UnderDeterminedIVError(
                "The IV system is underdetermined. "
                f"Found {len(endogenous)} endogenous regressors and "
                f"{len(instruments)} instruments. Supply at least one "
                "instrument per endogenous regressor."
            )
        # Redundant instruments are allowed if an excluded instrument remains.
        if not set(instruments).difference(self.exogenous):
            raise IVIdentificationError(
                "The right-hand side of the instrument block contains only exogenous regressors "
                f"{instruments}. "
                "Supply an instrument with independent first-stage variation. "
                "See https://pyfixest.org/tutorials/instrumental-variables.html"
            )

    def __repr__(self) -> str:
        return self.render()

    @property
    def _sides(self) -> tuple[str, str]:
        """The dependent variable and everything right of `~`.

        The engine writes `0 ~ x`, which has no dependent variable, as `x`.
        """
        sides = split_top_level(self.source, "~")
        return (sides[0], sides[1]) if len(sides) == 2 else ("", sides[0])

    @property
    def _regressor_part(self) -> str:
        return split_top_level(self._sides[1], "|")[0]

    @property
    def _instrument_blocks(self) -> list[str]:
        return [
            term[1:-1]
            for term in split_terms(self._regressor_part)
            if term.startswith("[")
        ]

    def render(self) -> str:
        """Render an expanded formula in the user's spelling of its terms.

        This is the readable public model name. Distinct parsed formulas render
        to distinct strings, so the rendered text also identifies models and
        fixed-effect groups internally.
        """
        write = self.written_terms.term
        exogenous = [write(term) for term in self.exogenous]
        if self.has_intercept and not self.absorbs_intercept:
            exogenous.insert(0, "1")
        elif not exogenous:
            exogenous = ["1" if self.absorbs_intercept else "0"]
        elif not self.absorbs_intercept:
            exogenous.insert(0, "0")
        dependent = split_terms(self._sides[0])
        result = f"{write(dependent[0]) if dependent else '0'} ~ "
        result += " + ".join(exogenous)
        if self.is_instrumental_variable:
            endogenous = " + ".join(write(term) for term in self.endogenous)
            instruments = " + ".join(write(term) for term in self.instruments)
            result += f" + [{endogenous} ~ {instruments}]"
        if self.is_fixed_effects:
            result += " | " + " + ".join(self.fixed_effects)
        return result

    @property
    def is_instrumental_variable(self) -> bool:
        """Whether the formula has an instrument block."""
        return bool(self._instrument_blocks)

    @property
    def fixed_effects(self) -> list[str]:
        """The fixed effects, as in `["f1", "f2[z]"]`."""
        parts = split_top_level(self._sides[1], "|")
        return split_terms(parts[1]) if len(parts) == 2 else []

    @property
    def is_fixed_effects(self) -> bool:
        """Whether the formula has fixed effects."""
        return bool(self.fixed_effects)

    @property
    def fixed_effects_key(self) -> str | None:
        """The text of the fixed effects, equal for all models of a batch."""
        return " + ".join(self.fixed_effects) or None

    @property
    def absorbs_intercept(self) -> bool:
        """Whether any fixed effect supplies group-specific intercepts.

        Ordinary fixed effects such as `firm`, and effects with varying slopes
        and intercepts, such as `firm[z]`, absorb the model constant. Effects
        with slopes only, such as `firm[[z]]`, do not.
        """
        return any(not effect.endswith("]]") for effect in self.fixed_effects)

    @property
    def has_varying_slopes(self) -> bool:
        """Whether any fixed effect has varying slopes, as in `f1[z]`."""
        return any(_has_varying_slopes(effect) for effect in self.fixed_effects)

    @property
    def n_dependent_terms(self) -> int:
        """Number of terms on the left-hand side; `0 ~ x` has none."""
        return len(split_terms(self._sides[0]))

    @property
    def has_intercept(self) -> bool:
        """Whether the exogenous regressors include the intercept term."""
        return "1" in split_terms(self._regressor_part)

    @property
    def exogenous(self) -> list[str]:
        """The exogenous regressors without the intercept."""
        return [
            term
            for term in split_terms(self._regressor_part)
            if term != "1"
            and not term.startswith("[")
            and not (self._instrument_blocks and term in self.endogenous)
        ]

    @property
    def endogenous(self) -> list[str]:
        """The endogenous regressors of an IV formula."""
        return split_terms(split_top_level(self._instrument_blocks[0], "~")[0])

    @property
    def instruments(self) -> list[str]:
        """The instruments of an IV formula without the intercept.

        The main formula sets the intercept of both stages.
        """
        terms = split_terms(split_top_level(self._instrument_blocks[0], "~")[1])
        return [term for term in terms if term != "1"]

    def needs_variable_beyond_its_own_term(self, variable: str) -> bool:
        """Whether `variable` enters other than as the regressor `variable`.

        True when the dependent variable or another exogenous term, such as an
        interaction or a transform, is evaluated from `variable`.
        """
        others = [term for term in self.exogenous if unquote(term) != variable]
        return any(
            variable in variables_in(term)
            for term in [*others, *split_terms(self._sides[0])]
        )

    def _with_regressors(self, dependent: str, regressors: list[str]) -> Formula:
        """Regress `dependent` on other terms, with this formula's intercept."""
        source = f"{dependent} ~ {' + '.join(regressors) or '1'}"
        if not self.has_intercept:
            source += " - 1"
        if self.is_fixed_effects:
            source += f" | {self.fixed_effects_key}"
        return Formula(str(engine.parse(source)[0]), self.written_terms)

    def as_second_stage(self) -> Formula:
        """Return the model without its instrument block.

        The endogenous regressor is an ordinary regressor of the result. A
        formula without an instrument block is returned unchanged.
        """
        if not self.is_instrumental_variable:
            return self
        return self._with_regressors(
            self._sides[0], [*self.exogenous, *self.endogenous]
        )

    def as_first_stage(self) -> Formula:
        """Return the OLS formula of an IV first stage.

        Its design consists of the controls of the second stage, with the same
        encoding, and the excluded instruments, see `FittedSample.columns_of()`.
        """
        if not self.is_instrumental_variable:
            raise TypeError(
                "The formula has no instrument block, so it has no first stage."
            )
        return replace(
            self._with_regressors(
                self.endogenous[0],
                list(dict.fromkeys([*self.exogenous, *self.instruments])),
            ),
            first_stage_of=self,
        )

    @property
    def fitted_sources(self) -> list[str]:
        """The formulas the engine fits to build the design of this model."""
        model = self.first_stage_of or self
        sources = [model.as_second_stage().source]
        if model.is_instrumental_variable:
            sources.append(model.as_first_stage().source)
        return sources

    @classmethod
    def parse(cls, formula: str) -> list[Formula]:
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
            One `Formula` per expanded model, in expansion order (a one-element
            list when the formula has no stepwise operators). Parsing validates
            formula structure only; data evaluation and rank checks happen
            during model-matrix construction and estimation.

        Raises
        ------
        FormulaSyntaxError
            The formula is malformed or has an unsupported structure, such as
            multiple instrument blocks or more than one endogenous regressor.
        UnderDeterminedIVError
            The instrument block has fewer terms on its right-hand side than
            endogenous regressors (for example, `[X1 ~ 0]`).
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
        [Formula](/reference/estimation.formula.parse.Formula.qmd) : Inspect formula stages and fixed-effect terms.
        [Formula syntax](/tutorials/formula-syntax.qmd) : Write formulas for public estimation functions.
        """
        formula = _preprocess(formula)
        _reject_repeated_stepwise_calls(formula)
        _reject_empty_bins(formula)
        try:
            parsed = engine.parse(formula)
        except SyntaxError as exc:
            hint = syntax_hint(formula, parses=_parses)
            message = f"{exc}\n{hint}".rstrip()
            raise FormulaSyntaxError(message) from exc
        if len(parsed) < (_count_steps(formula) or 0):
            # The engine identifies a model by its set of terms.
            warnings.warn(
                "Several multiple estimation steps have the same terms; only one "
                "model is returned for each of them. Steps that list the same terms "
                "in another order, as in `sw(a + b, b + a)`, are one model, with "
                "the order of the first step.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )
        written_terms = WrittenTerms.from_formula(formula)
        if (repeated := repeated_factor(formula)) is not None:
            product, factor = repeated
            raise FormulaSyntaxError(
                f"`{product}` multiplies `{factor}` by itself, and only one of two "
                "equal factors of a product is kept. Write the power as one factor, "
                "such as `I(x ** 2)` or `i(g, I(x ** 2))`."
            )
        formulas = [
            Formula(_with_main_effects_first(str(model), written_terms), written_terms)
            for model in parsed
        ]
        if len({f.is_instrumental_variable for f in formulas}) > 1:
            iv = [f.render() for f in formulas if f.is_instrumental_variable]
            non_iv = [f.render() for f in formulas if not f.is_instrumental_variable]
            raise FormulaSyntaxError(
                "A multiple estimation call cannot mix IV and non-IV "
                f"models. IV: {iv}; non-IV: {non_iv}. Fit the IV and "
                "non-IV models in separate calls."
            )
        return formulas
