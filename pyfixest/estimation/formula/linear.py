"""OLS and IV specifications parsed and materialized by formula."""

from __future__ import annotations

import re
from dataclasses import dataclass

import formula

from pyfixest.errors import FormulaSyntaxError


def split_top_level(source: str, separator: str) -> list[str]:
    """Split formula structure without splitting quoted names or nested calls."""
    parts: list[str] = []
    start = 0
    stack: list[str] = []
    quote = ""
    escaped = False
    for index, char in enumerate(source):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\" and quote != "`":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "\"'`":
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or {"(": ")", "[": "]", "{": "}"}[stack.pop()] != char:
                raise FormulaSyntaxError("Unbalanced brackets in formula.")
        elif char == separator and not stack:
            parts.append(source[start:index].strip())
            start = index + 1
    if quote or stack:
        raise FormulaSyntaxError("Unterminated quote or bracket in formula.")
    parts.append(source[start:].strip())
    return parts


_QUOTED = re.compile(r'''`(?:``|[^`])*`|'(?:\\.|[^'])*'|"(?:\\.|[^"])*"''')
_NO_INTERCEPT = re.compile(r"\s*-\s*1$")
# A ``0`` or ``1`` fixed-effect part, possibly from an expanded ``csw0()`` step.
_EMPTY = re.compile(r"\(*\s*[01]\s*\)*")


def _terms(rhs: str) -> tuple[list[str], bool]:
    """Split a canonical right-hand side into its terms and intercept.

    Canonical formulas write a present intercept as the term ``1`` and an
    absent one as a trailing ``- 1`` (``-1`` alone for an empty side).
    """
    rhs = rhs.strip()
    if rhs == "-1":
        return [], False
    terms = split_top_level(_NO_INTERCEPT.sub("", rhs), "+")
    return [term for term in terms if term not in ("1", "")], "1" in terms


def _rhs(terms: list[str], intercept: bool) -> str:
    """Render terms in the canonical convention that `_terms` reads back."""
    if intercept:
        return " + ".join(["1", *terms])
    return f"{' + '.join(terms)} - 1" if terms else "-1"


def categorical_calls(source: str) -> list[str]:
    """Find C() calls, ignoring quoted column names and string arguments."""
    tokens = re.finditer(
        r"""`(?:``|[^`])*`|'(?:\\.|[^'])*'|"(?:\\.|[^"])*"|\bC\s*\(|[()]""", source
    )
    start = None
    depth = 0
    calls = []
    for token in tokens:
        value = token.group()
        if value.startswith("C"):
            if start is None:
                start = token.start()
            depth += 1
        elif start is not None and value == "(":
            depth += 1
        elif start is not None and value == ")":
            depth -= 1
            if depth == 0:
                calls.append(source[start : token.end()])
                start = None
    return calls


@dataclass(frozen=True, slots=True)
class LinearFormula:
    """One expanded OLS or IV specification in canonical formula terms.

    ``exogenous`` keeps the canonical intercept markers of the main equation
    and never repeats the endogenous variable. ``instruments`` holds only the
    excluded-instrument terms, because the main equation sets the intercept
    of both IV stages.
    """

    dependent: str
    exogenous: str
    fixed_effects_key: str | None = None
    endogenous: str | None = None
    instruments: str | None = None

    @property
    def is_instrumental_variable(self) -> bool:
        """Whether a first-stage equation was supplied."""
        return self.endogenous is not None

    @property
    def is_fixed_effects(self) -> bool:
        """Whether a fixed-effect expression was supplied."""
        return self.fixed_effects_key is not None

    @property
    def has_varying_slopes(self) -> bool:
        """Whether any fixed effect carries varying slopes."""
        return "[" in _QUOTED.sub("", self.fixed_effects_key or "")

    @property
    def absorbs_intercept(self) -> bool:
        """Whether at least one effect includes group intercepts."""
        return (
            any(
                "[[" not in _QUOTED.sub("", term)
                for term in split_top_level(self.fixed_effects_key, "+")
            )
            if self.fixed_effects_key
            else False
        )

    @property
    def source(self) -> str:
        """Render the whole model, IV block included, for one native fit."""
        rhs = self.exogenous
        if self.endogenous is not None:
            rhs += f" + [{self.endogenous} ~ {self.instruments}]"
        result = f"{self.dependent} ~ {rhs}"
        if self.fixed_effects_key is not None:
            result += f" | {self.fixed_effects_key}"
        return result

    def render(self) -> str:
        """Render the user-facing model label including its IV block."""
        rhs = self.exogenous
        if self.absorbs_intercept:
            # Fixed effects absorb the intercept, so the label omits it.
            rhs = " + ".join(_terms(rhs)[0]) or "1"
        if self.endogenous is not None:
            rhs += f" + [{self.endogenous} ~ {self.instruments}]"
        result = f"{self.dependent} ~ {rhs}"
        if self.fixed_effects_key is not None:
            result += f" | {self.fixed_effects_key}"
        return result

    def as_first_stage(self) -> LinearFormula:
        """Regress the endogenous variable on included and excluded instruments."""
        if self.endogenous is None or self.instruments is None:
            raise TypeError("Not an instrumental variable specification.")
        included, intercept = _terms(self.exogenous)
        excluded, _ = _terms(self.instruments)
        terms = included + [term for term in excluded if term not in included]
        return LinearFormula(
            dependent=self.endogenous,
            exogenous=_rhs(terms, intercept),
            fixed_effects_key=self.fixed_effects_key,
        )

    @classmethod
    def parse(cls, source: str) -> list[LinearFormula]:
        """Expand pyfixest's multiple-estimation syntax, then parse each step natively.

        pyfixest retains steps that repeat a model so the runner can warn
        about them; native expansion deduplicates those steps.
        """
        from pyfixest.estimation.formula.parse import _expand_all_multiple_estimation

        pipe_parts = split_top_level(source, "|")
        sides = split_top_level(pipe_parts[0], "~")
        if len(sides) == 2:
            responses = split_top_level(sides[0], "+")
            if len(responses) > 1:
                pipe_parts[0] = f"sw({', '.join(responses)}) ~ {sides[1]}"
                source = " | ".join(pipe_parts)
        result = []
        for expanded in _expand_all_multiple_estimation(source):
            native = _to_native_syntax(expanded)
            try:
                formulas = formula.parse(native)
            except (SyntaxError, ValueError) as error:
                raise FormulaSyntaxError(str(error)) from error
            result.extend(cls._from_canonical(str(step)) for step in formulas)
        return result

    @classmethod
    def _from_canonical(cls, source: str) -> LinearFormula:
        """Separate one expanded native formula into its regression roles."""
        parts = split_top_level(source, "|")
        fixed_effects = parts[1] if len(parts) == 2 else None
        dependent, rhs = split_top_level(parts[0], "~")
        terms, intercept = _terms(rhs)
        blocks = [term for term in terms if term.startswith("[")]
        exogenous = [term for term in terms if not term.startswith("[")]
        endogenous = instruments = None
        if len(blocks) > 1:
            raise FormulaSyntaxError(
                "Only one instrumental-variable block is supported."
            )
        if blocks:
            block = blocks[0][1:-1]
            if len(split_top_level(block, "|")) > 1:
                raise FormulaSyntaxError(
                    "Fixed effects inside the IV block are not supported; add them "
                    "to the main formula."
                )
            endogenous, block_rhs = split_top_level(block, "~")
            excluded, _ = _terms(block_rhs)
            if any(term.startswith("[") for term in excluded):
                raise FormulaSyntaxError("Nested IV blocks are not supported.")
            # The main formula sets the intercept of both stages.
            instruments = " + ".join(excluded) or "1"
            # A regressor repeating the endogenous variable is the same model.
            repeated, _ = _terms(endogenous)
            exogenous = [term for term in exogenous if term not in repeated]
        return cls(
            dependent,
            _rhs(exogenous, intercept),
            fixed_effects,
            endogenous,
            instruments,
        )


def _to_native_syntax(source: str) -> str:
    """Translate fixest-only syntax and reject syntax the engine lacks.

    The native parser reads bracketed IV blocks, but not fixest's IV pipe or
    a ``0``/``1`` fixed-effect part.
    """
    parts = split_top_level(source, "|")
    for part in parts[1:]:
        unquoted_part = _QUOTED.sub("", part)
        if "[" in unquoted_part and "~" in unquoted_part:
            raise FormulaSyntaxError(
                "Bracketed IV syntax belongs before the fixed-effects pipe."
            )
    if len(parts) > 2 and len(split_top_level(parts[1], "~")) > 1:
        raise FormulaSyntaxError("The IV equation must be the final pipe part.")
    if len(parts) > 3:
        raise FormulaSyntaxError("A formula may contain at most three pipe parts.")
    if len(parts) == 3 and len(split_top_level(parts[-1], "~")) != 2:
        raise FormulaSyntaxError("The IV equation must be the final pipe part.")
    main = split_top_level(parts[0], "~")
    if len(main) != 2 or not all(main):
        raise FormulaSyntaxError("Specify a response and regressors separated by '~'.")
    dependent, rhs = main
    if len(parts) > 1 and len(split_top_level(parts[-1], "~")) > 1:
        iv = split_top_level(parts.pop(), "~")
        if len(iv) != 2 or not all(iv):
            raise FormulaSyntaxError(
                "Specify one endogenous expression and instruments."
            )
        rhs = f"{rhs} + [{iv[0]} ~ {iv[1]}]"
    fixed_effects = parts[1] if len(parts) == 2 else None
    if re.search(r"\bi\s*\(", _QUOTED.sub("", source)):
        raise NotImplementedError(
            "i() is not supported by the formula engine yet; use C() for categorical terms."
        )
    result = f"{dependent} ~ {rhs}"
    if fixed_effects is not None and _EMPTY.fullmatch(fixed_effects) is None:
        result += f" | {fixed_effects}"
    return result
