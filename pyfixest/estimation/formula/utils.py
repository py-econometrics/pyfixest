from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

import pandas as pd

from pyfixest.errors import (
    FeatureDeprecationError,
    FormulaSyntaxError,
    PyfixestDeprecationWarning,
)
from pyfixest.utils.dev_utils import _find_stack_level

MULTIPLE_ESTIMATION_OPERATORS: Final = frozenset({"sw", "sw0", "csw", "csw0", "mvsw"})

# A quoted name, a string, `%in%`, a name, a number, white space, or any other
# single character.
_NUMBER = re.compile(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")
_TOKEN = re.compile(
    r"""`(?:``|[^`])*`|'(?:\\.|[^'])*'|"(?:\\.|[^"])*\""""
    rf"""|%in%|{_NUMBER.pattern}(?!\w)|\w+|\s+|.""",
    flags=re.DOTALL,
)


def tokenize(source: str) -> Iterator[tuple[int, str]]:
    """Yield the tokens of formula text with their positions."""
    for match in _TOKEN.finditer(source):
        yield match.start(), match.group()


def split_top_level(source: str, separator: str) -> list[str]:
    """Split formula text at separators outside brackets, quotes and strings."""
    parts: list[str] = []
    depth = start = 0
    for position, token in tokenize(source):
        if token in "([{":
            depth += 1
        elif token in ")]}":
            depth -= 1
        elif token == separator and depth == 0:
            parts.append(source[start:position].strip())
            start = position + 1
    parts.append(source[start:].strip())
    return parts


def is_name(token: str) -> bool:
    """Whether a token is a quoted or an unquoted name, such as `x` or `2nd`."""
    if token[0] == "`":
        return True
    is_word = token[0] == "_" or token[0].isalnum()
    return is_word and _NUMBER.fullmatch(token) is None


def unquote(name: str) -> str:
    """Remove the backticks of a quoted name."""
    if len(name) > 1 and name[0] == name[-1] == "`":
        return name[1:-1].replace("``", "`")
    return name


@dataclass(frozen=True, slots=True)
class VariableUses:
    """The input columns of a formula by the way it reads them.

    Attributes
    ----------
    numeric : frozenset[str]
        Columns that enter as they are: outside `C()`, and as varying slopes. A
        string column is in this set as well, as the text does not show dtypes.
    categorical : frozenset[str]
        Columns whose values are levels: inside `C()`, and as fixed effects.
    fixed_effects : frozenset[str]
        The columns that form fixed effects, which `categorical` contains too.
    """

    numeric: frozenset[str]
    categorical: frozenset[str]
    fixed_effects: frozenset[str]

    @property
    def all(self) -> frozenset[str]:
        """Every input column."""
        return self.numeric | self.categorical

    @classmethod
    def of(cls, source: str) -> VariableUses:
        """Find the input columns in the engine's canonical text."""
        uses: dict[str, set[str]] = {"numeric": set(), "levels": set(), "group": set()}
        # The function in front of each open bracket, and None for other brackets.
        functions: list[str | None] = []
        # The number of open brackets around the value of a parameter, which
        # holds no columns: `omit=[true]`.
        value_depth: int | None = None
        is_fixed_effect_part = False
        tokens = [token for _, token in tokenize(source) if not token.isspace()]
        for before, token, after in zip(
            ["", *tokens], tokens, [*tokens[1:], ""], strict=False
        ):
            if token in "([{":
                functions.append(before if token == "(" and before != "" else None)
            elif token in ")]}":
                functions.pop()
                if value_depth is not None and len(functions) < value_depth:
                    value_depth = None
            elif token == "=":
                value_depth = len(functions)
            elif token == "," and value_depth == len(functions):
                value_depth = None
            elif token == "|" and not functions:
                is_fixed_effect_part = True
            # Skip functions and the names of parameters.
            elif is_name(token) and after not in ("(", "=") and value_depth is None:
                if is_fixed_effect_part:
                    use = "numeric" if functions else "group"
                else:
                    use = "levels" if "C" in functions else "numeric"
                uses[use].add(unquote(token))
        return cls(
            numeric=frozenset(uses["numeric"]),
            categorical=frozenset(uses["levels"] | uses["group"]),
            fixed_effects=frozenset(uses["group"]),
        )


def variables_in(source: str) -> frozenset[str]:
    """Return the input columns that the engine's canonical text names."""
    return VariableUses.of(source).all


@dataclass(frozen=True, slots=True)
class Call:
    """A function call in formula text; `text` is `source[start:end]`."""

    name: str
    text: str
    start: int
    end: int


def find_calls(source: str) -> list[Call]:
    """List the function calls in formula text, nested ones included.

    Arithmetic in braces, as in `{x + z}`, is a call without a name.
    """
    calls: list[Call] = []
    # The name in front of each open bracket, None for a plain bracket.
    open_brackets: list[tuple[int, str] | None] = []
    previous: tuple[int, str] | None = None
    for start, token in tokenize(source):
        if token.isspace():
            continue
        if token in "([{":
            opened = None
            if token == "(" and previous is not None and is_name(previous[1]):
                opened = previous
            elif token == "{" and (previous is None or previous[1] != "="):
                opened = (start, "")
            open_brackets.append(opened)
        elif token in ")]}" and open_brackets:
            opened = open_brackets.pop()
            if opened is not None:
                end = start + 1
                calls.append(Call(opened[1], source[opened[0] : end], opened[0], end))
        previous = (start, token)
    return calls


def _replace_spans(source: str, replacements: set[tuple[int, int, str]]) -> str:
    """Replace the text at `(start, end)` by the third entry of each tuple."""
    for start, end, text in sorted(replacements, reverse=True):
        source = source[:start] + text + source[end:]
    return source


def convert_level_literals(source: str, convert: Callable[[str, str], str]) -> str:
    """Rewrite the numbers and Booleans that name levels in `C()` and `i()`.

    `convert(variable, literal)` returns the spelling for the variable's dtype.
    """
    replacements: set[tuple[int, int, str]] = set()
    for call in find_calls(source):
        if call.name not in ("C", "i"):
            continue
        depth = 0
        variables: list[str] = []
        parameter: str | None = None
        tokens = [(i, token) for i, token in tokenize(call.text) if not token.isspace()]
        followers = [token for _, token in tokens[1:]] + [""]
        previous = [(0, ""), *tokens]
        for (start, token), following, (sign_start, sign) in zip(
            tokens, followers, previous, strict=False
        ):
            is_literal = False
            if token in "([{":
                depth += 1
            elif token in ")]}":
                depth -= 1
            elif token == "," and depth == 1:
                parameter = None
            elif token.lower() in ("true", "false") and parameter is not None:
                is_literal = True
            elif is_name(token):
                if following == "=" and depth == 1:
                    parameter = token
                elif following != "(" and parameter is None:
                    variables.append(unquote(token))
            else:
                is_literal = token[0].isdigit() and parameter is not None
            if is_literal and parameter is not None:
                # `omit2` and the like describe the second variable.
                position = 1 if parameter.endswith("2") else 0
                if position < len(variables):
                    end = call.start + start + len(token)
                    if sign == "-":
                        start, token = sign_start, f"-{token}"
                    number = convert(variables[position], token)
                    replacements.add((call.start + start, end, number))
    return _replace_spans(source, replacements)


def split_factors(term: str) -> list[str]:
    """Split a term in the engine's spelling, such as `C(g):x`."""
    return split_top_level(term, ":")


def _get_position_of_first_parenthesis_pair(string: str) -> tuple[int, int]:
    """
    Return ``(start, end)`` indices of the content inside the first matched
    parenthesis pair, so that ``string[start:end]`` gives the inner content.

    Example: ``"sw(X1, X2)"`` → ``(3, 9)`` and ``string[3:9] == "X1, X2"``.
    """
    position_open = string.find("(")
    if position_open == -1:
        raise ValueError(f"No parenthesis in `{string}`")
    else:
        position_open += 1
    depth: int = 1
    for position in range(position_open, len(string)):
        if string[position] == "(":
            depth += 1
        elif string[position] == ")":
            depth -= 1
            if depth == 0:
                return position_open, position
    raise ValueError(
        f"Unmatched '(' in `{string}`. Close the formula operator with ')'."
    )


def _get_weights(data: pd.DataFrame, weights: str) -> pd.Series:
    w = data[weights]
    try:
        w = pd.to_numeric(w, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"The weights column {weights!r} must be numeric; got dtype {w.dtype}. "
            "Correct the values or pass a numeric column to weights."
        ) from exc
    negative = w < 0
    if negative.any():
        raise ValueError(
            f"The weights column {weights!r} must have only non-negative values. "
            f"Found {int(negative.sum())} negative values. Check the weight calculation."
        )
    return w


class _MultipleEstimationType(Enum):
    sw = "sequential stepwise"
    csw = "cumulative stepwise"
    sw0 = "sequential stepwise with zero step"
    csw0 = "cumulative stepwise with zero step"
    mvsw = "multiverse stepwise"


# Matches an operator call such as `csw(X1, X2)`, also when a space precedes the
# parenthesis (`csw (X1, X2)`) or the arguments span lines.
_MULTIPLE_ESTIMATION_PATTERN = re.compile(
    rf"\b({'|'.join(me.name for me in _MultipleEstimationType)})\b\s*\(.+\)",
    flags=re.DOTALL,
)


def _preprocess(formula: str) -> str:
    formula = _preprocess_fixest_instrumental_variable(formula)
    formula = _preprocess_fixed_effect_interactions(formula)
    formula = _preprocess_fixest_multiple_dependents(formula)
    return formula


def _preprocess_fixed_effect_interactions(formula: str) -> str:
    """Translate legacy top-level fixed-effect interactions to Formulaic syntax."""
    parts = split_top_level(formula, separator="|")
    if len(parts) < 2:
        return formula

    fixed_effect_parts = split_top_level(parts[1], separator="^")
    if len(fixed_effect_parts) == 1:
        return formula

    formula_old = formula
    parts[1] = ":".join(fixed_effect_parts)
    formula = " | ".join(parts)
    warnings.warn(
        "The `^` operator for fixed-effect interactions is deprecated and will "
        "throw an error in a future version. "
        f"Instead of `{formula_old}` use `{formula}`",
        PyfixestDeprecationWarning,
        stacklevel=_find_stack_level(),
    )
    return formula


def _count_formula_tildes(part: str) -> int:
    """Count formula `~` operators outside quoted names and strings."""
    return sum(token == "~" for _, token in tokenize(part))


def _preprocess_fixest_instrumental_variable(formula: str) -> str:
    """Convert legacy IV syntax after rejecting misplaced instrument blocks.

    ``Y ~ X1 | f1 | X2 ~ Z2`` becomes ``Y ~ X1 + [X2 ~ Z2] | f1``.
    Bracketed instrument blocks belong only in the first formula part.
    """
    main_part, *fixef_iv_parts = split_top_level(formula, separator="|")
    supported = "Use `Y ~ X1 + [X2 ~ Z1] | f1` or `Y ~ X1 | f1 | X2 ~ Z1`."
    iv_tilde_counts = [_count_formula_tildes(part) for part in fixef_iv_parts]
    if not any(iv_tilde_counts):
        return formula

    iv_part = fixef_iv_parts[-1]
    iv_sides = split_top_level(iv_part, separator="~")
    too_many_formula_parts = len(fixef_iv_parts) > 2
    iv_before_final_part = any(iv_tilde_counts[:-1])
    iv_lacks_single_tilde = iv_tilde_counts[-1] != 1
    iv_lacks_two_top_level_sides = len(iv_sides) != 2
    iv_has_empty_side = not all(iv_sides)

    if too_many_formula_parts:
        reason = (
            "Legacy IV syntax allows only the main formula, optional fixed effects, "
            "and one IV part."
        )
    elif iv_before_final_part:
        reason = "The legacy IV part must come last, after any fixed effects."
    elif iv_lacks_single_tilde:
        reason = "The IV part must contain exactly one formula-level `~`."
    elif iv_lacks_two_top_level_sides:
        reason = (
            "The legacy IV separator `~` must be outside brackets. "
            "Bracketed IV syntax belongs before `|`, alongside the regressors."
        )
    elif iv_has_empty_side:
        reason = "Specify endogenous regressors before `~` and instruments after it."
    else:
        reason = None

    if reason is not None:
        raise FormulaSyntaxError(reason + " " + supported)

    formula_old = formula
    formula = f"{main_part} + [{iv_part}]"
    if len(fixef_iv_parts) == 2:
        fixed_effects_part = fixef_iv_parts[0]
        formula = f"{formula} | {fixed_effects_part}"
    warnings.warn(
        "The fixest-style syntax for instrumental variable regressions is deprecated and will throw an error in a future version. "
        f"Instead of `{formula_old}` use `{formula}`",
        PyfixestDeprecationWarning,
        stacklevel=_find_stack_level(),
    )
    return formula


def _preprocess_fixest_multiple_dependents(formula: str) -> str:
    """Convert multiple dependent variables to multiple estimation syntax.
    Y + Y2 ~ X1 + X2 will be converted to sw(Y, Y2) ~ X1 + X2.
    """
    if "~" not in formula:
        raise FormulaSyntaxError(
            f"Formula must contain '~'; got {formula!r}. Use a formula such as "
            "'y ~ x | group'. See https://pyfixest.org/tutorials/formula-syntax.html#basic-syntax"
        )
    dependent, rest = re.split(r"\s*~\s*", formula, maxsplit=1)
    # Only a top-level `+` separates dependents: `I(Y + Y2)` is a single
    # transformed dependent, not two.
    dependents = split_top_level(dependent, separator="+")
    if len(dependents) > 1:
        formula_old = formula
        formula = f"{_MultipleEstimationType.sw.name}({', '.join(dependents)}) ~ {rest}"
        warnings.warn(
            "Specifying multiple dependent variables with `+` is deprecated and will throw an error in a future version. "
            f"Instead of `{formula_old}` use `{formula}`",
            PyfixestDeprecationWarning,
            stacklevel=_find_stack_level(),
        )
    return formula


def reject_context(context: Any) -> None:
    """Raise for `context=`: formulas cannot call Python functions any more."""
    if context is not None:
        raise FeatureDeprecationError(
            "The `context` argument is no longer supported: formulas can only use "
            "columns of `data` and the built-in transformations. Add the "
            "transformed variable to `data` before estimation, for example "
            "`data['x_t'] = my_function(data['x'])`, and use `x_t` in the formula."
        )
