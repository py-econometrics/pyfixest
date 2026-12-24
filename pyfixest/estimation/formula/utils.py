from __future__ import annotations

import re
import unicodedata
import warnings
from collections.abc import Mapping
from enum import Enum
from typing import Any

import pandas as pd
from formulaic.parser.algos import tokenize
from formulaic.parser.types import Token
from formulaic.utils.context import capture_context as _capture_context

from pyfixest.errors import FormulaSyntaxError, PyfixestDeprecationWarning
from pyfixest.utils.dev_utils import _find_stack_level


def _str_split_by_sep(string: str, separator: str = "+") -> list[str]:
    """
    Split on top-level *separator*, skipping any occurrences nested inside
    brackets. The main use-case is splitting formula terms on ``+`` without
    breaking apart multi-estimation operators like ``sw(a, b + c)`` or
    Formulaic multistage expressions like ``[x ~ z1 + z2]``.
    """
    args: list[str] = []
    depth = 0
    current: list[str] = []
    for c in string:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == separator and depth == 0:
            args.append("".join(current).strip())
            current = []
            continue
        current.append(c)
    args.append("".join(current).strip())
    return args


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
    parts = _str_split_by_sep(formula, separator="|")
    if len(parts) < 2:
        return formula

    fixed_effect_parts = _str_split_by_sep(parts[1], separator="^")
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
    """Count formula ``~`` operators, excluding Python expressions and names."""
    count = 0
    for token in tokenize(part):
        if token.kind is Token.Kind.OPERATOR:
            count += token.token.count("~")
        elif token.kind is Token.Kind.PYTHON and _MULTIPLE_ESTIMATION_PATTERN.fullmatch(
            token.token
        ):
            start, end = _get_position_of_first_parenthesis_pair(token.token)
            count += _count_formula_tildes(token.token[start:end])
    return count


def _preprocess_fixest_instrumental_variable(formula: str) -> str:
    """Convert legacy IV syntax after rejecting misplaced instrument blocks.

    ``Y ~ X1 | f1 | X2 ~ Z2`` becomes ``Y ~ X1 + [X2 ~ Z2] | f1``.
    Bracketed instrument blocks belong only in the first formula part.
    """
    main_part, *fixef_iv_parts = _str_split_by_sep(formula, separator="|")
    supported = "Use `Y ~ X1 + [X2 ~ Z1] | f1` or `Y ~ X1 | f1 | X2 ~ Z1`."
    iv_tilde_counts = [_count_formula_tildes(part) for part in fixef_iv_parts]
    if not any(iv_tilde_counts):
        return formula

    iv_part = fixef_iv_parts[-1]
    iv_sides = _str_split_by_sep(iv_part, separator="~")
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
    dependents = _str_split_by_sep(dependent, separator="+")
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


def capture_context(
    context: int | Mapping[str, Any], *expressions: str | None
) -> dict[str, Any]:
    """
    Explicitly capture the context to be used by subsequent formula
    materialisations.

    The result binds each name to its current value, so that a fitted model
    keeps its names when the caller rebinds them, and does not keep the
    caller's frame alive.

    Parameters
    ----------
    context: Union[int, Mapping[str, Any]]
        The context from which variables (and custom transforms/etc)
        should be inherited.

        When specified as an integer, it is interpreted as a frame offset
        from the caller's frame. Since we use this function in the context
        of a library, we need to account for the extra frames, hence
        we add 2 to the context (one for this and one for the frame the
        function is being called in).

        Otherwise, a mapping from variable name to value is expected.

        When nesting in a library, and attempting to capture user-context,
        make sure you account for the extra frames introduced by your wrappers.

    expressions: str | None
        The formula and the other expressions to evaluate. When specified, only
        the names that occur in them are captured from a frame: a fitted model
        would otherwise keep all objects of the caller alive, earlier fitted
        models included.

    Returns
    -------
    dict[str, Any]
        The context that should be later passed to the Formulaic materialization
        procedure like: `.get_model_matrix(..., context=<this object>)`.
    """
    if not isinstance(context, int):
        return {**context}
    # formulaic's `_capture_context` returns `None` when frame introspection
    # fails; callers rely on an empty mapping (not None) for "no context".
    captured = _capture_context(context + 2) or {}
    if not expressions:
        return {**captured}
    # Python looks up an identifier in its normalized spelling. `\w` misses the
    # combining marks that an identifier can contain.
    text = unicodedata.normalize("NFKC", " ".join(map(str, expressions)))
    names = re.findall(r"(?:\w|[^\x00-\x7f\s])+", text)
    return {name: captured[name] for name in names if name in captured}
