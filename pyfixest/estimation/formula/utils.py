from __future__ import annotations

import re
import warnings
from enum import Enum
from typing import Any

import pandas as pd

from pyfixest.errors import (
    FeatureDeprecationError,
    FormulaSyntaxError,
    PyfixestDeprecationWarning,
)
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
    _reject_tilde_after_first_part(formula)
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


def _reject_tilde_after_first_part(formula: str) -> None:
    """Raise for `~` after a `|`, as in fixest's `Y ~ X1 | f1 | X2 ~ Z1`."""
    for part in _str_split_by_sep(formula, separator="|")[1:]:
        if "~" in part:
            raise FormulaSyntaxError(
                f"Only fixed effects can follow `|`, but `{part}` contains `~`. "
                "Write instruments in brackets among the regressors: "
                "`Y ~ X1 + [X2 ~ Z1] | f1` instead of `Y ~ X1 | f1 | X2 ~ Z1`."
            )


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


def reject_context(context: Any) -> None:
    """Raise for `context=`: formulas cannot call Python functions any more."""
    if context is not None:
        raise FeatureDeprecationError(
            "The `context` argument is no longer supported: formulas can only use "
            "columns of `data` and the built-in transformations. Add the "
            "transformed variable to `data` before estimation, for example "
            "`data['x_t'] = my_function(data['x'])`, and use `x_t` in the formula."
        )
