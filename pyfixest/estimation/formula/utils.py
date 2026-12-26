from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from typing import Any

import pandas as pd

from pyfixest.errors import (
    FeatureDeprecationError,
    FormulaSyntaxError,
    PyfixestDeprecationWarning,
)
from pyfixest.utils.dev_utils import _find_stack_level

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


def is_name(token: str) -> bool:
    """Whether a token is a quoted or an unquoted name, such as `x` or `2nd`."""
    if token[0] == "`":
        return True
    is_word = token[0] == "_" or token[0].isalnum()
    return is_word and _NUMBER.fullmatch(token) is None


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


def _preprocess(formula: str) -> str:
    formula = _preprocess_call_spacing(formula)
    formula = _preprocess_fixest_instrumental_variable(formula)
    formula = _preprocess_empty_fixed_effects(formula)
    formula = _preprocess_fixed_effect_interactions(formula)
    return _preprocess_fixest_multiple_dependents(formula)


def _preprocess_call_spacing(formula: str) -> str:
    """Write `sw (x, z)` as `sw(x, z)`, which the engine requires."""
    tokens = [token for _, token in tokenize(formula)]
    return "".join(
        token
        for before, token, after in zip(
            ["", *tokens], tokens, [*tokens[1:], ""], strict=False
        )
        if not (token.isspace() and before and is_name(before) and after == "(")
    )


def _preprocess_empty_fixed_effects(formula: str) -> str:
    """Remove `| 0` and `| 1`, which declare no fixed effects."""
    main_part, *fixed_effect_parts = split_top_level(formula, separator="|")
    return main_part if fixed_effect_parts in (["0"], ["1"]) else formula


def _preprocess_fixed_effect_interactions(formula: str) -> str:
    """Translate legacy top-level fixed-effect interactions `f1^f2` to `f1:f2`."""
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
        formula = f"sw({', '.join(dependents)}) ~ {rest}"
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
