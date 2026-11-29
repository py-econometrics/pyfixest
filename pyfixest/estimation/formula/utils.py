from __future__ import annotations

import re
import warnings
from enum import Enum

import pandas as pd
from formulaic.parser.algos import tokenize
from formulaic.parser.types import Token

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
            "Bracketed IV syntax belongs before `|`, alongside the covariates."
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


_UNSUPPORTED_LHS_OPERATOR_PATTERN = re.compile(r"^(sw0|csw|csw0|mvsw|c)\s*\(")
_SW_CALL_PATTERN = re.compile(r"^sw\s*\(")
_LHS_SYNTAX_HINT = (
    "Use `sw(Y, Y2)` for multiple dependent variables and "
    "`I(...)` for dependent-variable arithmetic, for example `I(Y - 1)`."
)
_SW_TOP_LEVEL_ERROR = (
    "`sw()` must be the entire left-hand side, with one dependent-variable "
    "expression per argument. " + _LHS_SYNTAX_HINT
)


def _validate_single_dependent(dependent: str) -> None:
    """Reject unsupported LHS operators and bare formula algebra on one dependent variable."""
    expression = dependent.strip()
    if match := _UNSUPPORTED_LHS_OPERATOR_PATTERN.match(expression):
        raise FormulaSyntaxError(
            f"`{match.group(1)}()` is not supported on the left-hand side. "
            + _LHS_SYNTAX_HINT
        )
    if _SW_CALL_PATTERN.match(expression):
        raise FormulaSyntaxError(_SW_TOP_LEVEL_ERROR)

    tokens = list(tokenize(expression))
    if not tokens or any(
        token.kind in (Token.Kind.OPERATOR, Token.Kind.VALUE) for token in tokens
    ):
        raise FormulaSyntaxError(
            f"Invalid dependent expression `{dependent}`: bare formula operators "
            "and constant dependent variables are not supported on the left-hand side. "
            + _LHS_SYNTAX_HINT
        )
    if any(
        token.kind is Token.Kind.PYTHON
        and _MULTIPLE_ESTIMATION_PATTERN.search(token.token)
        for token in tokens
    ):
        raise FormulaSyntaxError(
            "Stepwise operators cannot be nested inside a dependent-variable "
            "transform. " + _LHS_SYNTAX_HINT
        )


def _preprocess_fixest_multiple_dependents(formula: str) -> str:
    """Validate the dependent variables and convert them to multiple estimation syntax.

    Each dependent-variable expression is checked for unsupported operators.
    Y + Y2 ~ X1 + X2 will be converted to sw(Y, Y2) ~ X1 + X2.
    """
    if "~" not in formula:
        raise FormulaSyntaxError(
            f"Formula must contain '~'; got {formula!r}. Use a formula such as "
            "'y ~ x | group'. See https://pyfixest.org/tutorials/formula-syntax.html#basic-syntax"
        )
    dependent, rest = re.split(r"\s*~\s*", formula, maxsplit=1)
    expression = dependent.strip()
    if not expression:
        return formula
    if _SW_CALL_PATTERN.match(expression):
        try:
            start, end = _get_position_of_first_parenthesis_pair(string=expression)
        except ValueError:
            # Unbalanced parentheses: leave the error to Formulaic's parser.
            return formula
        if end != len(expression) - 1:
            raise FormulaSyntaxError(_SW_TOP_LEVEL_ERROR)
        for argument in _str_split_by_sep(string=expression[start:end], separator=","):
            _validate_single_dependent(argument)
        return formula

    # Only a top-level `+` separates dependents: `I(Y + Y2)` is a single
    # transformed dependent, not two.
    dependents = _str_split_by_sep(dependent, separator="+")
    for part in dependents:
        _validate_single_dependent(part)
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
