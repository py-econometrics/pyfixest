"""Point from formula syntax that the engine rejects to syntax that it reads."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import Final

from pyfixest.estimation.formula.utils import (
    MULTIPLE_ESTIMATION_OPERATORS,
    _replace_spans,
    find_calls,
    is_name,
    split_top_level,
    tokenize,
    unquote,
)

_FUNCTIONS: Final = (
    *("log", "exp", "sqrt", "pow", "add", "sub", "mul", "div"),
    *("center", "scale", "poly", "C", "i", "I"),
)
_SYNTAX_URL: Final = "https://pyfixest.org/tutorials/formula-syntax.html"
_NUMPY_CALL: Final = re.compile(r"\bnp\.(\w+)(?=\()")
_OTHER_NUMPY_NAMES: Final = {"power": "pow"}
_TREATMENT: Final = re.compile(
    r"(?:contr\.treatment|Treatment)(?:\((?:\s*(?:base|reference)\s*=)?(.*)\))?",
    flags=re.DOTALL,
)
_UNAVAILABLE: Final = (
    (
        r"\b(?:bs|cr|cs|cc)\s*\(",
        "The splines bs(), cr(), cs() and cc() are not available. A basis computed "
        "beforehand and added to `data` gives the same fit, but "
        "`predict(newdata=)` then needs the same columns, computed with the knots "
        "of the estimation data.",
    ),
    (
        r"\bcontr\.|\b(?:Sum|Helmert|Poly|Diff)\(",
        "Only treatment contrasts are available: `C(g, ref='b')` sets the reference "
        "level. Add the columns of other contrasts to `data`.",
    ),
    (
        r"\bC\(.*\blevels\s*=",
        "`C()` has no argument `levels`. Set the order in the data, for example "
        "`data['g'] = pd.Categorical(data['g'], categories=['b', 'a'])`. The first "
        "category is the reference level.",
    ),
    (
        r"\bstandardize\s*\(",
        "`standardize(x)` is not available. `scale(x)` gives the same fit. It "
        "divides by the standard deviation with n - 1 instead of n, so its "
        "coefficient is larger by the factor sqrt(n / (n - 1)).",
    ),
    (
        r"\b(?:list|range)\s*\(",
        "A formula cannot call list() or range(). Insert the levels with an "
        "f-string: `f\"y ~ i(g, bin={{'low': {list(range(5))}}})\"`.",
    ),
    (r"%in%", "The operator `%in%` is not available. Write `x %in% g` as `g + g:x`."),
)


def syntax_hint(source: str, *, parses: Callable[[str], bool]) -> str:
    """Say how to write a formula that the engine rejected.

    Only a formula with the same fit that pyfixest can parse, as `parses`
    tells, is suggested. Other formulas get general advice if they call an
    unknown function or compare values, and an empty text otherwise.
    """
    rewritten = _rewrite(source)
    if rewritten != source and _reads_the_same(source) and parses(rewritten):
        return f"Use `{rewritten}` instead. See {_SYNTAX_URL}"
    for pattern, advice in _UNAVAILABLE:
        if re.search(pattern, source):
            return f"{advice} See {_SYNTAX_URL}"
    known = {*_FUNCTIONS, *MULTIPLE_ESTIMATION_OPERATORS, ""}
    unknown = {call.name for call in find_calls(source)} - known
    if unknown or re.search(r"[<>!]|==", source) or _NUMPY_CALL.search(source):
        return (
            f"Formulas can only call {', '.join(_FUNCTIONS[:-1])} and "
            f"{_FUNCTIONS[-1]}. Add the transformed variable to `data` before "
            "estimation, for example `data['x_t'] = my_function(data['x'])`, and "
            f"use `x_t` in the formula. See {_SYNTAX_URL}"
        )
    return ""


def _quoted_and_other_text(source: str) -> list[str]:
    """Cut the text into quoted names, strings, and the text between them."""
    parts = [""]
    for _, token in tokenize(source):
        if token[0] in "`'\"":
            parts += [token, ""]
        else:
            parts[-1] += token
    return [part for part in parts if part]


def _reads_the_same(source: str) -> bool:
    """Whether a call reads the same without its prefix `np.`.

    Not if a quoted name spells the call, as in ``np.log(x) + `np.log(x)` ``:
    earlier versions took both for one column. And not if the call holds `^`,
    which is a power to the engine and a bitwise operator to numpy.
    """
    parts = _quoted_and_other_text(source)
    other = "".join(part for part in parts if part[0] not in "`'\"")
    if any(part[0] == "`" and unquote(part) in other for part in parts):
        return False
    return not any(
        source[: call.start].endswith("np.") and "^" in call.text
        for call in find_calls(source)
    )


def _with_names_in_backticks(source: str) -> str:
    """Write `Q('my var')` as `` `my var` ``."""
    replacements = set()
    for call in find_calls(source):
        tokens = [token for _, token in tokenize(call.text) if not token.isspace()]
        if call.name == "Q" and len(tokens) == 4 and tokens[2][0] in "'\"":
            name = ast.literal_eval(tokens[2]).replace("`", "``")
            replacements.add((call.start, call.end, f"`{name}`"))
    return _replace_spans(source, replacements)


def _with_reference_levels(source: str) -> str:
    """Write `C(g, Treatment('b'))` as `C(g, ref='b')`."""
    replacements = set()
    for call in find_calls(source):
        variable, *options = split_top_level(
            call.text[call.text.find("(") + 1 : -1], ","
        )
        if call.name != "C" or len(options) != 1:
            continue
        if (treatment := _TREATMENT.fullmatch(options[0])) is not None:
            level = (treatment[1] or "").strip()
            text = f"C({variable}, ref={level})" if level else f"C({variable})"
            replacements.add((call.start, call.end, text))
    return _replace_spans(source, replacements)


def _without_in_operator(source: str) -> str:
    """Write the term `x %in% g` of two names as `g + g:x`."""
    tokens = [(i, token) for i, token in tokenize(source) if not token.isspace()]
    replacements = set()
    for k in range(1, len(tokens) - 1):
        (start, name), (_, operator), (last, group) = tokens[k - 1 : k + 2]
        before = tokens[k - 2][1] if k > 1 else "~"
        after = tokens[k + 2][1] if k + 2 < len(tokens) else "+"
        if (
            operator == "%in%"
            and is_name(name)
            and is_name(group)
            and before in "~+(,|"
            and after in "+-),|"
        ):
            replacements.add((start, last + len(group), f"{group} + {group}:{name}"))
    return _replace_spans(source, replacements)


def _rewrite(source: str) -> str:
    """Write a formula with the syntax that the engine reads.

    Covers the prefix `np.`, `Q()`, treatment contrasts, `%in%`, and the
    operators between fixed effects.
    """
    source = _with_names_in_backticks(source)
    source = _with_reference_levels(source)
    source = _without_in_operator(source)
    source = "".join(
        token
        if token[0] in "`'\""
        else _NUMPY_CALL.sub(lambda m: _OTHER_NUMPY_NAMES.get(m[1], m[1]), token)
        for token in _quoted_and_other_text(source)
    )
    regressors, *fixed_effects = split_top_level(source, "|")
    if len(fixed_effects) != 1:
        return source
    effects: list[str] = []
    for effect in split_top_level(fixed_effects[0], "+"):
        # Brackets may hold a sum: `(f + g)/h` is `f + g + f:g:h`.
        is_simple = "(" not in effect
        if is_simple and len(crossed := split_top_level(effect, "*")) == 2:
            effects += [*crossed, ":".join(crossed)]
        elif is_simple and len(nested := split_top_level(effect, "/")) == 2:
            effects += [nested[0], ":".join(nested)]
        elif effect not in ("0", "1"):
            # A first step without fixed effects
            effects.append(re.sub(r"^(c?sw)\(\s*[01]\s*,\s*", r"\g<1>0(", effect))
    return " | ".join([regressors, " + ".join(effects)] if effects else [regressors])
