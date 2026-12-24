"""Name design-matrix columns the way the user wrote their terms.

The engine rewrites terms: `i(g, x)` becomes `C(g):x`, `poly(x, 2)` becomes
`poly(x, degree=2, raw=false)`, and the factors of an interaction are sorted.
pyfixest keeps its coefficient names (`g::b:x`, `poly(x, 2)[1]`, `x:g[T.b]`),
so this module remembers the written terms and maps the engine's columns back.
It is needed only until the engine exports how a term was written.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from operator import itemgetter

import formulars as engine

from pyfixest.estimation.formula.utils import (
    MULTIPLE_ESTIMATION_OPERATORS,
    Call,
    _replace_spans,
    find_calls,
    is_name,
    split_factors,
    split_top_level,
    tokenize,
    unquote,
    variables_in,
)

INTERCEPT = "Intercept"


@dataclass(frozen=True, slots=True)
class _WrittenFactor:
    """One operand of a written product.

    Attributes
    ----------
    factors : tuple[str, ...]
        The factors the engine makes of it, in written order. Only `i()` with
        two variables has more than one.
    text : str
        The operand as the user wrote it.
    function : str or None
        The function it calls: empty for arithmetic in braces, None for a name.
    """

    factors: tuple[str, ...]
    text: str
    function: str | None

    @property
    def is_indicator(self) -> bool:
        """Whether it is a call of `i()`."""
        return self.function == "i"


@dataclass(frozen=True, slots=True)
class WrittenTerms:
    """The products of a formula, such as `x:g` or `i(g, x)`, as written."""

    products: tuple[tuple[_WrittenFactor, ...], ...]

    @classmethod
    def from_formula(cls, source: str) -> WrittenTerms:
        """Collect the products of formula text, which may hold stepwise calls."""
        calls = {
            call.start: call
            for call in find_calls(source)
            if call.name not in MULTIPLE_ESTIMATION_OPERATORS
        }
        products: list[tuple[_WrittenFactor, ...]] = []
        current: list[_WrittenFactor] = []
        next_position = resume_at = 0
        for start, token in tokenize(source):
            if start < resume_at or token.isspace():
                continue
            if start in calls:
                current.insert(next_position, _written_call(calls[start]))
                next_position += 1
                resume_at = calls[start].end
            elif is_name(token):
                name = token if token.startswith("`") else unquote(token)
                current.insert(
                    next_position,
                    _WrittenFactor((_canonical_name(name),), unquote(name), None),
                )
                next_position += 1
            elif token not in ":*/":
                if current:
                    products.append(tuple(current))
                current = []
                next_position = 0
        if current:
            products.append(tuple(current))
        return cls(products=tuple(products))

    def second_variables_read_as_levels(self) -> Iterator[tuple[str, frozenset[str]]]:
        """Find `i(g, x, ref2=1)`, whose option turns `x` into a factor.

        Yields the second argument, unless it is marked as a factor by `C()`,
        and its variables.
        """
        for written in chain.from_iterable(self.products):
            if not written.is_indicator or len(written.factors) < 2:
                continue
            _, second, *options = _arguments(written.text)
            if not second.startswith("C(") and any(
                re.match(r"\w+2\s*=", option) for option in options
            ):
                yield second, variables_in(written.factors[1])

    def _match(
        self, factors: Sequence[str]
    ) -> list[tuple[_WrittenFactor, tuple[str, ...]]]:
        """Pair the engine's factors of one term with the written operands.

        A product with exactly these factors wins over a larger one, as
        `g * x` is for its main effect `g`. Operators that distribute, as in
        `csw(x, z):g`, leave no product with all factors; the operands are then
        taken in the order in which they first occur.
        """
        everything = tuple(
            dict.fromkeys(factor for product in self.products for factor in product)
        )
        for only_exact in (True, False):
            for treats_name_as_categorical in (False, True):
                for product in self.products:
                    matched = _match_product(
                        product, factors, loose=treats_name_as_categorical
                    )
                    if matched is not None and (
                        not only_exact or len(matched) == len(product)
                    ):
                        return matched
        matched = _match_product(everything, factors, loose=True)
        if matched is not None:
            return matched
        return [(_WrittenFactor((f,), f, None), (f,)) for f in factors]

    def count_factors(self, canonical: str) -> int:
        """Count the factors of one term, where `i(g, x)` counts as one."""
        return len(self._match(split_factors(canonical)))

    def term(self, canonical: str) -> str:
        """Return the engine's text of one term as the user wrote it."""
        factors = split_factors(canonical)
        # A name keeps its quotes here, unlike in the label of a column.
        return ":".join(
            written.factors[0]
            if written.factors and unquote(written.factors[0]) == written.text
            else written.text
            for written, _ in self._match(factors)
        )

    def label_columns(
        self,
        columns: Iterable[engine.FormulaColumn],
        *,
        count_levels: Callable[[str], int],
        parsed_text_by_fitted: Mapping[str, str],
    ) -> tuple[list[engine.FormulaColumn], list[str], list[str]]:
        """Order and name the columns of one role, and list those from `i()`.

        The engine varies the first factor of an interaction fastest. fixest
        varies the second one of `i(g, h)` fastest, and so does pyfixest.

        Parameters
        ----------
        columns : Iterable[formula.FormulaColumn]
            Columns in the engine's order.
        count_levels : Callable[[str], int]
            Returns the number of observed levels of a categorical input. A
            factor that lacks a level in its term is named `g[T.b]`, a complete
            one `g[b]`.
        parsed_text_by_fitted : Mapping[str, str]
            The text a call had in the parsed formula, by its text in the fitted
            one, where the spelling of a level depends on the dtype.
        """
        columns = list(columns)
        parsed = [factors_of(column, parsed_text_by_fitted) for column in columns]
        labels, from_i, order = self._label(parsed, count_levels)
        return [columns[i] for i in order], [labels[i] for i in order], from_i

    def levels_left_out(
        self,
        term: engine.FittedTerm,
        *,
        levels_of: Callable[[str], Iterable[object]],
        parsed_text_by_fitted: Mapping[str, str],
    ) -> tuple[str, list[object]] | None:
        """Find the levels that `i(g, x)` lacks, as the first one in `x + i(g, x)`.

        Returns the written call and the levels of its first variable. A level
        that the user leaves out is not listed.
        """
        if not term.columns:
            return None
        columns = [factors_of(c, parsed_text_by_fitted) for c in term.columns]
        texts = [factor.text for factor in columns[0]]
        for written, (text, *_) in self._match(texts):
            position = texts.index(text)
            group = columns[0][position]
            if not written.is_indicator or len(written.factors) < 2:
                continue
            call = term.columns[0].contributions[position].factor.call
            if group.variable is None or call is None or "omit" in call.parameters:
                continue
            levels = dict.fromkeys(levels_of(group.variable))
            bins = call.parameters.get("bin")
            for new, old in (bins if isinstance(bins, dict) else {}).items():
                binned = old if isinstance(old, list) else [old]
                levels = dict.fromkeys([*(k for k in levels if k not in binned), new])
            kept = {factors[position].key for factors in columns}
            missing = [level for level in levels if level not in kept]
            if missing:
                return written.text, missing
        return None

    def _label(
        self, parsed: Sequence[list[_FittedFactor]], count_levels: Callable[[str], int]
    ) -> tuple[list[str], list[str], list[int]]:
        """Return the labels, those from `i()`, and the order of the columns."""
        keys_in_term: dict[tuple[str, ...], dict[str, set]] = {}
        for factors in parsed:
            keys = keys_in_term.setdefault(tuple(f.text for f in factors), {})
            for factor in factors:
                keys.setdefault(factor.text, set()).add(factor.key)

        labels: list[str] = []
        from_i: list[str] = []
        level_pairs: dict[tuple[str, ...], dict[int, tuple[object, object]]] = {}
        for position, factors in enumerate(parsed):
            if not factors:
                labels.append(INTERCEPT)
                continue
            by_text = {factor.text: factor for factor in factors}
            keys = keys_in_term[tuple(by_text)]
            parts: list[str] = []
            is_from_i = False
            for written, texts in self._match(list(by_text)):
                is_from_i |= written.is_indicator
                group, slope = (by_text[text] for text in (texts[0], texts[-1]))
                if (
                    len(texts) == len(factors) == 2
                    and slope.variable is not None
                    and (group.variable is not None or written.is_indicator)
                ):
                    first, second = (by_text[text].key for text in texts)
                    level_pairs.setdefault(texts, {})[position] = (first, second)
                for text in texts:
                    factor = by_text[text]
                    is_group = written.is_indicator and text == texts[0]
                    if factor.variable is None:
                        name = written.text
                        if written.is_indicator:
                            # The group is the first argument, the slope the second.
                            name = unquote(_arguments(name)[0 if is_group else 1])
                        name = name.removeprefix("{").removesuffix("}")
                        if is_group:
                            parts.append(f"{name}::{factor.key}")
                        else:
                            parts.append(
                                name if factor.key is None else f"{name}[{factor.key}]"
                            )
                    elif written.is_indicator:
                        parts.append(f"{factor.variable}::{factor.key}")
                    else:
                        is_reduced = len(keys[text]) < count_levels(factor.variable)
                        mark = "T." if is_reduced else ""
                        parts.append(f"{written.text}[{mark}{factor.key}]")
            labels.append(":".join(parts))
            if is_from_i:
                from_i.append(labels[-1])
        order = list(range(len(parsed)))
        for pairs in level_pairs.values():
            start = min(pairs)
            order[start : start + len(pairs)] = _by_first_level(pairs)
        return labels, from_i, order


@dataclass(frozen=True, slots=True)
class _FittedFactor:
    text: str
    # The input column of a categorical encoding, None for any other factor.
    variable: str | None
    # The level or component the column stands for, None for a single column.
    key: object


def repeated_factor(source: str) -> tuple[str, str] | None:
    """Find a product such as `i(g, x):x`, which the engine reads as `i(g, x)`.

    Returns the product and the variable that two of its operands share. The
    engine keeps one of two equal factors, also where a function hides that
    they are equal. A shared indicator, as in `i(g, x):i(g, z)`, is no repeat:
    its square is itself.

    The engine expands brackets and stepwise calls, so it is asked for the
    products of the formula with a name in place of every call.
    """
    operands: dict[str, _WrittenFactor] = {}
    names: dict[str, str] = {}
    replacements: set[tuple[int, int, str]] = set()
    resume_at = 0
    for call in sorted(find_calls(source), key=lambda call: call.start):
        if call.start < resume_at or call.name in MULTIPLE_ESTIMATION_OPERATORS:
            continue
        resume_at = call.end
        written = _written_call(call)
        name = names.setdefault(written.text, f"__operand_{len(names)}__")
        operands[name] = written
        replacements.add((call.start, call.end, name))
    if not operands:
        return None
    for model in engine.parse(_replace_spans(source, replacements)):
        product: list[_WrittenFactor] = []
        for _, token in [*tokenize(split_top_level(str(model), "|")[0]), (0, "+")]:
            if is_name(token):
                product.append(
                    operands.get(token) or _WrittenFactor((token,), token, None)
                )
            elif token != ":" and not token.isspace():
                seen: dict[str, _WrittenFactor] = {}
                for written in product:
                    for factor in written.factors:
                        other = seen.setdefault(factor, written)
                        if (
                            other is not written
                            and not factor.startswith("C(")
                            and (other.function or written.function)
                        ):
                            return ":".join(w.text for w in product), factor
                product = []
    return None


def _by_first_level(pairs: Mapping[int, tuple[object, object]]) -> list[int]:
    """Sort column positions by the first of their two levels."""
    first_levels: dict[object, list[object]] = {}
    for first, second in pairs.values():
        first_levels.setdefault(second, []).append(first)
    # The longest list has the levels that others lack, such as the reference.
    ranked = dict.fromkeys(
        level
        for levels in sorted(first_levels.values(), key=len, reverse=True)
        for level in levels
    )
    rank = {level: position for position, level in enumerate(ranked)}
    return sorted(pairs, key=lambda position: rank[pairs[position][0]])


def categorical_input(factor: engine.Factor) -> str | None:
    """Name the input of a `C()` encoding; None for any other factor."""
    if factor.call is None or factor.call.name != "C":
        return None
    return factor.call.inputs[0].column


def term_key(factors: Iterable[str]) -> frozenset[str]:
    """Identify a term by its factors, with `g` and `C(g)` as the same factor.

    The engine writes a string column `g` as `C(g)` once it is fitted, which can
    also change the order of the factors.
    """
    return frozenset(
        factor[2:-1] if factor.startswith("C(") and "," not in factor else factor
        for factor in factors
    )


def fitted_term(column: engine.FormulaColumn) -> frozenset[str]:
    """Return the factors of a column's term in the engine's fitted spelling."""
    return frozenset(factor.text for factor in factors_of(column, {}))


def factors_of(
    column: engine.FormulaColumn, parsed_text_by_fitted: Mapping[str, str]
) -> list[_FittedFactor]:
    """Split a column's name into its factors.

    The engine exports the factors as objects without their text, so the text
    is cut out of the column name, as in ``C(g)[`b`]:x``.
    """
    contributions = column.contributions
    if not contributions:
        return []
    texts = split_top_level(column.data.name, ":")
    factors = []
    for text, contribution in zip(texts, contributions, strict=True):
        if contribution.key is not None:
            text = text[: -len(_bracketed_suffix(text))]
        factors.append(
            _FittedFactor(
                text=parsed_text_by_fitted.get(text, text),
                variable=categorical_input(contribution.factor),
                key=contribution.key,
            )
        )
    return factors


def _bracketed_suffix(text: str) -> str:
    """Return the last top-level `[...]` of a factor's column name."""
    depth = 0
    opened_at = len(text)
    for start, token in tokenize(text):
        if token in "([{":
            if depth == 0 and token == "[":
                opened_at = start
            depth += 1
        elif token in ")]}":
            depth -= 1
    return text[opened_at:]


def _match_product(
    product: Sequence[_WrittenFactor], factors: Sequence[str], *, loose: bool
) -> list[tuple[_WrittenFactor, tuple[str, ...]]] | None:
    """Cover `factors` with operands of `product`, or return None.

    The engine writes a bare string column `g` as `C(g)` once it is fitted.
    With `loose`, the written `g` therefore also stands for `C(g)`. Operands
    may share an indicator, which the engine keeps once: `i(g, x):i(g, z)`.
    """
    remaining = list(factors)
    indicators: set[str] = set()
    matched = []
    # `i(g, x)` comes before `x`, which would otherwise take its second factor.
    for position, written in sorted(
        enumerate(product), key=lambda item: -len(item[1].factors)
    ):
        texts = []
        for factor in written.factors:
            options = (factor, f"C({factor})") if loose else (factor,)
            found = next(
                (o for o in options if o in remaining or o in indicators), None
            )
            if found is None:
                break
            texts.append(found)
        else:
            matched.append((position, written, tuple(texts)))
            remaining = [factor for factor in remaining if factor not in texts]
            indicators.update(text for text in texts if text.startswith("C("))
    if remaining or not matched:
        return None
    return [
        (written, texts) for _, written, texts in sorted(matched, key=itemgetter(0))
    ]


def _written_call(call: Call) -> _WrittenFactor:
    """Ask the engine which factors one written call stands for."""
    try:
        canonical = str(engine.parse(f"y ~ {call.text} - 1")[0])
    except SyntaxError:
        return _WrittenFactor((call.text,), call.text, call.name)
    term = split_top_level(canonical, "~")[1].removesuffix(" - 1")
    factors = split_factors(term)
    if len(factors) > 1:
        # The engine sorts the two variables of `i()`; restore their order.
        first = variables_in(str(engine.parse(f"{_arguments(call.text)[0]} - 1")[0]))
        factors.sort(key=lambda factor: variables_in(factor) != first)
    return _WrittenFactor(tuple(factors), _normalized(call.text), call.name)


def _arguments(call: str) -> list[str]:
    """Return the arguments of a written call."""
    return split_top_level(call[call.index("(") + 1 : -1], ",")


def _canonical_name(name: str) -> str:
    """Spell a name as the engine does, which quotes only where it must."""
    if not name.startswith("`"):
        return name
    try:
        return str(engine.parse(f"{name} - 1")[0]).removesuffix(" - 1")
    except SyntaxError:
        return name


def _normalized(call: str) -> str:
    """Normalize the spacing of a call, so that equal calls have equal names."""
    if call.startswith("{"):
        return "{" + _normalized(call[1:-1].strip()) + "}"
    try:
        return ast.unparse(ast.parse(call, mode="eval"))
    except SyntaxError:
        return call
