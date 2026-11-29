"""Model specifications parsed by the `formula` engine."""

from __future__ import annotations

import re
from dataclasses import dataclass

import formula

from pyfixest.errors import FormulaSyntaxError

# A quoted name, a string argument, or any other single character.
_TOKEN = re.compile(
    r"""`(?:``|[^`])*`|'(?:\\.|[^'])*'|"(?:\\.|[^"])*"|.""", flags=re.DOTALL
)


def split_top_level(source: str, separator: str) -> list[str]:
    """Split canonical formula text at separators outside quotes and brackets."""
    parts: list[str] = []
    depth = start = 0
    for token in _TOKEN.finditer(source):
        text = token.group()
        if text in "([{":
            depth += 1
        elif text in ")]}":
            depth -= 1
        elif text == separator and depth == 0:
            parts.append(source[start : token.start()].strip())
            start = token.end()
    parts.append(source[start:].strip())
    return parts


# A quoted name, or an identifier.
_NAME = re.compile(r"`((?:``|[^`])*)`|[^\W\d]\w*")


def mentioned_names(source: str) -> set[str]:
    """Return every name in formula text that can refer to a data column.

    The set also holds function names and words inside string arguments; it
    only has to contain each column the formula reads.
    """
    return {
        match.group() if match.group(1) is None else match.group(1).replace("``", "`")
        for match in _NAME.finditer(source)
    }


def _has_bracket(source: str) -> bool:
    """Whether a `[` occurs outside quotes, strings, and call arguments.

    A list argument such as `C(f, keep=[1, 2])` is not an IV block or a
    varying slope.
    """
    depth = 0
    for token in _TOKEN.finditer(source):
        text = token.group()
        if text in "({":
            depth += 1
        elif text in ")}":
            depth -= 1
        elif text == "[" and depth == 0:
            return True
    return False


@dataclass(frozen=True, slots=True)
class Formula:
    """One expanded model in the canonical spelling of the `formula` engine.

    The engine owns the grammar: stepwise expansion, intercept handling,
    `i()`, IV blocks, and fixed effects. This class keeps the canonical text
    of one expanded model and reads from it the three facts the estimation
    plan needs before any data are materialized.

    Examples
    --------
    ```{python}
    from pyfixest.estimation.formula.parse import Formula

    [str(step) for step in Formula.parse("Y ~ X1 + sw(X2, Z1) | f1")]
    ```
    """

    source: str

    @classmethod
    def parse(cls, source: str) -> list[Formula]:
        """Expand multiple-estimation syntax into one specification per model."""
        try:
            return [cls(str(step)) for step in formula.parse(source)]
        except SyntaxError as error:
            raise FormulaSyntaxError(str(error)) from error

    def __str__(self) -> str:
        return self.source

    def render(self) -> str:
        """Return the model label, which is the engine's canonical formula."""
        return self.source

    @property
    def fixed_effects_key(self) -> str | None:
        """The canonical fixed-effect part, or None without fixed effects."""
        parts = split_top_level(self.source, "|")
        return parts[1] if len(parts) == 2 else None

    @property
    def is_fixed_effects(self) -> bool:
        """Whether a fixed-effect part was supplied."""
        return self.fixed_effects_key is not None

    @property
    def has_varying_slopes(self) -> bool:
        """Whether any fixed effect carries varying slopes, as in `f[x]`."""
        return _has_bracket(self.fixed_effects_key or "")

    @property
    def is_instrumental_variable(self) -> bool:
        """Whether the regressors contain a bracketed first-stage formula."""
        return _has_bracket(split_top_level(self.source, "|")[0])
