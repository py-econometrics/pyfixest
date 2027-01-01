from __future__ import annotations

from typing import Any

from pyfixest.errors import FeatureDeprecationError


def reject_context(context: Any) -> None:
    """Raise for `context=`: formulas cannot call Python functions any more."""
    if context is not None:
        raise FeatureDeprecationError(
            "The `context` argument is no longer supported: formulas can only use "
            "columns of `data` and the built-in transformations. Add the "
            "transformed variable to `data` before estimation, for example "
            "`data['x_t'] = my_function(data['x'])`, and use `x_t` in the formula."
        )
