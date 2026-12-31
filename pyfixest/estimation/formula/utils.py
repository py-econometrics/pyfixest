from __future__ import annotations

from typing import Any

import pandas as pd

from pyfixest.errors import FeatureDeprecationError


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


def reject_context(context: Any) -> None:
    """Raise for `context=`: formulas cannot call Python functions any more."""
    if context is not None:
        raise FeatureDeprecationError(
            "The `context` argument is no longer supported: formulas can only use "
            "columns of `data` and the built-in transformations. Add the "
            "transformed variable to `data` before estimation, for example "
            "`data['x_t'] = my_function(data['x'])`, and use `x_t` in the formula."
        )
