"""The `C()` operator of model formulas."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable
from typing import Any

import pandas as pd
from formulaic import FactorValues
from formulaic.transforms import C

from pyfixest.estimation.formula.transforms.factor_interaction import (
    unwrap_factor_values,
)
from pyfixest.utils.dev_utils import _find_stack_level


def categorical(
    data: Any,
    contrasts: Any = None,
    *,
    levels: Iterable[Hashable] | None = None,
    spans_intercept: bool = True,
) -> FactorValues:
    """Mark `data` as categorical and values outside `levels` as missing.

    Formulaic's `C()` documents that values outside `levels` are treated as
    missing, but it looks for missing values before it applies `levels`. Up to
    Formulaic 1.2.2 such rows are then encoded as the reference level:
    https://github.com/py-econometrics/pyfixest/issues/1773

    Marking them here lets them leave the sample together with all other rows
    that have a missing value, before any categorical regressor is encoded.
    """
    if levels is not None:
        levels = list(levels)
        data = _mark_values_outside_levels(data, levels)
    return C(data, contrasts, levels=levels, spans_intercept=spans_intercept)


def _mark_values_outside_levels(data: Any, levels: list[Hashable]) -> Any:
    """Return `data` with missing values in place of those outside `levels`."""
    values = pd.Series(unwrap_factor_values(data))
    dtype = pd.CategoricalDtype(levels)
    codes = dtype.categories.get_indexer(values)
    is_outside = (codes == -1) & values.notna().to_numpy()
    if not is_outside.any():
        return data

    regressor = "" if values.name is None else f" built from `{values.name}`"
    outside = values[is_outside].drop_duplicates()
    listed = ", ".join(repr(value) for value in outside.head(5).tolist())
    if len(outside) > 5:
        listed += f" and {len(outside) - 5} more"
    warnings.warn(
        f"Treated {is_outside.sum()} of {len(values)} rows as missing: the "
        f"categorical regressor{regressor} has values outside its `levels` "
        f"({listed}).",
        UserWarning,
        stacklevel=_find_stack_level(),
    )
    return pd.Series(
        pd.Categorical.from_codes(codes, dtype=dtype),
        index=values.index,
        name=values.name,
    )
