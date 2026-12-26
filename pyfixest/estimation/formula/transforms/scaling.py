from __future__ import annotations

from typing import Any

import formulaic.transforms
import numpy as np
import pandas as pd
import scipy.sparse as spsparse
from formulaic.utils.stateful_transforms import stateful_transform


@stateful_transform
def scale(
    data: Any,
    center: Any = True,
    scale: Any = True,
    ddof: float = 1,
    _state: dict = {},  # noqa: B006  # always replaced by stateful_transform
) -> np.ndarray:
    """
    Center and rescale `data`, ignoring missing values in the moments.

    Same as formulaic's `scale()`, except that the mean and standard deviation
    are computed over the non-missing values, as in R. Missing values stay
    missing, so only their rows are dropped. The moments are stored at fit time
    and reused by `predict()`.

    Parameters
    ----------
    data : array-like
        The values to transform.
    center : bool or array-like
        Whether to subtract the mean, or the value to subtract instead.
    scale : bool or array-like
        Whether to divide by the standard deviation, or the value to divide by.
    ddof : float
        Delta degrees of freedom of the standard deviation.

    Returns
    -------
    np.ndarray
        The transformed values.
    """
    if not spsparse.issparse(data):
        data = np.array(data)
        if data.dtype == object:  # nullable columns use pd.NA
            data = np.where(pd.isna(data), np.nan, data).astype(float)
        _set_moments(data, center, scale, ddof, _state)
    return formulaic.transforms.scale(
        data, center=center, scale=scale, ddof=ddof, _state=_state
    )


@stateful_transform
def center(
    data: Any,
    _state: dict = {},  # noqa: B006  # always replaced by stateful_transform
) -> np.ndarray:
    """Subtract the mean of the non-missing values; see `scale()`."""
    return scale(data, scale=False, _state=_state)


def _set_moments(
    data: np.ndarray, center: Any, scale: Any, ddof: float, state: dict
) -> None:
    """Store the moments that formulaic would compute with missing values."""
    missing = np.isnan(data)
    n_valid = np.sum(~missing, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if "center" not in state and center is True:
            state["center"] = np.sum(np.where(missing, 0, data), axis=0) / n_valid
        if "scale" not in state and scale is True:
            shift = state.get("center", 0 if center is False else center)
            deviations = np.where(missing, 0, data - shift)
            state["scale"] = np.sqrt(np.sum(deviations**2, axis=0) / (n_valid - ddof))
