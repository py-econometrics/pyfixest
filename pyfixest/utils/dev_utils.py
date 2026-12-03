import inspect
import os
import re

import narwhals.stable.v1 as nw
import numpy as np
import pandas as pd
from narwhals.typing import IntoDataFrame

DataFrameType = IntoDataFrame

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _find_stack_level() -> int:
    """
    Return the `stacklevel` that attributes a warning to the caller of pyfixest.

    Follows the approach of pandas' `find_stack_level`
    (https://github.com/pandas-dev/pandas/blob/v3.0.1/pandas/util/_exceptions.py#L37-L63),
    but attributes the warning to the frame past the outermost pyfixest frame.

    Returns
    -------
    int
        The `stacklevel` argument for `warnings.warn`.
    """
    frame = inspect.currentframe()
    outermost_level = 1
    try:
        # Level 1 is the function that calls `warnings.warn`.
        frame = frame.f_back if frame is not None else None
        level = 1
        while frame is not None:
            filename = frame.f_code.co_filename
            # `warnings.warn` skips import-machinery frames when it counts
            # `stacklevel`, so they must not count here either.
            if "importlib" in filename and "_bootstrap" in filename:
                frame = frame.f_back
                continue
            if filename.startswith(_PACKAGE_DIR):
                outermost_level = level
            frame = frame.f_back
            level += 1
    finally:
        del frame
    return outermost_level + 1


def _narwhals_to_pandas(data: IntoDataFrame, *, argument: str = "data") -> pd.DataFrame:
    try:
        frame = nw.from_native(data, eager_or_interchange_only=True)
    except TypeError as exc:
        raise TypeError(
            f"{argument} must be a supported DataFrame, such as a pandas or Polars "
            f"DataFrame; got {type(data).__name__}. Convert {argument} before passing it."
        ) from exc
    return frame.to_pandas()


def _create_rng(seed: int | None = None) -> np.random.Generator:
    """
    Create a random number generator.

    Parameters
    ----------
    seed : int, optional
        The seed of the random number generator. If None, the generator draws
        fresh entropy from the operating system; the global NumPy RNG is
        neither read nor modified.

    Returns
    -------
    numpy.random.Generator
        A random number generator.
    """
    return np.random.default_rng(seed)


def _select_order_coefs(
    coefs: list,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool | None = False,
):
    r"""Select and order coefficient names matching `keep`/`drop` patterns.

    Parameters
    ----------
    coefs : list
        Coefficient names to filter and order.
    keep : str or list of str, optional
        Regular-expression pattern(s) to keep, applied in order (e.g. `"age"`,
        `r"^tr"`, `r"\d$"`). Keeps all coefficients by default.
    drop : str or list of str, optional
        Regular-expression pattern(s) to exclude, using the same syntax as
        `keep`. Can be combined with `keep`.
    exact_match : bool, optional
        If `True`, match `keep` and `drop` literally instead of as regular
        expressions. Default is `False`.

    Returns
    -------
    list
        Filtered and ordered coefficient names.
    """
    if keep is None:
        keep = []
    if drop is None:
        drop = []

    if isinstance(keep, str):
        keep = [keep]
    if isinstance(drop, str):
        drop = [drop]

    coefs = list(coefs)
    res = [] if keep else coefs[:]
    for pattern in keep:
        _coefs = []
        for coef in coefs:
            if (exact_match and pattern == coef) or (
                exact_match is False and re.findall(pattern, coef)
            ):
                res.append(coef)
            else:
                _coefs.append(coef)
        coefs = _coefs

    for pattern in drop:
        _coefs = []
        for coef in res:
            if (exact_match and pattern == coef) or (
                exact_match is False and re.findall(pattern, coef)
            ):
                continue
            else:
                _coefs.append(coef)
        res = _coefs

    return res


def _select_coefnames_and_indices(
    coefnames_all: list,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool | None = False,
) -> tuple[list[str], list[int]]:
    if keep is None:
        keep = []
    if drop is None:
        drop = []

    if keep or drop:
        if isinstance(keep, str):
            keep = [keep]
        if isinstance(drop, str):
            drop = [drop]
        selected = _select_order_coefs(coefnames_all, keep, drop, bool(exact_match))
    else:
        selected = coefnames_all

    indices = [coefnames_all.index(name) for name in selected]
    if not indices:
        raise ValueError(
            f"No coefficients match the keep/drop patterns (keep={keep!r}, drop={drop!r}). "
            "Compare the patterns with fit.coef().index."
        )
    return selected, indices
