"""Fit and predict from factor codes with the optional package XtX."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from formulaic import ModelSpec, SimpleFormula
from formulaic.errors import DataMismatchWarning
from numpy.typing import NDArray
from pandas.api.types import is_numeric_dtype

from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    i_term_columns,
    rows_with_unseen_contrast_levels,
)

try:
    import XtX
except ImportError:
    XtX = None

# Limits for fits. Reading the factor codes costs more than it saves on narrower
# or smaller designs. The dense cross-product takes n_rows * n_columns**2 operations.
MIN_COLUMNS = 10
MIN_OPERATIONS = 25_000_000

# `C(name, ...)` and `i(name, ...)`, or `name` alone
_CATEGORICAL = re.compile(r"(?:C|i)\(\s*`?(\w+)")


def structured_design(
    rhs: SimpleFormula, data: pd.DataFrame, *, context: Mapping[str, Any]
) -> Any | None:
    """Describe the regressors `rhs` by their factor codes, as an XtX design.

    The design has the rows, columns, names and model specification of
    formulaic's model matrix, except for rows with infinite values.

    Returns `None` if XtX is not installed, or if the design is small, has no
    categorical factor or cannot be described, so that the caller builds the
    dense design. That also reports the errors of an invalid formula.
    """
    if XtX is None:
        return None
    n_columns = _estimated_columns(rhs, data)
    if (
        n_columns < MIN_COLUMNS
        or len(data) * n_columns**2 < MIN_OPERATIONS
        or n_columns == len(rhs)  # no categorical factor
    ):
        return None
    try:
        design = XtX.design_matrix(rhs, data, context=context)
        finite = finite_rows(design)
        structured = (design if finite.all() else design[finite]).structured
    except Exception:
        return None
    if not structured or len(set(design.columns)) < len(design.columns):
        return None
    return design


def finite_rows(design: Any) -> NDArray[np.bool_]:
    """Find the rows of an XtX design without an infinite value."""
    with np.errstate(all="ignore"):
        return np.isfinite(design @ np.ones(design.shape[1]))


def _estimated_columns(rhs: SimpleFormula, data: pd.DataFrame) -> int:
    """Estimate the number of columns from the levels in about 10,000 rows."""
    sample = data.iloc[:: max(1, len(data) // 10_000)]
    levels: dict[str, int] = {}
    n_columns = 0
    for term in rhs:
        n_term = 1
        for factor in term.factors:
            if factor.expr not in levels:
                match = _CATEGORICAL.match(factor.expr)
                name = match[1] if match else factor.expr
                is_categorical = name in data.columns and (
                    match is not None or not is_numeric_dtype(data[name])
                )
                levels[factor.expr] = sample[name].nunique() if is_categorical else 1
            n_term *= levels[factor.expr]
        n_columns += n_term
    return n_columns


def predict_structured(
    rhs_spec: ModelSpec,
    newdata: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    coefnames: list[str],
    beta: NDArray[np.float64],
    vcov: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    """Return predictions, or their standard errors if `vcov` is given.

    Rows with missing values or unseen levels are `NaN`, as in `predict()`.
    Returns `None` if XtX is not installed, or if the design has no categorical
    factor or uses `i()`, so that the caller uses the dense design.
    """
    if XtX is None or not rhs_spec.factor_contrasts or i_term_columns(rhs_spec):
        return None
    context = FORMULAIC_TRANSFORMS | {**context}
    with warnings.catch_warnings():
        # Rows with unseen levels are set to NaN below.
        warnings.simplefilter("ignore", DataMismatchWarning)
        design = XtX.design_matrix(rhs_spec, newdata, context=context)
    if not design.structured:
        return None

    materializer = rhs_spec.get_materializer(newdata, context=context)
    for factor in rhs_spec.factor_contrasts:
        materializer._evaluate_factor(factor, rhs_spec, set())
    unseen = rows_with_unseen_contrast_levels(
        rhs_spec, newdata, materializer.factor_cache
    )

    rows = np.asarray(design.index)
    if list(design.columns) != coefnames:  # collinear columns were dropped
        design = design[:, coefnames]
    result = np.full(len(newdata), np.nan)
    if vcov is None:
        result[rows] = design @ beta
    else:
        variance = XtX.design_products(design, V=vcov, outputs="diag_xvxt")
        result[rows] = np.sqrt(variance["diag_xvxt"])
    result[unseen] = np.nan
    return result
