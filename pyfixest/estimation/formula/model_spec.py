"""Replay the model spec of a fitted model on other data.

A fitted model stores one model spec per role of its model matrix, in
`fit.model.model_spec`. The functions here evaluate a role on a frame the
model was not fitted on, with the encodings of the fit, and return pandas
frames and NumPy arrays. `context` is the context the fit stores.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    materialize_model_spec_with_unseen_mask,
    unwrap_model_matrix,
)
from pyfixest.estimation.formula.model_matrix import _ModelMatrixKey, _ModelSpecMapping


def replay_design_matrix_with_unseen_levels(
    model_spec: _ModelSpecMapping, data: pd.DataFrame, *, context: Mapping[str, Any]
) -> tuple[pd.DataFrame, NDArray[np.bool_]]:
    """Evaluate the fitted design matrix on `data` and flag unseen levels.

    Returns
    -------
    tuple[pd.DataFrame, NDArray[np.bool_]]
        The design matrix without the rows that have a missing value, and for
        every row of `data` whether a categorical regressor has a level that
        the fit did not see. Such a row is encoded as the reference level.
    """
    design_matrix, unseen = materialize_model_spec_with_unseen_mask(
        model_spec[_ModelMatrixKey.main].rhs, data, _evaluation_context(context)
    )
    return unwrap_model_matrix(design_matrix), unseen


def _evaluation_context(context: Mapping[str, Any]) -> dict[str, Any]:
    return FORMULAIC_TRANSFORMS | {**context}
