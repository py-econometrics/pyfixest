"""Read and replay the model spec of a fitted model.

A fitted model stores one model spec per role of its model matrix, in
`fit.model.model_spec`. The `replay_` functions evaluate a role on a frame
the model was not fitted on, with the encodings of the fit, and return pandas
frames and NumPy arrays. `context` is the context the fit stores.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import formulaic
import numpy as np
import pandas as pd
from formulaic.errors import FactorEvaluationError
from numpy.typing import NDArray

from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    get_fixed_effect_encoding,
    i_term_columns,
    materialize_model_spec_with_unseen_mask,
    unwrap_model_matrix,
)
from pyfixest.estimation.formula.model_matrix import _ModelMatrixKey, _ModelSpecMapping
from pyfixest.estimation.formula.transforms.fixed_effects_encoding import (
    FixedEffectEncoding,
)


def replay_design_matrix(
    model_spec: _ModelSpecMapping, data: pd.DataFrame, *, context: Mapping[str, Any]
) -> pd.DataFrame:
    """Evaluate the fitted design matrix on `data`.

    Returns
    -------
    pd.DataFrame
        The design matrix without the rows that have a missing value.
    """
    return _replay(
        model_spec[_ModelMatrixKey.main].rhs, data, context=context, hint=None
    )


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


def replay_fixed_effect_codes(
    model_spec: _ModelSpecMapping,
    data: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    hint: str | None = None,
) -> pd.DataFrame:
    """Encode the fixed effects of `data` with the codes of the fit.

    Returns
    -------
    pd.DataFrame
        One column of codes per fixed effect and one row per row of `data`.
        A missing value and a level that the fit did not see are `NaN`.
    """
    return _replay(
        model_spec[_ModelMatrixKey.fixed_effects],
        data,
        context=context,
        hint=hint,
        na_action="ignore",
    )


def replay_offset(
    model_spec: _ModelSpecMapping,
    data: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    hint: str | None = None,
) -> pd.DataFrame:
    """Evaluate the fitted offset on `data`.

    Returns
    -------
    pd.DataFrame
        The offset in one column, without the rows where it is missing.
    """
    return _replay(
        model_spec[_ModelMatrixKey.offset],
        data,
        context=context,
        hint=hint,
        na_action="drop",
        output="pandas",
    )


def fixed_effect_encodings(
    model_spec: _ModelSpecMapping,
) -> dict[str, FixedEffectEncoding]:
    """Return the fitted encoding of each fixed effect.

    Returns
    -------
    dict[str, FixedEffectEncoding]
        The encodings by Formulaic column name, in the column order of the
        fixed-effect codes.
    """
    fixed_effects = model_spec[_ModelMatrixKey.fixed_effects]
    return {
        column: get_fixed_effect_encoding(
            transform_state=fixed_effects.transform_state, column=column
        )
        for column in fixed_effects.column_names
    }


def i_columns(model_spec: _ModelSpecMapping) -> tuple[str, ...]:
    """Return the design-matrix columns that terms with `i()` produced."""
    return tuple(i_term_columns(model_spec[_ModelMatrixKey.main].rhs))


def _evaluation_context(context: Mapping[str, Any]) -> dict[str, Any]:
    return FORMULAIC_TRANSFORMS | {**context}


def _replay(
    role_spec: formulaic.ModelSpec,
    data: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    hint: str | None,
    **overrides: Any,
) -> pd.DataFrame:
    """Evaluate one role on `data`; `hint` is appended to an evaluation error."""
    try:
        model_matrix = role_spec.get_model_matrix(
            data, context=_evaluation_context(context), **overrides
        )
    except FactorEvaluationError as exc:
        if hint is None:
            raise
        raise exc.__class__(f"{exc} {hint}") from (exc.__cause__ or exc)
    return cast(pd.DataFrame, unwrap_model_matrix(model_matrix))
