"""The steps of an instrumental-variables fit, as functions of the values they read."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.collinear import find_collinear_variables
from pyfixest.errors import IVIdentificationError
from pyfixest.estimation.internals.fit_ import project_onto_design
from pyfixest.estimation.internals.model_state import EstimationOptions, WithinIvData


def check_iv_identification(
    within_data: WithinIvData,
    *,
    projected_design: NDArray[np.float64],
    design_names: pd.Index,
    endogenous_names: pd.Index,
    sqrt_weights: NDArray[np.float64] | None,
    options: EstimationOptions,
    model_name: str,
) -> None:
    """Check each endogenous regressor's first-stage SSRs.

    Runs before structural column selection, which could otherwise drop an
    endogenous regressor. `design_names` names the columns of
    `within_data.design` and of `projected_design`.
    """
    endogenous_positions = design_names.get_indexer(endogenous_names)
    # A missing name would select no columns, which broadcast to zero SSRs.
    if np.any(endogenous_positions < 0):
        raise RuntimeError(
            "Endogenous variables are missing from the second-stage design: "
            f"{list(endogenous_names[endogenous_positions < 0])}. "
            f"The first-stage terms did not match the main equation for "
            f"{model_name!r}. Report this with a minimal formula and data example."
        )
    exogenous_mask = np.ones(projected_design.shape[1], dtype=bool)
    exogenous_mask[endogenous_positions] = False

    endogenous = within_data.endogenous
    fitted_endogenous = projected_design[:, endogenous_positions]
    exogenous = within_data.design[:, exogenous_mask]

    # Drop collinear controls before the controls-only regression.
    if exogenous.shape[1] > 0:
        collinear, _, _ = find_collinear_variables(
            np.ascontiguousarray(exogenous.T @ exogenous, dtype=np.float64),
            options.collin_tol,
        )
        exogenous = exogenous[:, ~np.asarray(collinear, dtype=bool)]

    residuals = endogenous - fitted_endogenous

    if exogenous.shape[1] == 0:
        residuals_without_instruments = endogenous
    else:
        fitted_without_instruments = project_onto_design(
            response=endogenous,
            design=exogenous,
            sqrt_weights=sqrt_weights,
            solver=options.solver,
        )
        residuals_without_instruments = endogenous - fitted_without_instruments

    if sqrt_weights is not None:
        residuals = residuals * sqrt_weights
        residuals_without_instruments = residuals_without_instruments * sqrt_weights

    ssr = np.sum(residuals**2, axis=0)
    ssr_without_instruments = np.sum(residuals_without_instruments**2, axis=0)

    # Absolute thresholds on the first-stage SSRs.
    for name, ssr_i, ssr_without_instruments_i in zip(
        endogenous_names, ssr, ssr_without_instruments, strict=True
    ):
        if ssr_i < 1e-10:
            raise IVIdentificationError(
                f"The endogenous regressor '{name}' is fully explained by the "
                "exogenous regressors and instruments in the first stage. "
                "Check for a duplicate or transformation of the endogenous regressor "
                "among those terms. See https://pyfixest.org/tutorials/instrumental-variables.html"
            )
        if abs(ssr_without_instruments_i - ssr_i) < 1e-10:
            raise IVIdentificationError(
                "The instruments add no explanatory power for the endogenous "
                f"regressor '{name}' in the first stage. Check that the instruments "
                "predict this regressor after accounting for exogenous regressors and "
                "any fixed effects. See https://pyfixest.org/tutorials/instrumental-variables.html"
            )
