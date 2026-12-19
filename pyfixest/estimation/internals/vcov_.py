from __future__ import annotations

import numpy as np

from pyfixest.core.crv1 import crv1_meat_loop
from pyfixest.core.nw import (
    dk_meat_panel as _dk_meat_panel_rs,
)
from pyfixest.core.nw import (
    nw_meat_panel as _nw_meat_panel_rs,
)
from pyfixest.core.nw import (
    nw_meat_time as _nw_meat_time_rs,
)
from pyfixest.estimation.internals.literals import (
    HacVcovTypeOptions,
    HeteroVcovTypeOptions,
)
from pyfixest.estimation.internals.model_state import SandwichComponents


def vcov_iid_ols(
    residuals: np.ndarray,
    bread: np.ndarray,
    N: int | float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the iid OLS variance-covariance matrix from residuals.

    ``weights=None`` applies no weights. Otherwise, the residual sum of
    squares is weighted by the observation weights.
    """
    squared_residuals = residuals.flatten() ** 2
    if weights is not None:
        squared_residuals = weights.flatten() * squared_residuals
    sigma2 = np.sum(squared_residuals) / (N - 1)
    return bread * sigma2


def _check_leverage_below_one(leverage: np.ndarray, vcov_type_detail: str) -> None:
    """Reject observations with leverage one, where HC2 and HC3 divide zero by zero.

    Rounding leaves both near zero, so the result would be NaN or an arbitrary
    finite number. The tolerance is the one of R `fixest`.
    """
    rows = np.flatnonzero(leverage > 1 - np.sqrt(np.finfo(float).eps))
    if rows.size:
        listed = ", ".join(map(str, rows[:5])) + (", ..." if rows.size > 5 else "")
        raise ValueError(
            f"vcov={vcov_type_detail!r} is undefined for observations with "
            f"leverage one, found at position(s) {listed} of the estimation sample, "
            "counting from 0. A common cause is a dummy variable or category level "
            "with a single observation. Drop these observations, or use vcov='HC1'."
        )


def meat_hetero(
    sandwich: SandwichComponents,
    X: np.ndarray,
    frequency_weights: np.ndarray | None,
    normal_equation_weights: np.ndarray | None,
    vcov_type_detail: HeteroVcovTypeOptions,
) -> np.ndarray:
    """Unscaled heteroskedasticity-robust meat (HC1/HC2/HC3), shape (k, k).

    Parameters
    ----------
    sandwich : SandwichComponents
        Scores and bread of the fit. HC2/HC3 leverage reads the bread as
        ``(X' W X)^-1`` of the supplied ``X``, so the model layer rejects
        them for IV fits, whose bread belongs to the projected design.
    X : np.ndarray
        Within-scale design, shape (n_rows, k), used for the HC2/HC3 leverage.
    frequency_weights : np.ndarray or None
        User-scale weights when ``weights_type == "fweights"``, else ``None``.
        Each row then stands for ``f_i`` repeated observations.
    normal_equation_weights : np.ndarray or None
        Observation weights for linear models or final IWLS weights for
        GLMs. The design has no square-root weight factor. Unweighted
        linear models pass ``None``.
    """
    # For HC2/HC3, h_i = w_i x_i' (X' W X)^-1 x_i. Frequency-weighted
    # rows represent repeated observations, so their per-observation leverage
    # is h_i / f_i and their aggregated score is divided by sqrt(f_i).
    scores = sandwich.scores
    if vcov_type_detail in ["hetero", "HC1"]:
        transformed_scores = scores
    elif vcov_type_detail in ["HC2", "HC3"]:
        leverage = np.sum(X * (X @ sandwich.bread), axis=1)
        if normal_equation_weights is not None:
            leverage = normal_equation_weights.flatten() * leverage
        if frequency_weights is not None:
            leverage = leverage / frequency_weights.flatten()
        _check_leverage_below_one(leverage=leverage, vcov_type_detail=vcov_type_detail)
        transformed_scores = (
            scores / np.sqrt(1 - leverage)[:, None]
            if vcov_type_detail == "HC2"
            else scores / (1 - leverage)[:, None]
        )
    else:
        raise ValueError(
            f"vcov_type_detail must be one of {HeteroVcovTypeOptions}, got {vcov_type_detail}."
        )

    if frequency_weights is not None:
        transformed_scores = transformed_scores / np.sqrt(frequency_weights)

    return transformed_scores.T @ transformed_scores


def meat_hac(
    scores: np.ndarray,
    time_arr: np.ndarray,
    panel_arr: np.ndarray | None,
    lag: int | None,
    vcov_type_detail: HacVcovTypeOptions,
    *,
    time_id: str | None,
    panel_id: str | None,
) -> np.ndarray:
    "Unscaled HAC meat, shape (k, k): Newey-West (time or panel) or Driscoll-Kraay."
    if vcov_type_detail == "NW":
        if panel_arr is None:
            if lag is None:
                raise ValueError(
                    "Time-series Newey-West inference requires an explicit lag. "
                    f"Pass vcov_kwargs={{'time_id': {time_id!r}, 'lag': 2}}, "
                    "using a lag appropriate to the analysis."
                )
            if len(np.unique(time_arr)) != len(time_arr):
                raise ValueError(
                    "Time-series Newey-West inference requires one row per time "
                    f"value. The time_id column {time_id!r} contains duplicate values "
                    "on the estimation sample. Check for duplicate rows or pass "
                    "panel_id in vcov_kwargs for panel data."
                )
            hac_meat = _nw_meat_time(scores=scores, time_arr=time_arr, lag=lag)
        else:
            order, _, starts, counts, panel_arr_sorted, time_arr_sorted = (
                _get_panel_idx(
                    panel_arr=panel_arr,
                    time_arr=time_arr,
                    identifier_columns=(panel_id, time_id),
                )
            )

            hac_meat = _nw_meat_panel(
                scores=scores[order],
                time_arr=time_arr_sorted,
                panel_arr=panel_arr_sorted,
                starts=starts,
                counts=counts,
                lag=lag,
            )
    elif vcov_type_detail == "DK":
        if panel_arr is None:
            raise ValueError(
                "Driscoll-Kraay inference requires panel_id. "
                f"Pass vcov_kwargs={{'time_id': {time_id!r}, 'panel_id': 'panel'}}."
            )

        order, _, starts, _, time_arr_sorted, _ = _get_panel_idx(
            panel_arr=time_arr,
            time_arr=panel_arr,
            identifier_columns=(panel_id, time_id),
        )
        hac_meat = _dk_meat_panel(
            scores=scores[order], time_arr=time_arr_sorted, idx=starts, lag=lag
        )
    else:
        raise ValueError("vcov_type_detail must be one of 'NW' or 'DK'.")

    return hac_meat


def _nw_meat_time(scores: np.ndarray, time_arr: np.ndarray, lag: int):
    """Compute time-series Newey-West HAC meat matrix (Rust backend)."""
    return np.asarray(
        _nw_meat_time_rs(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(time_arr, dtype=np.float64),
            lag,
        )
    )


def _get_panel_idx(
    panel_arr: np.ndarray,
    time_arr: np.ndarray,
    *,
    identifier_columns: tuple[str | None, str | None] = (None, None),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Get indices for each unit. I.e. the first value ("starts") and how many
    observations ("counts") each unit has.

    Parameters
    ----------
    panel_arr : ndarray, shape (N*T,)
        Panel ID variable.
    time_arr : ndarray, shape (N*T,)
        Time ID variable.

    Returns
    -------
      order  : indices that sort by (panel, time)
      units  : unique panel ids in sorted order
      starts : start index of each unit slice in the sorted arrays
      counts : length of each unit slice
      panel_arr_sorted : panel variable in sorted order
      time_arr_sorted : time variable in sorted order
    """
    order = np.lexsort((time_arr, panel_arr))
    p_sorted = panel_arr[order]
    units, starts, counts = np.unique(p_sorted, return_index=True, return_counts=True)
    panel_arr_sorted = panel_arr[order]
    time_arr_sorted = time_arr[order]
    duplicate_mask = (np.diff(panel_arr_sorted) == 0) & (np.diff(time_arr_sorted) == 0)
    if np.any(duplicate_mask):
        panel_id, time_id = identifier_columns
        raise ValueError(
            "Panel HAC inference requires one row per panel and time pair. "
            f"Found duplicate pairs for panel_id={panel_id!r} and time_id={time_id!r} "
            "on the estimation sample. Check for duplicate rows or verify the identifiers."
        )
    return order, units, starts, counts, panel_arr_sorted, time_arr_sorted


def _nw_meat_panel(
    scores: np.ndarray,
    time_arr: np.ndarray,
    panel_arr: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    lag: int | None = None,
):
    """Compute the panel Newey-West (HAC) meat matrix (Rust backend)."""
    if lag is None:
        lag = int(np.floor(len(np.unique(time_arr)) ** 0.25))
    return np.asarray(
        _nw_meat_panel_rs(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(starts, dtype=np.uint64),
            np.ascontiguousarray(counts, dtype=np.uint64),
            lag,
        )
    )


def _dk_meat_panel(
    scores: np.ndarray,
    time_arr: np.ndarray,
    idx: np.ndarray,
    lag: int | None = None,
):
    """Compute Driscoll-Kraay HAC meat matrix (Rust backend)."""
    if lag is None:
        lag = int(np.floor(np.unique(time_arr).shape[0] ** 0.25))
    return np.asarray(
        _dk_meat_panel_rs(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(idx, dtype=np.uint64),
            lag,
        )
    )


def meat_crv1(
    scores: np.ndarray,
    clustid: np.ndarray,
    cluster_col: np.ndarray,
) -> np.ndarray:
    "Unscaled CRV1 cluster-robust meat, shape (k, k)."
    return crv1_meat_loop(
        scores=scores.astype(np.float64),
        clustid=clustid.astype(np.uintp),
        cluster_col=cluster_col.astype(np.uintp),
    )


def jackknife_vcov(beta_jack: np.ndarray, beta_center: np.ndarray) -> np.ndarray:
    "Aggregate leave-one-cluster-out coefficients into a CRV3 vcov."
    vcov_mat = np.zeros((beta_jack.shape[1], beta_jack.shape[1]))
    for ixg in range(beta_jack.shape[0]):
        beta_centered = beta_jack[ixg, :] - beta_center
        vcov_mat += np.outer(beta_centered, beta_centered)

    return vcov_mat


def vcov_crv3_fast(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray | None,
    beta_hat: np.ndarray,
    clustid: np.ndarray,
    cluster_col: np.ndarray,
) -> np.ndarray:
    """Compute unscaled CRV3 from within-scale arrays without retaining WLS data."""
    beta_jack = np.zeros((len(clustid), X.shape[1]))

    if weights is None:
        X_solver = X
        Y_solver = Y.reshape(-1, 1)
    else:
        sqrt_weights = np.sqrt(weights).reshape(-1, 1)
        X_solver = X * sqrt_weights
        Y_solver = Y.reshape(-1, 1) * sqrt_weights

    tXX = X_solver.T @ X_solver
    tXy = X_solver.T @ Y_solver

    for ixg, g in enumerate(clustid):
        group = np.equal(g, cluster_col)
        Xg = X_solver[group]
        Yg = Y_solver[group]
        tXgXg = Xg.T @ Xg
        tXgyg = Xg.T @ Yg
        beta_jack[ixg, :] = (np.linalg.pinv(tXX - tXgXg) @ (tXy - tXgyg)).flatten()

    return jackknife_vcov(beta_jack=beta_jack, beta_center=beta_hat)
