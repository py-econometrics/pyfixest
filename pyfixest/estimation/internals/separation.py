from __future__ import annotations

import warnings
from functools import partial
from typing import Protocol

import numpy as np
import pandas as pd
from within import Effect

from pyfixest.demeaners import AnyDemeaner
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import EstimationBatch
from pyfixest.estimation.internals.solvers import solve_ols
from pyfixest.utils.dev_utils import _find_stack_level


def check_for_separation(
    *,
    Y: pd.DataFrame,
    X: pd.DataFrame,
    fe: pd.DataFrame,
    effects: np.ndarray | list[Effect],
    outcome_bounds: tuple[float, ...],
    demeaner: AnyDemeaner,
    collin_tol: float,
    methods: list[str] | None = None,
) -> list[int]:
    """
    Check for separation.

    An observation is separated when the dependent variable sits at a bound
    that the inverse link reaches only as the linear predictor diverges, e.g. zero for
    Poisson and zero or one for binary models. For details, see Correia,
    Guimarães and Zylkin (2021), http://arxiv.org/abs/1903.01633.

    Parameters
    ----------
    Y : pd.DataFrame
        Dependent variable.
    X : pd.DataFrame
        Regressors.
    fe : pd.DataFrame
        Codes of the fixed effects that have level intercepts. Slope-only
        effects are excluded, because they cannot diverge to fit a level of
        dependent-variable values at the bound.
    effects : np.ndarray or list[within.Effect]
        All fixed effects in the form the demeaner consumes.
    outcome_bounds : tuple[float, ...]
        Dependent-variable bounds the family's inverse link reaches only in the limit.
    demeaner : AnyDemeaner
        Demeaner configuration used by the estimated model.
    collin_tol : float
        Collinearity tolerance used by the estimated model.
    methods: list[str], optional
        Methods used to check for separation. One of fixed effects ("fe") or
        iterative rectifier ("ir"). Executes all methods by default.

    Returns
    -------
    list
        List of indices of observations that are removed due to separation.
    """
    valid_methods: dict[str, _SeparationMethod] = {
        "fe": partial(_check_for_separation_fe, fe=fe),
        "ir": partial(
            _check_for_separation_ir,
            effects=effects,
            demeaner=demeaner,
            collin_tol=collin_tol,
        ),
    }
    if methods is None:
        methods = list(valid_methods)

    invalid_methods = [method for method in methods if method not in valid_methods]
    if invalid_methods:
        raise ValueError(
            f"Invalid separation method. Expecting {list(valid_methods)}. Received {invalid_methods}"
        )

    separation_na: set[int] = set()
    for method in methods:
        separation_na = separation_na.union(
            valid_methods[method](Y=Y, X=X, outcome_bounds=outcome_bounds)
        )

    if separation_na:
        n_separated = len(separation_na)
        rows = "row" if n_separated == 1 else "rows"
        warnings.warn(
            f"Dropped {n_separated} {rows} because of separation. "
            "`fit.sample_info.dropped_by_stage` holds the counts.",
            UserWarning,
            stacklevel=_find_stack_level(),
        )

    return list(separation_na)


class _SeparationMethod(Protocol):
    def __call__(
        self,
        *,
        Y: pd.DataFrame,
        X: pd.DataFrame,
        outcome_bounds: tuple[float, ...],
    ) -> set[int]: ...


def _check_for_separation_fe(
    *,
    Y: pd.DataFrame,
    X: pd.DataFrame,
    fe: pd.DataFrame,
    outcome_bounds: tuple[float, ...],
) -> set[int]:
    """
    Check for separation using the "fe" check.

    Drops fixed-effect levels where the retained dependent-variable values
    all equal the same bound. Dropping a level can leave a level of another
    fixed effect at a bound, so the check repeats until no level is dropped.

    Parameters
    ----------
    Y : pd.DataFrame
        Dependent variable.
    X : pd.DataFrame
        Regressors.
    fe : pd.DataFrame
        Fixed effects.
    outcome_bounds : tuple[float, ...]
        Dependent-variable bounds the family's inverse link reaches only in the limit.

    Returns
    -------
    set
        Set of indices of separated observations.
    """
    dependent = Y.iloc[:, 0].to_numpy()
    retained = np.ones(dependent.shape[0], dtype=bool)
    dropped_level = True
    while dropped_level:
        dropped_level = False
        for bound in outcome_bounds:
            interior = dependent != bound
            for column in fe.columns:
                levels = fe[column].to_numpy()
                interior_levels = np.unique(levels[retained & interior])
                separated = retained & ~np.isin(levels, interior_levels)
                if separated.any():
                    retained &= ~separated
                    dropped_level = True

    return set(Y.index[~retained])


def _check_for_separation_ir(
    *,
    Y: pd.DataFrame,
    X: pd.DataFrame,
    effects: np.ndarray | list[Effect],
    outcome_bounds: tuple[float, ...],
    demeaner: AnyDemeaner,
    collin_tol: float,
    tol: float = 1e-4,
    maxiter: int = 100,
) -> set[int]:
    """
    Check for separation using the "iterative rectifier" algorithm
    proposed by Correia et al. (2021). For details see http://arxiv.org/abs/1903.01633.

    The rectifier detects separation at only one bound of the dependent
    variable, so `feglm()` skips it for logit and probit.

    The inputs contain the outer model's evaluated columns and retained rows.
    Auxiliary weighted projections preserve the estimation sample and the
    span of the absorbed fixed effects, including the intercept.
    Collinear regressors are selected once after weighted demeaning.

    Parameters
    ----------
    Y : pd.DataFrame
        Dependent variable.
    X : pd.DataFrame
        Regressors.
    effects : np.ndarray or list[within.Effect]
        Fixed effects in the form the demeaner consumes.
    outcome_bounds : tuple[float, ...]
        The dependent-variable bound the family's inverse link reaches only in
        the limit.
    demeaner : AnyDemeaner
        Demeaner configuration used by the estimated model.
    collin_tol : float
        Collinearity tolerance used by the estimated model.
    tol : float
        Tolerance to detect separated observation. Defaults to 1e-4.
    maxiter : int
        Maximum number of iterations. Defaults to 100.

    Returns
    -------
    set
        Set of indices of separated observations.
    """
    (bound,) = outcome_bounds
    dependent = Y.iloc[:, 0]
    is_interior = dependent != bound
    if is_interior.all():
        return set()

    # Project on the original materialized design. Stateful terms and FE codes
    # must not be reevaluated after the outer fit filters its rows.
    response = (~is_interior).to_numpy(dtype=np.float64)[:, None]
    weights = np.where(is_interior, is_interior.sum() / tol**2, 1.0)
    # The check demeans with weights of its own, so it shares nothing with the
    # batch of the model it runs for.
    own_batch = EstimationBatch()
    design = X.to_numpy(dtype=np.float64)
    has_regressors = design.shape[1] > 0
    if has_regressors:
        design = own_batch.demean_array(
            x=design,
            flist=effects,
            weights=weights,
            dropped_row_index=own_batch.dropped_row_index,
            demeaner=demeaner,
        )
        design, _ = drop_multicollinear_variables(
            X=design,
            names=X.columns.tolist(),
            collin_tol=collin_tol,
        )
    hessian = design.T @ (weights[:, None] * design)

    iteration = 0
    has_converged = False
    while iteration < maxiter:
        iteration += 1
        response_demeaned = own_batch.demean_array(
            x=response,
            flist=effects,
            weights=weights,
            dropped_row_index=own_batch.dropped_row_index,
            demeaner=demeaner,
        )
        if has_regressors:
            beta = solve_ols(
                tZX=hessian,
                tZY=design.T @ (weights[:, None] * response_demeaned),
                solver="scipy.linalg.solve",
            )
            residuals = response_demeaned[:, 0] - design @ beta
        else:
            residuals = response_demeaned[:, 0]
        # Within residuals equal full-model residuals, including the FE fit.
        Uhat = pd.Series(response[:, 0] - residuals, index=dependent.index)
        # update when within tolerance of zero
        # need to be more strict below zero to avoid false positives
        within_zero = (Uhat > -0.1 * tol) & (Uhat < tol)
        Uhat.where(~(is_interior | within_zero.fillna(True)), 0, inplace=True)
        if (Uhat >= 0).all():
            has_converged = True
            break
        response[~is_interior.to_numpy(), 0] = np.fmax(Uhat[~is_interior], 0)

    separation_na: set[int] = set()
    if has_converged:
        separation_na = set(dependent[Uhat > 0].index)
    else:
        warnings.warn(
            f"The Poisson iterative rectifier (separation_check=['ir']) reached its "
            f"iteration limit ({maxiter}) before convergence. This check removed no rows. "
            "Inspect regressors that predict zeros in the dependent variable and check their scales.",
            RuntimeWarning,
            stacklevel=_find_stack_level(),
        )

    return separation_na
