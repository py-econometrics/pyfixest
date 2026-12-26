from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from pyfixest.errors import NonConvergenceError
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.families import GlmFamily
from pyfixest.estimation.internals.literals import SolverOptions
from pyfixest.estimation.internals.model_state import (
    CollinearityCheck,
    GlmWorkingState,
    SandwichComponents,
)
from pyfixest.estimation.internals.solvers import solve_ols

DemeanFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float],
    tuple[np.ndarray, np.ndarray],
]


@dataclass(frozen=True, slots=True)
class GlmFit:
    """Result of a GLM IWLS fit on prepared arrays.

    Attributes
    ----------
    beta : np.ndarray
        Coefficient estimates, shape (k,).
    working_state : GlmWorkingState
        Final within-scale IWLS inputs, weights, fitted values, and residuals.
        Square-root-weighted solver arrays are deliberately not retained.
    sandwich : SandwichComponents
        IWLS scores W X * e, the Hessian X' W X, and its inverse, with W the
        final working weights.
    X : np.ndarray
        The (un-demeaned) design matrix with collinear columns dropped, shape (N, k).
    converged : bool
        Whether the IWLS loop converged within ``maxiter`` iterations.
    n_iter : int
        Number of completed iterations.
    collinearity : CollinearityCheck
        Names and column mask of the regressors dropped by the rank check,
        together with the coefficient names it retained.
    """

    beta: np.ndarray
    working_state: GlmWorkingState
    sandwich: SandwichComponents
    X: np.ndarray
    converged: bool
    n_iter: int
    collinearity: CollinearityCheck


def check_iwls_options(tol: float, maxiter: int) -> None:
    """Reject a tolerance or an iteration limit that IWLS cannot use."""
    if not isinstance(tol, (int, float)):
        raise TypeError(f"iwls_tol must be numeric; got {tol!r}.")
    if not 0 < tol < 1:
        raise ValueError(
            f"iwls_tol must be greater than 0 and less than 1; got {tol!r}."
        )
    if isinstance(maxiter, bool) or not isinstance(maxiter, Integral):
        raise TypeError(f"iwls_maxiter must be an integer; got {maxiter!r}.")
    if maxiter <= 0:
        raise ValueError(f"iwls_maxiter must be greater than 0; got {maxiter!r}.")


def _rel_dev_change(deviance: float, deviance_old: float) -> float:
    return float(np.abs(deviance - deviance_old) / (0.1 + np.abs(deviance_old)))


def _check_convergence(
    rel_dev_change: float,
    tol: float,
    is_gaussian: bool,
) -> bool:
    if is_gaussian:
        return True
    return rel_dev_change < tol


def _raise_non_convergence(*, maxiter: int, tol: float) -> None:
    raise NonConvergenceError(
        f"The IWLS solver did not converge within iwls_maxiter={maxiter} before "
        f"meeting iwls_tol={tol:g}. Check for separation or extreme regressor "
        "scales and increase iwls_maxiter if more iterations are needed."
    )


def _step_halving(
    family: GlmFamily,
    y_flat: np.ndarray,
    eta: np.ndarray,
    eta_new: np.ndarray,
    mu_new: np.ndarray,
    deviance: float,
    deviance_new: float,
    tol: float,
    weights: np.ndarray | None,
    step_halving_tol: float = 1e-12,
    *,
    iteration: int,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    if deviance_new < deviance:
        return eta_new, mu_new, deviance_new, False

    alpha = 1.0
    while alpha > step_halving_tol:
        alpha /= 2.0
        eta_try = eta + alpha * (eta_new - eta)
        mu_try = family.inv_link(eta_try)
        deviance_try = family.deviance(y_flat, mu_try, weights)
        if deviance_try < deviance:
            return eta_try, mu_try, deviance_try, True

    if _rel_dev_change(deviance_new, deviance) < tol:
        return eta_new, mu_new, deviance_new, False

    raise RuntimeError(
        f"Step-halving failed for IWLS at iteration {iteration}. The new deviance "
        f"({deviance_new:.6g}) did not improve on {deviance:.6g}. "
        "Check for separation, extreme regressor scales, or extreme weights."
    )


def fit_glm_irls(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    family: GlmFamily,
    demean: DemeanFn,
    coefnames: list[str],
    collin_tol: float,
    accelerate: bool,
    offset: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    solver: SolverOptions = "np.linalg.solve",
    maxiter: int = 25,
    tol: float = 1e-8,
    fixef_tol: float = 1e-8,
) -> GlmFit:
    """Fit a fixed-effects GLM via iterated weighted least squares.

    The implementation follows ideas developed in
    - Bergé (2018): https://ideas.repec.org/p/luc/wpaper/18-13.html
    - Correia, Guimaraes, Zylkin (2019): https://journals.sagepub.com/doi/pdf/10.1177/1536867X20909691
    - Stammann (2018): https://arxiv.org/pdf/1707.01815

    Parameters
    ----------
    X : np.ndarray
        Design matrix, shape (N, k). Un-demeaned.
    Y : np.ndarray
        Dependent variable, shape (N,) or (N, 1).
    family : GlmFamily
        Family providing link / inverse link / gprime / variance / deviance /
        initial mu.
    demean : Callable
        ``demean(v, X, weights, tol) -> (v_tilde, X_tilde)``. The caller is
        responsible for capturing the fixed-effects list and any caching state.
        For no fixed effects, pass an identity function.
    coefnames : list[str]
        Names of the columns of X. Used by the collinearity drop.
    collin_tol : float
        Tolerance for the collinearity drop.
    accelerate : bool
        Enable ppmlhdfe-style warm-start acceleration.
    offset : np.ndarray, optional
        Additive offset on the link scale, shape (N,) or (N, 1). `None`
        (default) is equivalent to a zero offset.
    weights : np.ndarray, optional
        User-supplied observation weights, shape (N,) or (N, 1). `None`
        (default) is equivalent to unit weights.
    solver, maxiter, tol, fixef_tol : see Feglm docs.
    """
    Y_flat = Y.flatten()
    N = Y_flat.shape[0]
    offset_flat = offset.flatten() if offset is not None else np.zeros(N)
    observation_weights_flat = weights.flatten() if weights is not None else np.ones(N)

    mu = family.mu_start(Y, weights)
    eta = family.link(mu)
    deviance = family.deviance(Y_flat, mu, weights)
    deviance_old = deviance + 1.0

    z_prev: np.ndarray | None = None
    z_tilde_prev: np.ndarray | None = None
    X_tilde_prev: np.ndarray | None = None
    inner_tol = fixef_tol
    X_eff = X

    collinearity = CollinearityCheck(
        dropped_coef_names=(),
        mask=tuple(False for _ in coefnames),
        coefnames=tuple(coefnames),
    )
    converged = False
    step_halved_prev = False

    beta_final: np.ndarray
    z_tilde_final: np.ndarray
    X_tilde_final: np.ndarray
    working_weights_final: np.ndarray
    r = 0

    for r in range(maxiter):
        if r > 0:
            rel_dev_change = _rel_dev_change(deviance, deviance_old)
            # Only check convergence when the previous update was a full IWLS step.
            # After step-halving, eta/mu reflect the shortened step, but beta and
            # the final WLS objects still reflect the unhalved solve; one more
            # IWLS pass is needed to bring the returned state back into alignment.
            if not step_halved_prev:
                converged = _check_convergence(
                    rel_dev_change=rel_dev_change,
                    tol=tol,
                    is_gaussian=family.name == "gaussian",
                )
                if converged:
                    break

            if accelerate and rel_dev_change < 10 * inner_tol:
                inner_tol = inner_tol / 10

        gprime = family.gprime(mu)
        working_weights = observation_weights_flat / (gprime**2 * family.variance(mu))
        sqrt_working_weights = np.sqrt(working_weights)

        z = (eta - offset_flat) + (Y_flat - mu) * gprime

        if accelerate and r > 0:
            assert z_tilde_prev is not None and z_prev is not None
            assert X_tilde_prev is not None
            z_input = z_tilde_prev + (z - z_prev)
            X_input = X_tilde_prev
        else:
            z_input = z
            X_input = X_eff

        z_tilde, X_tilde = demean(
            z_input,
            X_input,
            working_weights.flatten(),
            inner_tol,
        )

        if r == 0:
            X_tilde, collinearity = drop_multicollinear_variables(
                X_tilde, coefnames, collin_tol
            )
            X_eff = collinearity.select(X_eff)

        design_solver = sqrt_working_weights.flatten()[:, None] * X_tilde
        response_solver = sqrt_working_weights.flatten() * z_tilde

        beta = solve_ols(
            design_solver.T @ design_solver,
            design_solver.T @ response_solver,
            solver,
        )

        e_new = z_tilde - X_tilde @ beta
        eta_new = (z - e_new) + offset_flat

        mu_new = family.inv_link(eta_new)
        deviance_new = family.deviance(Y_flat, mu_new, weights)

        step_halved = False
        if r > 0:
            eta_new, mu_new, deviance_new, step_halved = _step_halving(
                family=family,
                y_flat=Y_flat,
                eta=eta,
                eta_new=eta_new,
                mu_new=mu_new,
                deviance=deviance,
                deviance_new=deviance_new,
                tol=tol,
                iteration=r + 1,
                weights=weights,
            )

        z_prev = z
        z_tilde_prev = z_tilde
        X_tilde_prev = X_tilde
        step_halved_prev = step_halved

        deviance_old = deviance
        eta = eta_new
        mu = mu_new
        deviance = deviance_new

        beta_final = beta
        z_tilde_final = z_tilde
        X_tilde_final = X_tilde
        working_weights_final = working_weights

    if not converged:
        if not step_halved_prev:
            rel_dev_change = _rel_dev_change(deviance, deviance_old)
            converged = _check_convergence(
                rel_dev_change=rel_dev_change,
                tol=tol,
                is_gaussian=family.name == "gaussian",
            )
        if not converged:
            _raise_non_convergence(maxiter=maxiter, tol=tol)

    if family.name == "poisson":
        # The last pass of the loop solved the WLS problem at the weights of the
        # previous iterate and then moved eta and mu. Evaluate the working
        # weights, response and design at the reported mu, so that the sandwich
        # and the working residuals belong to the reported fit, as fixest's
        # fepois does. Other families keep the weights of the last iteration,
        # the convention of R's glm.fit that fixest's feglm follows.
        gprime = family.gprime(mu)
        working_weights_final = observation_weights_flat / (
            gprime**2 * family.variance(mu)
        )
        z_tilde_final, X_tilde_final = demean(
            (eta - offset_flat) + (Y_flat - mu) * gprime,
            X_eff,
            working_weights_final.flatten(),
            inner_tol,
        )

    working_residuals = (z_tilde_final - X_tilde_final @ beta_final).flatten()
    working_weights = working_weights_final.flatten()
    working_state = GlmWorkingState(
        working_response_within=z_tilde_final,
        design_within=X_tilde_final,
        working_weights=working_weights,
        eta=eta.flatten(),
        mu=mu.flatten(),
        response_residuals=Y_flat - mu.flatten(),
        working_residuals=working_residuals,
    )
    hessian = X_tilde_final.T @ (working_weights[:, None] * X_tilde_final)
    sandwich = SandwichComponents(
        scores=X_tilde_final * (working_weights * working_residuals)[:, None],
        hessian=hessian,
        bread=np.linalg.inv(hessian),
    )

    return GlmFit(
        beta=beta_final,
        working_state=working_state,
        sandwich=sandwich,
        X=X_eff,
        converged=converged,
        n_iter=r,
        collinearity=collinearity,
    )
