from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, lapack, solve_triangular

from pyfixest.utils.dev_utils import _find_stack_level


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantregSolution:
    """Solution of the Frisch-Newton interior point solver.

    Access as ``fit.solution`` on quantile-regression fits. With
    ``multi_method="cfm2"``, only the central quantile has a solver solution.

    Fields follow the notation of Portnoy and Koenker (1997), [Statistical
    Science](https://doi.org/10.1214/ss/1030037960).

    Parameters
    ----------
    beta : NDArray[np.float64]
        Coefficient estimates, shape `(n_coefficients,)`; the negated ``y``.
    has_converged : bool
        Whether the duality gap fell below the tolerance within the iteration
        budget.
    iterations : int
        Index of the final interior point iteration, counted from zero.
    x : NDArray[np.float64]
        Primal variable, shape `(n_solver_rows,)`.
    s : NDArray[np.float64]
        Primal slack of the upper bound, ``u - x``, shape `(n_solver_rows,)`.
    z : NDArray[np.float64]
        Dual variable of ``x >= 0``, shape `(n_solver_rows,)`.
    w : NDArray[np.float64]
        Dual variable of ``x <= u``, shape `(n_solver_rows,)`.
    y : NDArray[np.float64]
        Dual variable of ``A x = b``, shape `(n_coefficients,)`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.quantreg("Y ~ X1", pf.get_data(), quantile=0.5)
    fit.solution.has_converged, fit.solution.iterations
    ```

    See Also
    --------
    [quantreg()](/reference/estimation.api.quantreg.quantreg.qmd).
    """

    beta: NDArray[np.float64]
    has_converged: bool
    iterations: int
    x: NDArray[np.float64]
    s: NDArray[np.float64]
    z: NDArray[np.float64]
    w: NDArray[np.float64]
    y: NDArray[np.float64]


def crossover_to_vertex(
    X: np.ndarray, Y: np.ndarray, q: float, solution: QuantregSolution
) -> QuantregSolution:
    """Move a converged interior point solution to the vertex it approaches.

    The interior point iterates stop within ``tol`` of the duality gap, so the
    residuals of the observations a vertex interpolates are small but nonzero
    and their signs depend on the solver path. Solving for the vertex spanned by
    the ``k`` smallest absolute residuals makes them exactly zero. The vertex is
    accepted only if its check loss is no larger than that of the interior point
    solution, which is kept when those observations do not span an optimal
    vertex or their design is singular.
    """
    y = Y.ravel()
    k = X.shape[1]
    if k == 0 or k > y.shape[0]:
        return solution
    # Sorted, so that the same vertex gives the same bits whichever path found it.
    basis = np.sort(np.argpartition(np.abs(y - X @ solution.beta), k - 1)[:k])
    try:
        beta = np.linalg.solve(X[basis], y[basis])
    except np.linalg.LinAlgError:
        return solution

    def check_loss(b: np.ndarray) -> float:
        r = y - X @ b
        return float(np.sum(r * (q - (r < 0))))

    if not check_loss(beta) <= check_loss(solution.beta):
        return solution
    return replace(solution, beta=beta, y=-beta)


def _duality_gap(x, z, s, w):
    return x @ z + s @ w


def _bound(v: np.ndarray, dv: np.ndarray, backoff: float):
    mask = dv < 0
    if not mask.any():
        return 1.0
    alpha_max = (-v[mask] / dv[mask]).min()
    return min(backoff * alpha_max, 1.0)


def _step_length(a: tuple, b: tuple, backoff: float) -> float:
    x, dx = a
    s, ds = b
    return min(_bound(x, dx, backoff), _bound(s, ds, backoff))


def _solve_ADAt(
    rhs: np.ndarray, D: np.ndarray, chol: np.ndarray, P: np.ndarray
) -> np.ndarray:
    u = solve_triangular(chol, rhs, lower=True)

    sqrtD = np.sqrt(D)
    W = P * sqrtD[np.newaxis, :]
    K = W @ W.T

    u_buf = u.copy()
    lapack.dposv(  # ty: ignore[missing-attribute]
        K, u_buf, lower=1, overwrite_a=True, overwrite_b=True
    )
    y = solve_triangular(chol.T, u_buf, lower=False, check_finite=False)

    return y


def cold_start(
    A: np.ndarray, c: np.ndarray, q: float, chol: np.ndarray, P: np.ndarray
) -> tuple[np.ndarray, ...]:
    "Initiate Frisch-Newton solver with a cold start."
    n = A.shape[1]
    x = np.full(n, 1.0 - q)

    s = np.full_like(x, q)
    d_plus = np.maximum(c, 0.0)
    d_minus = np.maximum(-c, 0.0)
    U = x @ d_plus + s @ d_minus
    mu0 = max(1, U / n)
    alpha = (n * mu0 - U) / (np.sum(1 / x) + np.sum(1 / s))
    eps = 1e-8

    z = np.maximum(d_plus, eps) + alpha / x
    w = np.maximum(d_minus, eps) + alpha / s

    rhs = A @ (c - z + w)
    y = _solve_ADAt(rhs, D=np.ones(n), chol=chol, P=P)
    return x, s, z, w, y


def frisch_newton_solver(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    u: np.ndarray,
    q: float,
    tol: float,
    max_iter: int,
    chol: np.ndarray,
    P: np.ndarray,
    backoff: float = 0.9995,
    beta_init: np.ndarray | None = None,
) -> QuantregSolution:
    """
    Solve
        min_x  c^T x
        s.t.   A x = b,
               0 <= x <= u
    via the Frisch Newton interior point solver as described in
    Koenker and Ng ("A FRISCH NEWTON ALGORITHM FOR SPARSE QUANTILE
    REGRESSION").
    """
    m, n = A.shape
    c = c.ravel()
    b = b.ravel()
    u = u.ravel()

    x, s, z, w, y = cold_start(A=A, c=c, q=q, chol=chol, P=P)

    r1_tilde = np.empty((n,))
    r2_tilde = np.empty((m,))
    r1_hat = np.empty_like(c)

    Qinv = np.empty_like(x)
    work_m = np.empty_like(b)

    M = np.empty((m, m))

    dx_aff = np.empty_like(x)
    ds_aff = np.empty_like(s)
    dz_aff = np.empty_like(z)
    dw_aff = np.empty_like(w)
    dy_aff = np.empty_like(b)

    dx_cor = np.empty_like(x)
    ds_cor = np.empty_like(s)
    dz_cor = np.empty_like(z)
    dw_cor = np.empty_like(w)
    dy_cor = np.empty_like(b)

    for name, initial in (("x", x), ("z", z), ("s", s), ("w", w)):
        if np.any(initial < 0):
            raise ValueError(
                f"internal error: Frisch-Newton starting value {name} has negative "
                f"entries (minimum {float(np.min(initial)):g}); please report this "
                "pyfixest bug."
            )

    mu_curr = _duality_gap(x=x, z=z, s=s, w=w)

    has_converged = False

    for _it in range(max_iter):
        if mu_curr < tol:
            has_converged = True
            break

        # Residuals: equ. (7)
        r1_tilde[:] = c - A.T @ y
        r2_tilde[:] = b - A @ x

        # Affine-Scaling Predictor Direction (eq. (8))
        Qinv[:] = 1.0 / (z / x + w / s)
        M[:] = A @ (Qinv[:, None] * A.T)
        work_m[:] = r2_tilde + A @ (Qinv * r1_tilde)
        dy_aff[:] = np.linalg.solve(M, work_m)

        dx_aff[:] = Qinv * (A.T @ dy_aff - r1_tilde)
        ds_aff[:] = -dx_aff
        dz_aff[:] = -z - (z / x) * dx_aff
        dw_aff[:] = -w - (w / s) * ds_aff

        # Step lengths (eq. (9))
        alpha_p_aff = _step_length(a=(x, dx_aff), b=(s, ds_aff), backoff=backoff)
        alpha_d_aff = _step_length(a=(z, dz_aff), b=(w, dw_aff), backoff=backoff)

        # Mehrotra corrector (eqs. (10)-(12)), as in Koenker and Ng's rqfnb:
        # skipped when the affine step is already a full step, otherwise added
        # to the affine direction and taken from the current point with fresh
        # step lengths. The centering target divides by 2n, the number of
        # complementarity pairs (x z and s w).
        alpha_p, alpha_d = alpha_p_aff, alpha_d_aff
        dx, ds, dy, dz, dw = dx_aff, ds_aff, dy_aff, dz_aff, dw_aff
        if min(alpha_p_aff, alpha_d_aff) < 1.0:
            mu_aff = _duality_gap(
                x=x + alpha_p_aff * dx_aff,
                z=z + alpha_d_aff * dz_aff,
                s=s + alpha_p_aff * ds_aff,
                w=w + alpha_d_aff * dw_aff,
            )
            mu_targ = mu_curr * (mu_aff / mu_curr) ** 3 / (2 * n)

            r1_hat = (
                mu_targ * (1 / s - 1 / x)
                + (dx_aff * dz_aff) / x
                - (ds_aff * dw_aff) / s
            )
            work_m[:] = A @ (Qinv * r1_hat)
            dy_cor[:] = np.linalg.solve(M, work_m)
            dx_cor[:] = Qinv * (A.T @ dy_cor - r1_hat)
            ds_cor[:] = -dx_cor
            dz_cor[:] = -(z / x) * dx_cor + (mu_targ - dx_aff * dz_aff) / x
            dw_cor[:] = -(w / s) * ds_cor + (mu_targ - ds_aff * dw_aff) / s

            dx = dx_aff + dx_cor
            ds = ds_aff + ds_cor
            dy = dy_aff + dy_cor
            dz = dz_aff + dz_cor
            dw = dw_aff + dw_cor
            alpha_p = _step_length(a=(x, dx), b=(s, ds), backoff=backoff)
            alpha_d = _step_length(a=(z, dz), b=(w, dw), backoff=backoff)

        x += alpha_p * dx
        s += alpha_p * ds
        y += alpha_d * dy
        z += alpha_d * dz
        w += alpha_d * dw

        mu_curr = _duality_gap(x=x, z=z, s=s, w=w)

    return QuantregSolution(
        beta=-y,
        has_converged=has_converged,
        iterations=_it,
        x=x,
        s=s,
        z=z,
        w=w,
        y=y,
    )


def fit_qreg_fn(
    X: np.ndarray,
    Y: np.ndarray,
    q: float,
    tol: float | None = None,
    maxiter: int | None = None,
    beta_init: np.ndarray | None = None,
    *,
    reported_quantile: float,
) -> QuantregSolution:
    """Fit a quantile regression model using the Frisch-Newton Interior Point Solver.

    Warnings name `reported_quantile`, the quantile of the fitted model: nid
    inference also solves at the quantiles `q` around it.
    """
    N, _ = X.shape
    if tol is None:
        tol = 1e-06
    if maxiter is None:
        maxiter = N

    _chol, _ = cho_factor(X.T @ X, lower=True, check_finite=False)
    _chol = np.atleast_2d(_chol)
    _P = solve_triangular(_chol, X.T, lower=True, check_finite=False)

    solution = frisch_newton_solver(
        A=X.T,
        b=(1 - q) * X.T @ np.ones(N),
        c=-Y,
        u=np.ones(N),
        q=q,
        tol=tol,
        max_iter=maxiter,
        backoff=0.9995,
        beta_init=beta_init,
        chol=cast(np.ndarray, _chol),
        P=cast(np.ndarray, _P),
    )
    solution = crossover_to_vertex(X=X, Y=Y, q=q, solution=solution)

    if not solution.has_converged:
        warnings.warn(
            f"The Frisch-Newton solver for quantile={reported_quantile:g} "
            "has not converged "
            f"after {solution.iterations} iterations (tol={tol:g}, maxiter={maxiter}). "
            "Check regressor scales. With method='fn', increase maxiter if the "
            "solver needs more iterations. "
            "See https://pyfixest.org/tutorials/quantile-regression.html#solvers",
            RuntimeWarning,
            stacklevel=_find_stack_level(),
        )

    return solution


def fit_qreg_pfn(
    X: np.ndarray,
    Y: np.ndarray,
    q: float,
    m: float | None = None,
    tol: float | None = None,
    maxiter: int | None = None,
    beta_init: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    eta: float | None = None,
    *,
    reported_quantile: float,
) -> QuantregSolution:
    """Fit a quantile regression model using the Frisch-Newton Interior Point Solver with pre-processing."""
    N, k = X.shape
    if tol is None:
        tol = 1e-06
    if maxiter is None:
        maxiter = N
    if rng is None:
        rng = np.random.default_rng()
    if m is None:
        m = 0.8
    if eta is None:
        eta = 2 / 3

    max_bad_fixups = 3
    n_bad_fixups = 0

    has_converged = False
    # Without a warm start, the band is centred on a fit to a random
    # subsample, as in Portnoy and Koenker (1997) and R's rq.fit.pfn.
    compute_beta_init = beta_init is None

    n_init = int(np.ceil((k * N) ** (eta)))
    # A retry draws a fresh subsample at least as large as a cold start's,
    # since a warm start (eta < 2/3) is what may have failed.
    n_cold = int(np.ceil((k * N) ** (2 / 3)))
    if n_init >= N:
        return fit_qreg_fn(
            X=X,
            Y=Y,
            q=q,
            tol=tol,
            maxiter=maxiter,
            reported_quantile=reported_quantile,
        )
    # The band keeps about M observations around the quantile.
    M = int(np.ceil(m * n_init))
    chol, _ = cho_factor(X.T @ X, lower=True, check_finite=False)
    leverage_scale = np.linalg.norm(
        solve_triangular(chol, X.T, lower=True, check_finite=False), axis=0
    )

    while not has_converged and n_bad_fixups < max_bad_fixups:
        if compute_beta_init:
            idx_init = rng.choice(N, size=n_init, replace=False)
            beta_hat_init = fit_qreg_fn(
                X[idx_init, :],
                Y[idx_init],
                q=q,
                tol=tol,
                maxiter=maxiter,
                reported_quantile=reported_quantile,
            ).beta

        else:
            beta_hat_init = beta_init

        r_init = Y.flatten() - X @ beta_hat_init
        # Scale each residual by the standard deviation of its fitted value,
        # up to a constant, as rq.fit.pfn does, so that the band is wider
        # where the initial fit is less certain.
        rz = r_init / np.maximum(leverage_scale, np.finfo(float).eps)

        ql = max(0, q - M / (2 * N))
        qu = min(1, q + M / (2 * N))

        JL = rz < np.quantile(rz, ql)
        JH = rz > np.quantile(rz, qu)

        while not has_converged and n_bad_fixups < max_bad_fixups:
            keep = ~(JL | JH)
            X_sub = X[keep, :]
            Y_sub = Y[keep, :]

            if np.any(JL):
                X_neg = np.sum(X[JL, :], axis=0)
                Y_neg = np.sum(Y[JL])
                X_sub = np.concatenate([X_sub, X_neg.reshape((1, k))], axis=0)
                Y_sub = np.concatenate([Y_sub, Y_neg.reshape((1, 1))], axis=0)
            if np.any(JH):
                X_pos = np.sum(X[JH, :], axis=0)
                Y_pos = np.sum(Y[JH])
                X_sub = np.concatenate([X_sub, X_pos.reshape(1, k)], axis=0)
                Y_sub = np.concatenate([Y_sub, Y_pos.reshape((1, 1))], axis=0)

            solution = fit_qreg_fn(
                X=X_sub, Y=Y_sub, q=q, reported_quantile=reported_quantile
            )
            beta_hat = solution.beta

            r = Y.flatten() - X @ beta_hat

            mis_L = JL & (r > 0)
            mis_H = JH & (r < 0)
            n_bad = np.sum(mis_L) + np.sum(mis_H)

            if n_bad == 0:
                has_converged = True
                break
            elif n_bad > 0.1 * M:
                # A warm start from a neighbouring quantile is expected to
                # miss sometimes; only a failed subsample fit is reported.
                if compute_beta_init:
                    warnings.warn(
                        f"Quantile {reported_quantile:g} preprocessing "
                        f"misclassified {n_bad} observations. "
                        "Retrying with a larger initialization sample.",
                        RuntimeWarning,
                        stacklevel=_find_stack_level(),
                    )
                n_init = min(N, max(2 * n_init, n_cold))
                M = int(np.ceil(m * n_init))
                n_bad_fixups += 1
                compute_beta_init = True
                break

            else:
                JL = JL & ~mis_L
                JH = JH & ~mis_H

    if not has_converged:
        warnings.warn(
            f"Quantile {reported_quantile:g} preprocessing failed after "
            f"{n_bad_fixups} retries; fitting all observations without "
            "preprocessing instead. Check regressor scales, or use method='fn'. "
            "See https://pyfixest.org/tutorials/quantile-regression.html#solvers",
            RuntimeWarning,
            stacklevel=_find_stack_level(),
        )
        solution = fit_qreg_fn(
            X=X,
            Y=Y,
            q=q,
            tol=tol,
            maxiter=maxiter,
            reported_quantile=reported_quantile,
        )

    return solution
