from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray
from within import Effect, LsmrOptions, Preconditioner, PreconditionerConfig, Solver

from ._core_impl import _demean_rs

WithinPreconditionerName = Literal["adaptive", "additive", "off", "diagonal"]

__all__ = [
    "Preconditioner",
    "WithinPreconditionerName",
    "demean",
    "demean_within",
    "within_preconditioner_name",
]

_WITHIN_PRECONDITIONER_CONFIGS: dict[
    WithinPreconditionerName, type[PreconditionerConfig]
] = {
    "adaptive": PreconditionerConfig.Adaptive,
    "additive": PreconditionerConfig.Additive,
    "off": PreconditionerConfig.Off,
    "diagonal": PreconditionerConfig.Diagonal,
}


def within_preconditioner_name(
    preconditioner: Preconditioner,
) -> WithinPreconditionerName:
    """Return the name of the configuration a `within` preconditioner was built with."""
    config = preconditioner.config
    for name, config_class in _WITHIN_PRECONDITIONER_CONFIGS.items():
        if isinstance(config, config_class):
            return name
    raise TypeError(
        f"internal error: unknown `within` preconditioner configuration {config!r}; "
        "please report this pyfixest bug."
    )


def demean(
    x: NDArray[np.float64],
    flist: NDArray[np.uint64],
    weights: NDArray[np.float64],
    tol: float = 1e-06,
    maxiter: int = 10_000,
) -> tuple[NDArray, bool]:
    r"""
    Demean an array.

    Workhorse for demeaning an input array `x` based on the specified fixed
    effects and weights via the alternating projections algorithm.

    Parameters
    ----------
    x : numpy.ndarray
        Finite numeric array of shape `(n_samples, n_features)`, converted to float64.
    flist : numpy.ndarray
        Nonnegative integer group identifiers, shape `(n_samples, n_factors)`.
        Encode categories as integers before calling; missing values are unsupported.
    weights : numpy.ndarray
        Finite, positive observation weights, shape `(n_samples,)`.
        Use ones for unweighted demeaning; rows must align with x and flist.
    tol : float, optional
        Tolerance criterion for convergence. Defaults to 1e-06.
    maxiter : int, optional
        Maximum number of iterations. Defaults to 10_000.

    Returns
    -------
    tuple[numpy.ndarray, bool]
        A tuple containing the demeaned array of shape `(n_samples, n_features)`
        and a boolean indicating whether the algorithm converged successfully.

    Examples
    --------
    ```{python}
    import numpy as np
    from pyfixest.estimation import demean

    x = np.array([[1.0, 2.0], [3.0, 4.0], [6.0, 8.0], [10.0, 12.0]])
    groups = np.array([[0], [0], [1], [1]], dtype=np.uint64)
    centered, converged = demean(x=x, flist=groups, weights=np.ones(4))
    converged, centered
    ```

    See Also
    --------
    [MapDemeaner](/reference/demeaners.MapDemeaner.qmd) : Configure demeaning inside an estimator.
    [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd) : Sparse least-squares demeaning.
    [Choosing a demeaner](/how-to/demeaner-backends.qmd) : Select a backend for estimation.
    """
    return _demean_rs(
        x.astype(np.float64, copy=False),
        flist.astype(np.uint64, copy=False),
        weights.astype(np.float64, copy=False),
        tol,
        maxiter,
    )


def demean_within(
    x: NDArray[np.float64],
    flist: NDArray[np.uint32] | list[Effect],
    weights: NDArray[np.float64] | None = None,
    tol: float = 1e-08,
    maxiter: int = 1_000,
    local_size: int | None = None,
    preconditioner: WithinPreconditionerName | Preconditioner = "adaptive",
) -> tuple[NDArray, bool, Preconditioner | None]:
    """
    Demean an array using modified LSMR via `within`.

    Uses the LSMR solver of the `within` Python package (`within-py`), by
    default with its adaptive preconditioner.
    This backend is designed to be fast for sparse / poorly connected fixed effect
    structures, where the method of alternating projections (MAP) can struggle.

    For a single fixed effect supplied as a code array, falls back to alternating
    projections (``_demean_rs``). Explicit ``within.Effect`` objects, including
    varying slopes, are passed directly to the LSMR solver.

    Parameters
    ----------
    x : numpy.ndarray
        Finite numeric array of shape `(n_samples, n_features)`, converted to float64.
    flist : numpy.ndarray or list[within.Effect]
        Array of shape `(n_samples, n_factors)` specifying the fixed effects
        (integer-encoded), or complete effects containing their group codes,
        intercept flags, and varying-slope variables.
    weights : numpy.ndarray or None, optional
        Finite, positive observation weights of shape `(n_samples,)`, aligned
        with x and flist. `None` weights every row equally.
    tol : float, optional
        Convergence tolerance. Defaults to 1e-08.
    maxiter : int, optional
        Maximum number of LSMR iterations. Defaults to 1_000.
    local_size : int or None, optional
        Numerical-stability knob for the LSMR solver. ``None`` (default) is
        usually fine and is the fastest setting. Try a small integer
        (typically ``5`` to ``20``) if the solver fails to converge on a
        numerically difficult problem — for example, fixed effects with
        very unequal group sizes, near-collinear factors, or extreme
        weights. Larger values are more numerically robust but use more
        memory: the solver keeps ``local_size`` extra working vectors,
        each the length of the total fixed-effect coefficient count,
        and twice that many when a preconditioner is active. Under the
        hood this enables windowed Gram-Schmidt reorthogonalization
        inside LSMR's bidiagonalization.
    preconditioner : {"adaptive", "additive", "off", "diagonal"} or Preconditioner, optional
        Preconditioner choice for `within`'s LSMR solver. ``"adaptive"``
        (default) starts with a diagonal preconditioner and escalates to
        additive Schwarz only when convergence stalls; ``"additive"`` uses
        additive Schwarz preconditioning from the start; ``"off"`` disables
        preconditioning; ``"diagonal"`` uses a diagonal (Jacobi) preconditioner.
        Single-factor code arrays use MAP without a preconditioner.
        Explicit effect objects always use LSMR. Alternatively, you can
        pass a previously-built [Preconditioner](/reference/core.demean.Preconditioner.qmd) and reuse it for
        the current problem.
        If the computation of the pre-conditioner takes a long time, this can
        speed up subsequent calls to ``demean_within`` with the same fixed effect structure.

    Returns
    -------
    tuple[numpy.ndarray, bool, Preconditioner | None]
        The demeaned array, a convergence flag, and the preconditioner used
        during the solve (additive Schwarz for ``preconditioner="additive"``,
        diagonal for ``"diagonal"``, the diagonal base or its additive Schwarz
        escalation for ``"adaptive"``, or an equivalent object for a
        user-supplied preconditioner). This low-level helper does not
        preserve Python object identity for user-supplied preconditioners.
        The preconditioner is ``None`` when none was constructed or applied —
        i.e. when ``preconditioner="off"`` or the single-factor MAP fallback
        path was taken.

    See Also
    --------
    [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd) : Configure this backend through an estimator.
    [Preconditioner](/reference/core.demean.Preconditioner.qmd) : Inspect and reuse solver setup.
    """
    _valid_names = get_args(WithinPreconditionerName)
    _valid_str = ", ".join(repr(n) for n in _valid_names)
    if isinstance(preconditioner, Preconditioner):
        pass
    elif not isinstance(preconditioner, str):
        raise TypeError(
            f"`preconditioner` must be {_valid_str}, or a Preconditioner instance."
        )
    elif preconditioner not in _valid_names:
        raise ValueError(
            f"preconditioner={preconditioner!r} is not supported by the 'within' "
            f"LSMR backend; use {_valid_str}, or a Preconditioner instance."
        )

    if isinstance(flist, np.ndarray):
        flist_2d = flist.reshape(-1, 1) if flist.ndim == 1 else flist
        if flist_2d.shape[1] == 1:
            demeaned, success = _demean_rs(
                x.astype(np.float64, copy=False),
                flist_2d.astype(np.uint64, copy=False),
                weights.astype(np.float64, copy=False)
                if weights is not None
                else np.ones(x.shape[0], dtype=np.float64),
                tol,
                maxiter,
            )
            return demeaned, success, None
        flist = np.asfortranarray(flist_2d, dtype=np.uint32)

    config = (
        preconditioner
        if isinstance(preconditioner, Preconditioner)
        else _WITHIN_PRECONDITIONER_CONFIGS[preconditioner]()
    )
    solver = Solver(
        flist,
        weights=weights.astype(np.float64, copy=False) if weights is not None else None,
        preconditioner=config,
    )
    result = solver.solve_batch(
        np.asfortranarray(x, dtype=np.float64),
        options=LsmrOptions(tol=tol, maxiter=maxiter, local_size=local_size),
    )
    return result.demeaned, all(result.converged), solver.preconditioner
