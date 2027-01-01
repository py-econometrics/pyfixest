from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from within import Effect

from pyfixest.core.demean import (
    Preconditioner,
    within_preconditioner_name,
)
from pyfixest.demeaners import AnyDemeaner, LsmrDemeaner, MapDemeaner
from pyfixest.estimation.internals.named_columns import NamedColumns


@dataclass(frozen=True, kw_only=True)
class DemeanedColumns(NamedColumns):
    """The demeaned columns of the OLS or IV models of one batch.

    `preconditioner` is the one the columns were demeaned with, `None` without one.
    """

    preconditioner: Preconditioner | None


class DemeaningNonConvergenceError(ValueError):
    """The demeaner did not converge; users see and catch a `ValueError`."""


def demean_or_raise(
    x: np.ndarray,
    *,
    flist: np.ndarray | list[Effect],
    weights: np.ndarray | None,
    demeaner: AnyDemeaner,
    cached_preconditioner: Preconditioner | None = None,
) -> tuple[np.ndarray, Preconditioner | None]:
    """Demean the columns of `x`, or raise if the demeaner does not converge.

    Also returns the preconditioner that the demeaner used, `None` without one.
    """
    result, success, used_preconditioner = demeaner.demean(
        x=x,
        flist=flist,
        weights=weights,
        cached_preconditioner=cached_preconditioner,
    )
    if not success:
        if isinstance(demeaner, MapDemeaner):
            tolerances = f"fixef_tol={demeaner.fixef_tol:g}"
        else:
            tolerances = f"fixef_atol={demeaner.fixef_atol:g}, fixef_btol={demeaner.fixef_btol:g}"
        raise DemeaningNonConvergenceError(
            f"Demeaning with {type(demeaner).__name__}(backend={demeaner.backend!r}) "
            f"failed to converge with {tolerances} and "
            f"fixef_maxiter={demeaner.fixef_maxiter}. Check regressor scales and "
            "fixed-effect structure, raise fixef_maxiter if the solver needs "
            "more iterations, or select a different demeaner backend, for "
            'example demeaner=LsmrDemeaner(backend="within") or '
            'demeaner=MapDemeaner(backend="rust"). See '
            "https://pyfixest.org/how-to/demeaner-backends.html for the "
            "available backends."
        )
    return result, used_preconditioner


class PreconditionerCache:
    """The preconditioners that the GLMs of one batch reuse.

    A GLM demeans in every iteration, because its working weights change, so no
    demeaned column can be reused. The preconditioner of an earlier call can: it
    changes how fast the demeaner converges, and the result only within the
    tolerance. Preconditioners are stored by dropped rows, because a separation
    check can drop further rows from one GLM of the batch.
    """

    def __init__(self) -> None:
        self.lookup_preconditioner: dict[frozenset[int], Preconditioner] = {}

    def seed_preconditioner(
        self, na_index: frozenset[int], used_preconditioner: Preconditioner | None
    ) -> None:
        """Store the preconditioner to reuse for ``na_index``.

        The first preconditioner observed is kept, unless a later solve
        escalates an adaptive preconditioner. Retain that additive Schwarz
        replacement for subsequent IWLS iterations and sibling models.
        """
        if used_preconditioner is None:
            return
        cached = self.lookup_preconditioner.get(na_index)
        if cached is None or (
            within_preconditioner_name(cached) == "adaptive"
            and within_preconditioner_name(used_preconditioner) == "additive"
        ):
            self.lookup_preconditioner[na_index] = used_preconditioner

    def demean_array(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None,
        na_index: frozenset[int],
        demeaner: AnyDemeaner,
    ) -> np.ndarray:
        """Demean `x` with the current weights and a cached preconditioner.

        Keep using the first preconditioner for ``na_index`` or its additive
        replacement after adaptive escalation, including for an explicitly
        supplied one.
        """
        cached = self.lookup_preconditioner.get(na_index)
        if (
            cached is not None
            and isinstance(demeaner, LsmrDemeaner)
            and isinstance(demeaner.preconditioner, Preconditioner)
        ):
            # An explicit adaptive handle must not restart the ladder after
            # an earlier solve has already built the additive preconditioner.
            demeaner = replace(demeaner, preconditioner=cached)
        result, used_preconditioner = demean_or_raise(
            x,
            flist=flist,
            weights=weights,
            demeaner=demeaner,
            cached_preconditioner=cached,
        )
        self.seed_preconditioner(na_index, used_preconditioner)
        return result
