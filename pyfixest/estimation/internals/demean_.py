from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from within import Effect

from pyfixest.core.demean import (
    Preconditioner,
    within_preconditioner_name,
)
from pyfixest.demeaners import AnyDemeaner, LsmrDemeaner, MapDemeaner


@dataclass(frozen=True, slots=True, kw_only=True)
class DemeanedColumns:
    """The demeaned columns of the OLS or IV models of one batch.

    Attributes
    ----------
    values : NDArray[np.float64]
        Demeaned columns, read-only because the models share them.
    column_ids : tuple[int, ...]
        The id that each column of `values` has in the batch.
    preconditioner : Preconditioner or None
        The one the columns were demeaned with, `None` without one.
    """

    values: NDArray[np.float64]
    column_ids: tuple[int, ...]
    preconditioner: Preconditioner | None

    def select(self, column_ids: Sequence[int]) -> NDArray[np.float64]:
        """Return the columns with these ids, in that order and read-only."""
        index_by_column_id = {c: i for i, c in enumerate(self.column_ids)}
        column_indices = [index_by_column_id[c] for c in column_ids]
        first_index = column_indices[0] if column_indices else 0
        end_index = first_index + len(column_indices)
        if column_indices == list(range(first_index, end_index)):
            # Neighbouring columns need no copy. The models of a batch then share
            # memory, but one of them keeps the columns of the whole batch alive.
            return self.values[:, first_index:end_index]
        selected = self.values[:, column_indices]
        selected.setflags(write=False)
        return selected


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
            tolerances = (
                f"fixef_atol={demeaner.fixef_atol}, fixef_btol={demeaner.fixef_btol} "
                f"(stopping tolerance {demeaner.fixef_tol:g})"
            )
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

        The first additive or diagonal preconditioner observed is kept. An
        adaptive one is replaced by the latest, which holds additive Schwarz
        once a solve has escalated: `within` reports the adaptive
        configuration before and after, so the two cannot be told apart.
        """
        if used_preconditioner is None:
            return
        cached = self.lookup_preconditioner.get(na_index)
        if cached is None or within_preconditioner_name(cached) == "adaptive":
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
