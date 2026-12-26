from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from within import Effect

from pyfixest.core.demean import (
    Preconditioner,
    within_preconditioner_name,
)
from pyfixest.demeaners import AnyDemeaner, LsmrDemeaner, MapDemeaner

if TYPE_CHECKING:
    from pyfixest.estimation.formula.batch import ModelMatrixBatch


@dataclass(frozen=True, slots=True, kw_only=True)
class DemeanedData:
    """The demeaned columns of a batch and their keys.

    Attributes
    ----------
    values : NDArray[np.float64]
        Demeaned columns, shape ``(n_rows, len(column_keys))``.
    column_keys : tuple[Hashable, ...]
        Column keys, in the insertion order of the columns in ``values``.

    Notes
    -----
    Every model of the batch shares them, and callers receive slices of
    ``values`` rather than copies, so they must not change after publication.
    The frozen dataclass prevents field rebinding, and ``values`` is flagged
    read-only before it is stored, so a model writing into a returned slice
    fails loudly instead of silently corrupting the demeaned data of the other
    models of its batch.
    """

    values: NDArray[np.float64]
    column_keys: tuple[Hashable, ...]


class EstimationBatch:
    """The work that the models of one batch share.

    The models of a batch have the same estimation sample, fixed effects and
    weights. The runner creates one object per batch and hands it to each of
    its models, which are fitted one after the other; a model reuses what
    the models before it computed.

    OLS and IV models call :meth:`demean_yx`. The first call demeans the
    dependent variables and regressors of all models of the batch at once,
    and every model takes its columns from the result. GLMs call
    :meth:`demean_array`, because their working weights change in every IWLS
    iteration; they share only the preconditioner.

    Attributes
    ----------
    dropped_row_index : frozenset[int]
        Positions of the rows that every model of the batch drops.
    multiple : bool
        Whether the batch has more than one model.
    demeaned : DemeanedData or None
        The columns demeaned so far, `None` before the first. Models look them
        up by the keys they pass, so equal keys must mean equal values; the
        storage positions of a batch's model matrices do.
    preconditioners : dict[frozenset[int], Preconditioner]
        The preconditioner to reuse, by the rows its models drop. A GLM whose
        separation check drops rows leaves the estimation sample of its batch,
        so a batch can hold more than one.
    """

    def __init__(
        self,
        dropped_row_index: frozenset[int] = frozenset(),
        *,
        model_matrices: ModelMatrixBatch | None = None,
    ) -> None:
        self.dropped_row_index = dropped_row_index
        # Set until the columns of all models are demeaned.
        self._model_matrices = model_matrices
        self.multiple = model_matrices is not None
        self.demeaned: DemeanedData | None = None
        self.preconditioners: dict[frozenset[int], Preconditioner] = {}

    def seed_preconditioner(
        self,
        dropped_row_index: frozenset[int],
        used_preconditioner: Preconditioner | None,
    ) -> None:
        """Store the preconditioner to reuse for models that drop these rows.

        The first preconditioner observed is kept, unless a later solve
        escalates an adaptive preconditioner. Retain that additive Schwarz
        replacement for subsequent IWLS iterations and later models.
        """
        if used_preconditioner is None:
            return
        cached = self.preconditioners.get(dropped_row_index)
        if cached is None or (
            within_preconditioner_name(cached) == "adaptive"
            and within_preconditioner_name(used_preconditioner) == "additive"
        ):
            self.preconditioners[dropped_row_index] = used_preconditioner

    def demean_array(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None,
        dropped_row_index: frozenset[int],
        demeaner: AnyDemeaner,
    ) -> np.ndarray:
        """Recompute a projection with current weights and a cached preconditioner.

        Unlike :meth:`demean_yx`, this does not keep the demeaned columns.
        Models that drop the same rows keep using the first handle or its
        additive replacement after adaptive escalation, including for an
        explicitly supplied handle.
        """
        cached = self.preconditioners.get(dropped_row_index)
        if (
            cached is not None
            and isinstance(demeaner, LsmrDemeaner)
            and isinstance(demeaner.preconditioner, Preconditioner)
        ):
            # An explicit adaptive handle must not restart the ladder after
            # an earlier solve has already built the additive preconditioner.
            demeaner = replace(demeaner, preconditioner=cached)
        result, _ = self._run_or_raise(
            x=x,
            flist=flist,
            weights=weights,
            dropped_row_index=dropped_row_index,
            demeaner=demeaner,
        )
        return result

    def _run_or_raise(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None,
        dropped_row_index: frozenset[int],
        demeaner: AnyDemeaner,
        *,
        columns_of_all_models: bool = False,
    ) -> tuple[np.ndarray, Preconditioner | None]:
        cached_preconditioner = self.preconditioners.get(dropped_row_index)
        result, success, used_preconditioner = demeaner.demean(
            x=x,
            flist=flist,
            weights=weights,
            cached_preconditioner=cached_preconditioner,
        )
        self.seed_preconditioner(dropped_row_index, used_preconditioner)
        if not success:
            if isinstance(demeaner, MapDemeaner):
                tolerances = f"fixef_tol={demeaner.fixef_tol:g}"
            else:
                tolerances = f"fixef_atol={demeaner.fixef_atol:g}, fixef_btol={demeaner.fixef_btol:g}"
            # The solver does not say which column failed.
            failed_model = (
                " The columns of all models with this estimation sample and these "
                "fixed effects were demeaned together, so the column that failed "
                "can belong to any of them."
                if columns_of_all_models
                else ""
            )
            raise ValueError(
                f"Demeaning with {type(demeaner).__name__}(backend={demeaner.backend!r}) "
                f"failed to converge with {tolerances} and "
                f"fixef_maxiter={demeaner.fixef_maxiter}. Check regressor scales and "
                "fixed-effect structure, raise fixef_maxiter if the solver needs "
                "more iterations, or select a different demeaner backend, for "
                'example demeaner=LsmrDemeaner(backend="within") or '
                'demeaner=MapDemeaner(backend="rust"). See '
                "https://pyfixest.org/how-to/demeaner-backends.html for the "
                f"available backends.{failed_model}"
            )
        return result, used_preconditioner

    def demean_yx(
        self,
        Y: NDArray[np.float64],
        X: NDArray[np.float64],
        *,
        y_keys: Sequence[Hashable],
        x_keys: Sequence[Hashable],
        fe: np.ndarray | list[Effect] | None,
        weights: NDArray[np.float64] | None,
        demeaner: AnyDemeaner,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        Preconditioner | None,
    ]:
        """Demean the response and design columns the batch has not demeaned yet.

        If the batch was given model matrices, the first call demeans the
        dependent variables and regressors of all its models in one demeaner
        call. Other columns, such as instruments, are demeaned when a model
        asks for them.

        New columns are stored in their requested order. Returned arrays always
        follow ``y_keys`` and ``x_keys``, independently of the order in which the
        columns were stored. A column whose key is stored is not demeaned again,
        so two columns with one key must hold the same values.

        Parameters
        ----------
        Y : NDArray[np.float64]
            Response array, shape ``(n_rows, n_responses)``.
        X : NDArray[np.float64]
            Design array, shape ``(n_rows, n_regressors)``.
        y_keys : Sequence[Hashable]
            Ordered response keys corresponding to the columns of ``Y``.
        x_keys : Sequence[Hashable]
            Ordered regressor keys corresponding to the columns of ``X``.
        fe : np.ndarray, list[within.Effect], or None
            Encoded fixed-effect identifiers, complete effects, or ``None`` for
            no fixed effects. All models of a batch share the same effect design.
        weights : NDArray[np.float64] or None
            Observation weights passed to the demeaning.
        demeaner : AnyDemeaner
            Configured within-transformation strategy.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64], Preconditioner or None]
            Demeaned response and design arrays, in their requested column order,
            plus the preconditioner used when new columns were transformed.
            Stored arrays and their selections are read-only. Without fixed
            effects, inputs pass through without changing their writeability.
        """
        Y_array = np.asarray(Y, dtype=np.float64)
        X_array = np.asarray(X, dtype=np.float64)
        if fe is None:
            return Y_array, X_array, None

        y_keys_tuple = tuple(y_keys)
        x_keys_tuple = tuple(x_keys)
        yx_keys = y_keys_tuple + x_keys_tuple

        used_preconditioner: Preconditioner | None = None
        if self._model_matrices is not None:
            columns = self._model_matrices.regression_columns()
            values, used_preconditioner = self._run_or_raise(
                x=columns.to_numpy(dtype=np.float64),
                flist=fe,
                weights=weights,
                dropped_row_index=self.dropped_row_index,
                demeaner=demeaner,
                columns_of_all_models=True,
            )
            values.setflags(write=False)
            self.demeaned = DemeanedData(
                values=values, column_keys=tuple(columns.columns)
            )
            self._model_matrices = None
        cached = self.demeaned
        if cached is None:
            YX = np.concatenate((Y_array, X_array), axis=1)
            YX_demeaned, used_preconditioner = self._run_or_raise(
                x=YX,
                flist=fe,
                weights=weights,
                dropped_row_index=self.dropped_row_index,
                demeaner=demeaner,
            )
            # Callers get slices of this array; see DemeanedData.
            YX_demeaned.setflags(write=False)
            self.demeaned = DemeanedData(values=YX_demeaned, column_keys=yx_keys)
        else:
            cached_keys = cached.column_keys
            cached_key_set = frozenset(cached_keys)
            uncached_positions = tuple(
                index for index, key in enumerate(yx_keys) if key not in cached_key_set
            )
            if uncached_positions:
                YX = np.concatenate((Y_array, X_array), axis=1)
                uncached_demeaned, used_preconditioner = self._run_or_raise(
                    x=YX[:, uncached_positions],
                    flist=fe,
                    weights=weights,
                    dropped_row_index=self.dropped_row_index,
                    demeaner=demeaner,
                )
                uncached_keys = tuple(yx_keys[index] for index in uncached_positions)
                cached_demeaned = np.concatenate(
                    (cached.values, uncached_demeaned), axis=1
                )
                cached_demeaned.setflags(write=False)
                cached = DemeanedData(
                    values=cached_demeaned,
                    column_keys=cached_keys + uncached_keys,
                )
                self.demeaned = cached
            YX_demeaned = self._select_columns(cached, yx_keys)

        # ``yx_keys`` lists the responses first, so they lead the columns.
        n_response_columns = len(y_keys_tuple)
        response_demeaned = YX_demeaned[:, :n_response_columns]
        design_demeaned = YX_demeaned[:, n_response_columns:]
        return response_demeaned, design_demeaned, used_preconditioner

    @staticmethod
    def _select_columns(
        cached: DemeanedData,
        yx_keys: tuple[Hashable, ...],
    ) -> NDArray[np.float64]:
        cached_position_by_key = {
            key: position for position, key in enumerate(cached.column_keys)
        }
        positions = tuple(cached_position_by_key[key] for key in yx_keys)
        selects_cached_prefix = positions == tuple(range(len(positions)))
        if selects_cached_prefix:
            # Basic slicing gives a view, which inherits the read-only flag.
            return cached.values[:, : len(positions)]
        # Fancy indexing gives a fresh, writable copy. Flag it too, so that
        # whether a caller may write into its demeaned data never depends on
        # the order in which the columns were stored.
        reordered = cached.values[:, positions]
        reordered.setflags(write=False)
        return reordered
