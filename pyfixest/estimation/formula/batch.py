from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import polars as pl
from numpy.typing import NDArray

from pyfixest.estimation.formula.model_matrix import ModelMatrix, SampleColumns
from pyfixest.estimation.formula.model_spec import DesignColumns, FittedSample
from pyfixest.estimation.formula.parse import Formula


class ModelMatrixBatch:
    """The model matrices of one batch, stored as the union of their columns.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. A column that several of them contain is
    stored once.
    """

    def __init__(
        self,
        design_by_model_position: Mapping[int, DesignColumns],
        sample_columns: SampleColumns,
    ) -> None:
        self._design_by_model_position = design_by_model_position
        self._sample_columns = sample_columns

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models, see `create_model_matrix_batches`."""
        return tuple(self._design_by_model_position)

    @property
    def dropped_row_index(self) -> frozenset[int]:
        """Positions of the rows that every model of the batch drops.

        They are counted in the frame the batch was built from. The other rows
        are the estimation sample.
        """
        return self._sample_columns.dropped_row_index

    def regression_columns(self) -> tuple[tuple[str, ...], NDArray[np.float64]]:
        """Select the dependent variables and regressors of all models of the batch.

        Returns
        -------
        tuple[tuple[str, ...], NDArray[np.float64]]
            The keys of the columns, see `ModelMatrix.column_keys`, and their
            values, shape ``(n_rows, n_columns)``. Each column is selected once,
            in the order in which the models name it, the dependent variable of
            a model before its regressors.
        """
        keys = tuple(
            dict.fromkeys(
                name
                for design in self._design_by_model_position.values()
                for role in ("dependent", "independent")
                for name in design.names_by_role[role]
            )
        )
        values_by_name = self._sample_columns.values_by_name
        # Columns are contiguous, as the demeaners read them.
        values = np.array([values_by_name[key] for key in keys], dtype=np.float64).T
        return keys, values

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        No two fitted models share arrays: each model of a batch gets a copy of
        its columns. The only model of a batch gets the stored arrays.
        """
        return ModelMatrix(
            self._design_by_model_position[model_position],
            self._sample_columns,
            copy=len(self._design_by_model_position) > 1,
        )


def create_model_matrix_batches(
    formulas: Sequence[Formula],
    data: pd.DataFrame,
    *,
    weights: str | None,
    offset: str | None,
    drop_singletons: bool,
    drop_intercept: bool,
) -> Iterator[ModelMatrixBatch]:
    """Build the model matrices of one sample split and yield them batch by batch.

    The engine fits all formulas in one call, on the rows that are valid in
    every formula. The models with the same fixed effects form one batch: they
    also share the weights, so they lose the same rows afterwards, those with
    zero weight and singletons.

    The columns of a batch are copied out of the fitted formulas only when the
    batch is requested. The fitted formulas of all batches stay in memory until
    the last one is fitted.

    Parameters
    ----------
    formulas : Sequence[Formula]
        One formula per model. A batch names its models by their positions in
        this sequence.
    data : pd.DataFrame
        The rows of the sample split. It is not modified.
    weights, offset, drop_singletons, drop_intercept
        As in `create_model_matrix`, for every model.

    Yields
    ------
    ModelMatrixBatch
        One batch per set of fixed effects, in the order of `formulas`.
    """
    sample = FittedSample(formulas, data, weights=weights, offset=offset)

    model_positions_by_fixed_effects: dict[str | None, list[int]] = {}
    for model_position, formula in enumerate(formulas):
        model_positions_by_fixed_effects.setdefault(
            formula.fixed_effects_key, []
        ).append(model_position)
    for model_positions in model_positions_by_fixed_effects.values():
        design_by_model_position: dict[int, DesignColumns] = {}
        column_by_name: dict[str, pl.Series] = {}
        for model_position in model_positions:
            design, columns = sample.columns_of(
                formulas[model_position], drop_intercept=drop_intercept
            )
            design_by_model_position[model_position] = design
            column_by_name |= columns
        sample_columns = SampleColumns.collect(
            sample, design, column_by_name, drop_singletons=drop_singletons
        )
        # The engine's columns hold the input data in memory.
        del columns, column_by_name
        yield ModelMatrixBatch(design_by_model_position, sample_columns)
