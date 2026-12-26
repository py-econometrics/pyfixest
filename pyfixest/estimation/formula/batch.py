from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.estimation.formula.errors import FactorEvaluationError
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
                column.name
                for design in self._design_by_model_position.values()
                for column in [*design.dependent, *design.independent]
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
    naming_model: Callable[[Formula], AbstractContextManager[None]],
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
    naming_model : Callable[[Formula], AbstractContextManager[None]]
        Returns the context in which the model matrix of a formula is built,
        so that the caller can add the model's name to an error.

    Yields
    ------
    ModelMatrixBatch
        One batch per set of fixed effects, in the order of `formulas`.
    """
    sample = _fit_naming_model(
        formulas, data, weights=weights, offset=offset, naming_model=naming_model
    )
    sample.warn_about_dropped_rows(formulas)

    model_positions_by_fixed_effects: dict[str | None, list[int]] = {}
    for model_position, formula in enumerate(formulas):
        model_positions_by_fixed_effects.setdefault(
            formula.fixed_effects_key, []
        ).append(model_position)
    for model_positions in model_positions_by_fixed_effects.values():
        design_by_model_position: dict[int, DesignColumns] = {}
        for model_position in model_positions:
            formula = formulas[model_position]
            with naming_model(formula):
                design_by_model_position[model_position] = sample.columns_of(
                    formula, drop_intercept=drop_intercept
                )
        yield ModelMatrixBatch(
            design_by_model_position,
            SampleColumns.collect(
                sample,
                list(design_by_model_position.values()),
                drop_singletons=drop_singletons,
            ),
        )


def _fit_naming_model(
    formulas: Sequence[Formula],
    data: pd.DataFrame,
    *,
    weights: str | None,
    offset: str | None,
    naming_model: Callable[[Formula], AbstractContextManager[None]],
) -> FittedSample:
    """Fit all formulas together, and name the formula that makes this fail.

    The engine's error does not say which formula it concerns. After an error
    the formulas are fitted one by one until one fails as well.
    """
    try:
        return FittedSample.fit(formulas, data, weights=weights, offset=offset)
    except FactorEvaluationError:
        for formula in formulas:
            with naming_model(formula):
                FittedSample.fit([formula], data, weights=weights, offset=offset)
        raise
