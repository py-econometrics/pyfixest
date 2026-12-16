from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import Any

import pandas as pd

from pyfixest.estimation.formula.model_matrix import (
    ColumnKey,
    ModelMatrix,
    create_model_matrix,
)
from pyfixest.estimation.formula.parse import Formula


def _relabeled(data: pd.DataFrame, column_labels: Iterable[Hashable]) -> pd.DataFrame:
    """Return `data` under `column_labels`, sharing its arrays.

    `DataFrame.set_axis()` copies the arrays where pandas runs without
    copy-on-write.
    """
    # Keep the data arrays shared while giving the new frame its own labels.
    relabeled = data.copy(deep=False)
    relabeled.columns = pd.Index(column_labels)
    return relabeled


class ModelMatrixBatch:
    """The model matrices of one batch, stored as the union of their columns.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. Their model matrices have the same rows,
    and a column that several of them contain is stored once.

    Attributes
    ----------
    dropped_row_index : frozenset[int]
        Positions of the rows that every model of the batch drops, counted in
        the frame the batch was built from. The other rows are its estimation
        sample.
    columns : pd.DataFrame
        The union of the models' columns on the estimation sample, labeled by
        position.
    """

    def __init__(self, dropped_row_index: frozenset[int]) -> None:
        self.dropped_row_index = dropped_row_index
        self.columns = pd.DataFrame()
        # The position in the union of the first column with each key.
        self._first_column_position_by_key: dict[ColumnKey, int] = {}
        # Each model matrix without its columns, plus their union positions
        # and original names, indexed by model position.
        self._matrix_parts_by_model: dict[
            int, tuple[ModelMatrix, tuple[int, ...], tuple[Hashable, ...]]
        ] = {}
        # The first model's arrays can be handed out once, until the union grows.
        self._first_model_arrays_available = True

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions at which `ModelMatrixBatcher` received the batch's models."""
        return tuple(self._matrix_parts_by_model)

    def _add(self, model: int, model_matrix: ModelMatrix) -> None:
        """Store the columns of `model_matrix` that the union does not hold yet.

        The union holds a column when it stores equal values under the
        column's key. Two models can encode different values under one key:
        a contrast depends on the levels in the rows without missing values,
        and a function from `context` can return other values on each call.
        Such a column is stored again, for its model alone.
        """
        data = model_matrix._data
        n_stored_columns = self.columns.shape[1]
        union_column_positions: list[int] = []
        new_column_indices: list[int] = []
        # Reuse matching columns and assign positions to columns that must be added.
        for index, key in enumerate(model_matrix._stored_column_keys()):
            position = self._first_column_position_by_key.get(key)
            if position is None or not self.columns[position].equals(
                data.iloc[:, index]
            ):
                position = n_stored_columns + len(new_column_indices)
                new_column_indices.append(index)
                self._first_column_position_by_key.setdefault(key, position)
            union_column_positions.append(position)
        if not self._matrix_parts_by_model:
            # The first model's frame becomes the union as it is.
            self.columns = _relabeled(data, union_column_positions)
        elif new_column_indices:
            # No copy: every column has a buffer of its own, so the union keeps
            # none of the model's other columns alive.
            new_columns = _relabeled(
                data.iloc[:, new_column_indices],
                range(n_stored_columns, n_stored_columns + len(new_column_indices)),
            )
            self.columns = pd.concat([self.columns, new_columns], axis=1)
            self._first_model_arrays_available = False
        self._matrix_parts_by_model[model] = (
            model_matrix._with_data(pd.DataFrame(index=self.columns.index)),
            tuple(union_column_positions),
            tuple(data.columns),
        )

    def _model_matrix(self, model: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        Each call returns a model matrix with arrays of its own, so that no
        two fitted models share them. The model matrix knows the positions of
        its columns in the union. While the union is the first model's
        frame, the first model that takes all of it gets that frame, so a
        single fit makes no copy.
        """
        metadata, positions, names = self._matrix_parts_by_model[model]
        position_by_name = dict(zip(names, positions, strict=True))
        if self._first_model_arrays_available and positions == tuple(
            self.columns.columns
        ):
            self._first_model_arrays_available = False
            return metadata._with_data(
                _relabeled(self.columns, names),
                position_in_batch_by_column=position_by_name,
            )
        columns = self.columns[list(positions)]
        return metadata._with_data(
            _relabeled(columns, names).copy(),
            position_in_batch_by_column=position_by_name,
        )


class ModelMatrixBatcher:
    """Build the model matrices of one multiple estimation and group them into batches.

    Add the formula of every model that is fitted on `data`. Each model matrix
    is built on its own; models whose model matrices drop the same rows and
    whose formulas have the same fixed effects form one batch. All models
    share the weights, so the models of a batch do too.

    Parameters
    ----------
    data : pd.DataFrame
        The rows the models are fitted on, after sample splitting. It is not
        modified.
    weights, offset, drop_singletons, drop_intercept, context
        Passed to `create_model_matrix` for every model.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        weights: str | None = None,
        offset: str | None = None,
        drop_singletons: bool = False,
        drop_intercept: bool = False,
        context: int | Mapping[str, Any] = 0,
    ) -> None:
        self._data = data
        self._weights = weights
        self._offset = offset
        self._drop_singletons = drop_singletons
        self._drop_intercept = drop_intercept
        self._context = context
        self._batches: dict[tuple[str | None, frozenset[int]], ModelMatrixBatch] = {}
        self._batch_by_model_position: dict[int, ModelMatrixBatch] = {}

    def add(self, formula: Formula) -> int:
        """Build the model matrix of one model and store it in its batch.

        Returns the model's position, which its batch lists in `model_positions`
        and `model_matrix()` takes.
        """
        model_matrix = create_model_matrix(
            formula=formula,
            data=self._data,
            weights=self._weights,
            offset=self._offset,
            drop_singletons=self._drop_singletons,
            drop_intercept=self._drop_intercept,
            context=self._context,
        )
        dropped_row_index = model_matrix.dropped_row_index
        key = (formula.fixed_effects_key, dropped_row_index)
        if key not in self._batches:
            self._batches[key] = ModelMatrixBatch(dropped_row_index)
        model_position = len(self._batch_by_model_position)
        self._batches[key]._add(model_position, model_matrix)
        self._batch_by_model_position[model_position] = self._batches[key]
        return model_position

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model, with arrays of its own."""
        batch = self._batch_by_model_position[model_position]
        return batch._model_matrix(model_position)

    @property
    def batches(self) -> tuple[ModelMatrixBatch, ...]:
        """The batches, in the order in which their first models were added."""
        return tuple(self._batches.values())
