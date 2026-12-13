from __future__ import annotations

from collections.abc import Hashable, Iterable

import pandas as pd

from pyfixest.estimation.formula.model_matrix import ColumnKey, ModelMatrix


def _relabeled(columns: pd.DataFrame, labels: Iterable[Hashable]) -> pd.DataFrame:
    """Return `columns` under `labels`, sharing their arrays.

    `DataFrame.set_axis()` copies the arrays where pandas runs without
    copy-on-write.
    """
    relabeled = columns.copy(deep=False)
    relabeled.columns = pd.Index(labels)
    return relabeled


def _copied(columns: pd.DataFrame) -> pd.DataFrame:
    """Copy `columns` in one pass, into one new array per dtype.

    The copy keeps the labels and orders the columns by dtype.
    `DataFrame.copy()` copies every block and then consolidates them, which
    reads each column twice when it is selected from several blocks.
    """
    dtypes = columns.dtypes
    parts = []
    for dtype in dtypes.unique():
        part = columns.loc[:, (dtypes == dtype).to_numpy()]
        parts.append(
            pd.DataFrame(
                part.to_numpy(copy=True),
                index=part.index,
                columns=part.columns,
                copy=False,
            )
        )
    return pd.concat(parts, axis=1)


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
        # Where the first column of each key is stored.
        self._position_by_key: dict[ColumnKey, int] = {}
        # Each model's metadata without its columns, then the positions and
        # the names of its columns.
        self._models: dict[
            int, tuple[ModelMatrix, tuple[int, ...], tuple[Hashable, ...]]
        ] = {}
        # True while the union is the first model's frame and nobody has it.
        self._can_hand_out_union = True

    @property
    def models(self) -> tuple[int, ...]:
        """The positions at which `ModelMatrixBatcher` received the batch's models."""
        return tuple(self._models)

    def _add(self, model: int, model_matrix: ModelMatrix) -> None:
        """Store the columns of `model_matrix` that the union does not hold yet.

        The union holds a column when it stores equal values under the
        column's key. Two models can encode different values under one key:
        a contrast depends on the levels in the rows without missing values,
        and a function from `context` can return other values on each call.
        Such a column is stored again, for its model alone.
        """
        data = model_matrix._data
        n_stored = self.columns.shape[1]
        positions: list[int] = []
        new: list[int] = []
        for index, key in enumerate(model_matrix._stored_column_keys()):
            position = self._position_by_key.get(key)
            if position is None or not self.columns[position].equals(
                data.iloc[:, index]
            ):
                position = n_stored + len(new)
                new.append(index)
                self._position_by_key.setdefault(key, position)
            positions.append(position)
        if not self._models:
            # The first model's frame becomes the union as it is.
            self.columns = _relabeled(data, positions)
        elif new:
            # No copy: every column has a buffer of its own, so the union keeps
            # none of the model's other columns alive.
            new_columns = _relabeled(
                data.iloc[:, new], range(n_stored, n_stored + len(new))
            )
            self.columns = pd.concat([self.columns, new_columns], axis=1)
            self._can_hand_out_union = False
        self._models[model] = (
            model_matrix._with_data(pd.DataFrame(index=self.columns.index)),
            tuple(positions),
            tuple(data.columns),
        )

    def model_matrix(self, model: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        Each call returns a model matrix with arrays of its own, so that no
        two fitted models share them. While the union is the first model's
        frame, the first model that takes all of it gets that frame, so a
        single fit makes no copy.
        """
        metadata, positions, names = self._models[model]
        if self._can_hand_out_union and positions == tuple(self.columns.columns):
            self._can_hand_out_union = False
            return metadata._with_data(_relabeled(self.columns, names))
        columns = self.columns[list(positions)]
        return metadata._with_data(_copied(_relabeled(columns, names)))
