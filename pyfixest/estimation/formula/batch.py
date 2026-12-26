from __future__ import annotations

from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager
from functools import partial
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
    sample, fixed effects and weights. Their model matrices have the same rows
    and equal fixed effects: the same level codes and varying-slope variables.
    A column that several of them contain is stored once.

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
        # Each model matrix without its columns, and the union positions of
        # its columns by name, indexed by model position.
        self._matrix_parts_by_model: dict[
            int, tuple[ModelMatrix, dict[Hashable, int]]
        ] = {}
        # The first model's arrays can be handed out once, until the union grows.
        self._first_model_arrays_available = True
        # The union positions of the first model's fixed-effect columns.
        self._fixed_effect_positions: tuple[int, ...] = ()

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models, see `create_model_matrix_batches`."""
        return tuple(self._matrix_parts_by_model)

    def _add(self, model: int, model_matrix: ModelMatrix) -> bool:
        """Store the columns of `model_matrix` that the union does not hold yet.

        The union holds a column when it stores equal values under the
        column's key. Two models can encode different values under one key:
        a contrast depends on the levels in the rows without missing values,
        and a function from `context` can return other values on each call.
        Such a column is stored again, for its model alone.

        The level codes and varying-slope variables of a later model's fixed
        effects must equal the first model's columns. Otherwise its fixed
        effects differ from the batch's: nothing is stored and the method
        returns False.
        """
        data = model_matrix._data
        column_keys = model_matrix._stored_column_keys()
        n_stored_columns = self.columns.shape[1]
        union_column_positions: list[int] = []
        new_column_indices: list[int] = []
        # Reuse matching columns and assign positions to columns that must be added.
        for index, key in enumerate(column_keys):
            position = self._first_column_position_by_key.get(key)
            if position is None or not self.columns[position].equals(
                data.iloc[:, index]
            ):
                position = n_stored_columns + len(new_column_indices)
                new_column_indices.append(index)
            union_column_positions.append(position)
        fixed_effect_positions = tuple(
            union_column_positions[data.columns.get_loc(name)]
            for name in model_matrix._fixed_effect_column_names()
        )
        if not self._matrix_parts_by_model:
            self._fixed_effect_positions = fixed_effect_positions
        elif fixed_effect_positions != self._fixed_effect_positions:
            return False
        for index in new_column_indices:
            self._first_column_position_by_key.setdefault(
                column_keys[index], union_column_positions[index]
            )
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
        position_by_name = dict(zip(data.columns, union_column_positions, strict=True))
        self._matrix_parts_by_model[model] = (
            model_matrix._with_data(
                pd.DataFrame(index=self.columns.index),
                position_in_batch_by_column=position_by_name,
            ),
            position_by_name,
        )
        return True

    def regression_columns(self) -> pd.DataFrame:
        """Select the dependent variables and regressors of all models of the batch.

        The columns are labeled by their positions in the union. Each is
        selected once, in the order in which the models name it, the dependent
        variable of a model before its regressors.
        """
        positions = dict.fromkeys(
            position
            for metadata, _ in self._matrix_parts_by_model.values()
            for role in ("dependent", "independent")
            for position in metadata.storage_positions(role)
        )
        return self.columns[list(positions)]

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        Each call returns a model matrix with arrays of its own, so that no
        two fitted models share them. The model matrix knows the positions of
        its columns in the union. While the union is the first model's
        frame, the first model that takes all of it gets that frame, so a
        single fit makes no copy.
        """
        metadata, position_by_name = self._matrix_parts_by_model[model_position]
        names, positions = position_by_name.keys(), list(position_by_name.values())
        if self._first_model_arrays_available and positions == list(
            self.columns.columns
        ):
            self._first_model_arrays_available = False
            return metadata._with_data(
                _relabeled(self.columns, names),
                position_in_batch_by_column=position_by_name,
            )
        columns = self.columns[positions]
        return metadata._with_data(
            _relabeled(columns, names).copy(),
            position_in_batch_by_column=position_by_name,
        )


def create_model_matrix_batches(
    formulas: Sequence[Formula],
    data: pd.DataFrame,
    *,
    weights: str | None,
    offset: str | None,
    drop_singletons: bool,
    drop_intercept: bool,
    context: Mapping[str, Any],
    naming_model: Callable[[Formula], AbstractContextManager[None]],
) -> Iterator[ModelMatrixBatch]:
    """Build the model matrices of one sample split and yield them batch by batch.

    Each model matrix is built on its own. Models whose model matrices drop
    the same rows and have equal fixed effects form one batch. Fixed effects
    are equal when their formulas render them the same and their level codes
    and varying-slope variables have equal values; a function from `context`
    can return other values for each model. All models share the weights, so
    the models of a batch do too.

    The batches of one set of fixed effects are built together, because the
    rows a model drops decide its batch, and only when the first of them is
    requested. A caller that fits each batch before it requests the next one
    therefore holds the model matrices of one set of fixed effects at a time.

    Parameters
    ----------
    formulas : Sequence[Formula]
        One formula per model. A batch names its models by their positions in
        this sequence. A formula that occurs twice is evaluated twice.
    data : pd.DataFrame
        The rows of the sample split. It is not modified.
    weights, offset, drop_singletons, drop_intercept, context
        Passed to `create_model_matrix` for every model.
    naming_model : Callable[[Formula], AbstractContextManager[None]]
        Returns the context in which the model matrix of a formula is built,
        so that the caller can add the model's name to an error.

    Yields
    ------
    ModelMatrixBatch
        The batches of the first set of fixed effects in `formulas`, then those
        of the next. Within a set they are in the order of their first models.
    """
    build_model_matrix = partial(
        create_model_matrix,
        data=data,
        weights=weights,
        offset=offset,
        drop_singletons=drop_singletons,
        drop_intercept=drop_intercept,
        context=context,
    )
    model_positions_by_fixed_effects: dict[str | None, list[int]] = {}
    for model_position, formula in enumerate(formulas):
        model_positions_by_fixed_effects.setdefault(
            formula.fixed_effects_key, []
        ).append(model_position)
    for model_positions in model_positions_by_fixed_effects.values():
        yield from _batches_by_dropped_rows(
            {position: formulas[position] for position in model_positions},
            build_model_matrix=build_model_matrix,
            naming_model=naming_model,
        )


def _batches_by_dropped_rows(
    formula_by_model_position: Mapping[int, Formula],
    *,
    build_model_matrix: Callable[[Formula], ModelMatrix],
    naming_model: Callable[[Formula], AbstractContextManager[None]],
) -> Iterable[ModelMatrixBatch]:
    """Build the model matrices of one set of fixed effects and group them.

    Models whose model matrices drop the same rows and whose fixed effects
    have equal values form one batch. The batches are in the order of their
    first models.
    """
    batches: list[ModelMatrixBatch] = []
    batches_by_dropped_rows: dict[frozenset[int], list[ModelMatrixBatch]] = {}
    for model_position, formula in formula_by_model_position.items():
        with naming_model(formula):
            model_matrix = build_model_matrix(formula)
            dropped_row_index = model_matrix.dropped_row_index
            candidates = batches_by_dropped_rows.setdefault(dropped_row_index, [])
            if not any(
                batch._add(model_position, model_matrix) for batch in candidates
            ):
                batch = ModelMatrixBatch(dropped_row_index)
                batch._add(model_position, model_matrix)
                candidates.append(batch)
                batches.append(batch)
        # The batch has stored it; free it before the next one is built.
        del model_matrix
    return batches
