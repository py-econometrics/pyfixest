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

import pandas as pd

from pyfixest.estimation.formula.errors import FactorEvaluationError
from pyfixest.estimation.formula.model_matrix import ColumnKey, ModelMatrix
from pyfixest.estimation.formula.model_spec import FittedSample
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
        # Each model matrix without its columns, and the union positions of
        # its columns by name, indexed by model position.
        self._matrix_parts_by_model: dict[
            int, tuple[ModelMatrix, dict[Hashable, int]]
        ] = {}
        # The first model's arrays can be handed out once, until the union grows.
        self._first_model_arrays_available = True

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models, see `create_model_matrix_batches`."""
        return tuple(self._matrix_parts_by_model)

    def _add(self, model: int, model_matrix: ModelMatrix) -> None:
        """Store the columns of `model_matrix` that the union does not hold yet.

        The union holds a column when it stores equal values under the
        column's key. The formulas of a sample split are fitted together, so
        equal keys mean equal values; the comparison guards against a column
        that the engine encodes differently in two formulas.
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
            # Copy: the model matrix stores its columns in one block, so a view of
            # one would keep the model's other columns in memory.
            new_columns = _relabeled(
                data.iloc[:, new_column_indices].copy(),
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
    naming_model: Callable[[Formula], AbstractContextManager[None]],
) -> Iterator[ModelMatrixBatch]:
    """Build the model matrices of one sample split and yield them batch by batch.

    The engine fits all formulas in one call, on the rows that are valid in
    every formula. Models with the same fixed effects that lose the same rows
    afterwards, such as singletons, form one batch. All models share the
    weights, so the models of a batch do too.

    The model matrices of one set of fixed effects are copied out of the fitted
    formulas only when the first of its batches is requested. The fitted
    formulas of all sets stay in memory until the last batch is fitted.

    Parameters
    ----------
    formulas : Sequence[Formula]
        One formula per model. A batch names its models by their positions in
        this sequence.
    data : pd.DataFrame
        The rows of the sample split. It is not modified.
    weights, offset, drop_singletons, drop_intercept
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
    sample = _fit_naming_model(
        formulas, data, weights=weights, offset=offset, naming_model=naming_model
    )
    sample.warn_about_dropped_rows(formulas)

    def build_model_matrix(formula: Formula) -> ModelMatrix:
        return ModelMatrix(
            sample,
            formula,
            drop_singletons=drop_singletons,
            drop_intercept=drop_intercept,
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


def _batches_by_dropped_rows(
    formula_by_model_position: Mapping[int, Formula],
    *,
    build_model_matrix: Callable[[Formula], ModelMatrix],
    naming_model: Callable[[Formula], AbstractContextManager[None]],
) -> Iterable[ModelMatrixBatch]:
    """Build the model matrices of one set of fixed effects and group them.

    Models whose model matrices drop the same rows form one batch. The batches
    are in the order of their first models.
    """
    batch_by_dropped_rows: dict[frozenset[int], ModelMatrixBatch] = {}
    for model_position, formula in formula_by_model_position.items():
        with naming_model(formula):
            model_matrix = build_model_matrix(formula)
            dropped_row_index = model_matrix.dropped_row_index
            batch = batch_by_dropped_rows.setdefault(
                dropped_row_index, ModelMatrixBatch(dropped_row_index)
            )
            batch._add(model_position, model_matrix)
        # The batch has stored it; free it before the next one is built.
        del model_matrix
    return batch_by_dropped_rows.values()
