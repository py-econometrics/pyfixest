from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

import pandas as pd

from pyfixest.estimation.formula.model_matrix import ModelMatrix, create_model_matrix
from pyfixest.estimation.formula.parse import Formula


class ModelMatrixBatch:
    """The model matrices of one batch, with the columns they share stored once.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. Their model matrices have the same rows.

    Attributes
    ----------
    dropped_row_index : frozenset[int]
        Positions of the rows that every model of the batch drops, counted in
        the frame the batch was built from. The other rows are its estimation
        sample.
    """

    def __init__(self, dropped_row_index: frozenset[int]) -> None:
        self.dropped_row_index = dropped_row_index
        # A column's id is its position in this list: the same id, the same values.
        self._stored_columns: list[pd.Series] = []
        self._column_ids_by_name: dict[Hashable, list[int]] = {}
        # Each knows the ids of the stored columns that fill it when it is handed out.
        self._empty_model_matrix_by_model_position: dict[int, ModelMatrix] = {}

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models, see `create_model_matrix_batches`.

        `Y ~ sw(X1, X2, X3)` with missing values in `X2` alone gives one batch with
        the positions `(0, 2)` and one with `(1,)`.
        """
        return tuple(self._empty_model_matrix_by_model_position)

    def _accepts(self, candidate: ModelMatrix) -> bool:
        """Say whether a model has the rows, fixed effects and weights of the batch.

        Equal names do not imply equal values, see `_add`. The models of a batch
        are demeaned together, so the values are compared.
        """
        if candidate.dropped_row_index != self.dropped_row_index:
            return False
        # The later models were accepted for being equal to the first one.
        first_model_matrix = self._empty_model_matrix_by_model_position[
            self.model_positions[0]
        ]
        names_to_compare = [
            *(first_model_matrix._fixed_effects_column_names or []),
            *first_model_matrix._slope_column_by_term.values(),
            *(first_model_matrix._weights_column_names or []),
        ]
        for name in names_to_compare:
            column_id = first_model_matrix._column_id_by_name[name]
            stored_column = self._stored_columns[column_id]
            if not stored_column.equals(candidate._data[name]):
                return False
        return True

    def _add(self, model_position: int, model_matrix: ModelMatrix) -> None:
        """Add a model, storing only the columns that the batch does not hold yet.

        Columns with equal names can hold different values: `i(f, X1)` and
        `i(f, np.exp(X1))` name their columns alike, a contrast depends on the
        levels in the rows without missing values, and a function from `context`
        can return other values on each call. A stored column is therefore reused
        only when its values are equal.
        """
        is_first_model = not self._empty_model_matrix_by_model_position
        column_id_by_name: dict[Hashable, int] = {}
        for name, column in model_matrix._data.items():
            known_column_ids = self._column_ids_by_name.setdefault(name, [])
            column_id = next(
                (i for i in known_column_ids if self._stored_columns[i].equals(column)),
                None,
            )
            if column_id is None:
                column_id = len(self._stored_columns)
                # A copy lets pandas 2 free the other columns of a later model.
                self._stored_columns.append(column if is_first_model else column.copy())
                known_column_ids.append(column_id)
            column_id_by_name[name] = column_id
        no_columns = model_matrix._data[[]]
        self._empty_model_matrix_by_model_position[model_position] = (
            model_matrix._with_data(no_columns, column_id_by_name=column_id_by_name)
        )

    def columns_to_demean(self) -> pd.DataFrame:
        """Select the columns that OLS or IV models demean, for all models at once.

        These are the dependent variables, regressors, endogenous regressors and
        instruments. A column that several models use occurs once. The columns
        are labeled by their ids.
        """
        columns: dict[int, pd.Series] = {}
        for model_matrix in self._empty_model_matrix_by_model_position.values():
            names = [
                *(model_matrix._dependent_column_names or []),
                *(model_matrix._independent_column_names or []),
                *(model_matrix._endogenous_column_names or []),
                *(model_matrix._instruments_column_names or []),
            ]
            for column_id in model_matrix._column_ids(names):
                columns[column_id] = self._stored_columns[column_id]
        # Shares memory with the stored columns, so it must only be read.
        return pd.DataFrame(columns, copy=False)

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        No two fitted models share arrays: each model of a batch gets a copy of
        its columns. The only model of a batch gets the stored arrays, so a
        single fit makes no copy.
        """
        empty_model_matrix = self._empty_model_matrix_by_model_position[model_position]
        column_id_by_name = empty_model_matrix._column_id_by_name
        columns = {
            name: self._stored_columns[column_id]
            for name, column_id in column_id_by_name.items()
        }
        is_only_model = len(self._empty_model_matrix_by_model_position) == 1
        return empty_model_matrix._with_data(
            pd.DataFrame(columns, copy=not is_only_model),
            column_id_by_name=column_id_by_name,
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
    name_model_in_errors: Callable[[Formula], AbstractContextManager[None]],
) -> list[ModelMatrixBatch]:
    """Build the model matrices of formulas with the same fixed effects as batches.

    Each model matrix is built on its own. Models whose model matrices drop
    the same rows and hold equal fixed effects and weights form one batch.

    Parameters
    ----------
    formulas : Sequence[Formula]
        One formula per model matrix, all with the same fixed effects. A batch names
        its models by their positions in this sequence. A formula that occurs
        twice is evaluated twice.
    data : pd.DataFrame
        The rows of the sample split. It is not modified.
    weights, offset, drop_singletons, drop_intercept, context
        Passed to `create_model_matrix` for every model.
    name_model_in_errors : Callable[[Formula], AbstractContextManager[None]]
        Returns the context in which the model matrix of a formula is built,
        so that the caller can add the model's name to an error.

    Returns
    -------
    list[ModelMatrixBatch]
        The batches in the order of their first models.
    """
    batches: list[ModelMatrixBatch] = []
    for model_position, formula in enumerate(formulas):
        with name_model_in_errors(formula):
            model_matrix = create_model_matrix(
                formula=formula,
                data=data,
                weights=weights,
                offset=offset,
                drop_singletons=drop_singletons,
                drop_intercept=drop_intercept,
                context=context,
            )
            batch = next((b for b in batches if b._accepts(model_matrix)), None)
            if batch is None:
                batch = ModelMatrixBatch(model_matrix.dropped_row_index)
                batches.append(batch)
            batch._add(model_position, model_matrix)
        # The batch has stored it; free it before the next one is built.
        del model_matrix
    return batches
