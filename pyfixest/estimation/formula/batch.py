from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from pyfixest.estimation.formula.model_matrix import ModelMatrix


class ModelMatrixBatch:
    """The model matrices of one batch, with the columns they share stored once.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. Their model matrices have the same rows.

    Parameters
    ----------
    model_matrix_by_position : Mapping[int, ModelMatrix]
        The model matrices by the positions of their models, see
        `create_model_matrices`. They share one frame.
    """

    def __init__(self, model_matrix_by_position: Mapping[int, ModelMatrix]) -> None:
        self._model_matrix_by_position = model_matrix_by_position

    @property
    def model_positions(self) -> tuple[int, ...]:
        """The positions of the batch's models, see `create_model_matrices`."""
        return tuple(self._model_matrix_by_position)

    def columns_to_demean(self) -> pd.DataFrame:
        """Select the columns that OLS or IV models demean, for all models at once.

        These are the dependent variables, regressors, endogenous regressors and
        instruments. A column that several models use occurs once.
        """
        model_matrices = list(self._model_matrix_by_position.values())
        names = dict.fromkeys(
            name
            for model_matrix in model_matrices
            for role in ("dependent", "independent", "endogenous", "instruments")
            for name in model_matrix._names_by_role.get(role, [])
        )
        return model_matrices[0]._data.loc[:, list(names)]

    def model_matrix(self, model_position: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        No two fitted models share arrays: each model of a batch gets a copy of
        its columns. The only model of a batch gets the stored arrays, so a
        single fit makes no copy.
        """
        model_matrix = self._model_matrix_by_position[model_position]
        if len(self._model_matrix_by_position) == 1:
            return model_matrix
        return model_matrix._with_own_columns()
