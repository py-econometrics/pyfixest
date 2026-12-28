"""Matrices kept as factor codes until something reads them as an array."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


class StructuredMatrix:
    """A design, or its scores, kept as an XtX design.

    The solvers and the HC1 and CRV1 estimators use its products, which skip the
    zeros of dummy columns. `to_numpy()` builds the array for everything else.

    Parameters
    ----------
    design : XtX.Design
        The regressors, shape (n_rows, k).
    multiplier : NDArray[np.float64], optional
        Multiplies every row, as the residuals do for scores.
    """

    __slots__ = ("_dense", "design", "multiplier")

    def __init__(
        self, design: Any, multiplier: NDArray[np.float64] | None = None
    ) -> None:
        self.design = design
        self.multiplier = multiplier
        self._dense: NDArray[np.float64] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Number of rows and columns."""
        return self.design.shape

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the array, which is built once."""
        if self._dense is None:
            dense = np.array(self.design, dtype=np.float64, order="C")
            if self.multiplier is not None:
                dense *= self.multiplier[:, None]
            self._dense = dense
        return self._dense

    def without_columns(self, dropped: Sequence[bool]) -> StructuredMatrix:
        """Return the matrix without the columns masked by `dropped`."""
        kept = np.flatnonzero(~np.asarray(dropped, dtype=bool))
        return StructuredMatrix(self.design[:, kept], self.multiplier)

    def scale_rows(self, multiplier: NDArray[np.float64]) -> StructuredMatrix:
        """Return the matrix with row `i` multiplied by `multiplier[i]`."""
        return StructuredMatrix(self.design, multiplier)

    def crossprod(
        self, weights: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Compute ``X' W X``."""
        if self.multiplier is not None:
            squared = self.multiplier**2
            weights = squared if weights is None else weights * squared
        return self.design.crossprod(weights=weights)

    def transpose_product(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute ``X' y`` for a matrix without a row multiplier."""
        return self.design.T @ y

    def __matmul__(self, beta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute ``X @ beta`` for a matrix without a row multiplier."""
        return self.design @ beta

    def group_sums(self, groups: NDArray[Any]) -> NDArray[np.float64]:
        """Sum the rows of each group, shape (n_groups, k)."""
        from XtX import design_statistic

        return design_statistic(
            self.design, "sum", by=groups, weights=self.multiplier
        ).to_numpy()


class ReadsStructuredMatrices:
    """Lets a field hold a `StructuredMatrix` and reads it as an array."""

    __slots__ = ()

    def __getattribute__(self, name: str) -> Any:
        """Return the attribute, with a structured matrix as an array."""
        value = object.__getattribute__(self, name)
        return value.to_numpy() if isinstance(value, StructuredMatrix) else value


def stored(state: ReadsStructuredMatrices, name: str) -> Any:
    """Return a field as it is stored, without building the array."""
    return object.__getattribute__(state, name)
