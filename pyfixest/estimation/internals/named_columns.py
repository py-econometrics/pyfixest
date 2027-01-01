"""Columns of one matrix that several models read by name."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, kw_only=True)
class NamedColumns:
    """The columns that the models of one batch share.

    Attributes
    ----------
    values : NDArray[np.float64]
        One column per name, read-only because the models share them.
    names : tuple[str, ...]
        The name that each column of `values` has in the batch.
    """

    values: NDArray[np.float64]
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        self.values.setflags(write=False)

    def select(self, names: Sequence[str]) -> NDArray[np.float64]:
        """Return the columns with these names, in that order and read-only."""
        index_by_name = {name: i for i, name in enumerate(self.names)}
        column_indices = [index_by_name[name] for name in names]
        first_index = column_indices[0] if column_indices else 0
        end_index = first_index + len(column_indices)
        if column_indices == list(range(first_index, end_index)):
            # Neighbouring columns need no copy. The models of a batch then share
            # memory, but one of them keeps the columns of the whole batch alive.
            return self.values[:, first_index:end_index]
        selected = np.asfortranarray(self.values[:, column_indices])
        selected.setflags(write=False)
        return selected
