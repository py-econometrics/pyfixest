"""The rows that a multiple estimation fits its models on."""

from __future__ import annotations

import re

import pandas as pd


def common_rows(data: pd.DataFrame, fml: str) -> pd.DataFrame:
    """Keep the rows in which no variable of `fml` is missing.

    pyfixest fits every model of a multiple estimation on these rows, while
    fixest and a separate fit give each model the rows it can use.
    """
    used = [name for name in data.columns if re.search(rf"\b{name}\b", fml)]
    return data.dropna(subset=used)
