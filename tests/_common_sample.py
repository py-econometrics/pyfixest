"""Data on which every model of a multiple estimation uses the same rows."""

from __future__ import annotations

import re

import pandas as pd


def common_rows(data: pd.DataFrame, fml: str) -> pd.DataFrame:
    """Drop the rows in which a variable of `fml` is missing."""
    used = [name for name in data.columns if re.search(rf"\b{name}\b", fml)]
    return data.dropna(subset=used)
