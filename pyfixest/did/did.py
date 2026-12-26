from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class DID(ABC):
    r"""
    Internal base class for difference-in-differences estimator wrappers.

    Use [pf.event_study()](/reference/did.estimation.event_study.qmd) to fit a model.
    """

    @abstractmethod
    def __init__(
        self,
        data: pd.DataFrame,
        yname: str,
        idname: str,
        tname: str,
        gname: str,
        cluster: str | None = None,
        xfml: str | None = None,
        att: bool = True,
    ):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"Difference-in-differences requires a pandas DataFrame; got {type(data).__name__}."
            )
        for option, column in (
            ("idname", idname),
            ("tname", tname),
            ("gname", gname),
        ):
            if column not in data.columns:
                raise ValueError(
                    f"{option}={column!r} must name an existing column in the panel data. "
                    "Check the column names before fitting. "
                    "See https://pyfixest.org/tutorials/difference-in-differences.html"
                )

        self._data = data.copy()
        self._yname = yname
        self._idname = idname
        self._tname = tname
        self._gname = gname
        self._xfml = xfml
        self._att = att
        self._cluster = cluster

        for option, var in (("tname", self._tname), ("gname", self._gname)):
            if self._data[var].dtype not in [
                "int64",
                "int32",
                "int8",
                "float64",
                "float32",
            ]:
                raise ValueError(
                    f"{option}={var!r} must have dtype int8, int32, int64, float32, "
                    f"or float64; got {self._data[var].dtype}. Convert it to one of "
                    "these dtypes, for example with .astype('int64') for integer "
                    "periods such as 2012 or 201201."
                )

        self._data["is_treated"] = (
            self._data[self._tname] >= self._data[self._gname]
        ) * (self._data[self._gname] > 0)
        # A treated unit may miss its row at `t == gname`. Its cohort is still `gname`
        # if every treated cohort has a unit that is observed both in the reference
        # period `gname - 1` and after treatment. Otherwise a cohort without a
        # reference period would be estimated next to the others.
        ever_treated = self._data.groupby(self._idname)["is_treated"].transform("any")
        at_reference = self._data[self._tname] == self._data[self._gname] - 1
        gname_values = self._data[self._gname]
        has_reference = gname_values[ever_treated].isin(
            gname_values[ever_treated & at_reference]
        )
        treated_since = gname_values if has_reference.all() else self._data[self._tname]
        self._data = self._data.merge(
            self._data.assign(
                first_treated_period=treated_since * self._data["is_treated"]
            )
            .groupby(self._idname)["first_treated_period"]
            .apply(lambda x: x[x > 0].min()),
            on=self._idname,
        )
        self._data["rel_time"] = (
            self._data[self._tname] - self._data["first_treated_period"]
        )
        self._data["first_treated_period"] = (
            self._data["first_treated_period"].replace(np.nan, 0).astype(int)
        )
        self._data["rel_time"] = self._data["rel_time"].replace(np.nan, np.inf)

    @abstractmethod
    def estimate(self):  # noqa: D102
        pass

    @abstractmethod
    def vcov(self):  # noqa: D102
        pass

    @abstractmethod
    def iplot(self):  # noqa: D102
        pass

    @abstractmethod
    def tidy(self):  # noqa: D102
        pass

    @abstractmethod
    def summary(self):  # noqa: D102
        pass
