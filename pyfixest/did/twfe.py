from typing import cast

import pandas as pd

from pyfixest.did.did import DID
from pyfixest.estimation import feols
from pyfixest.estimation.models.feols_ import Feols


class TWFE(DID):
    r"""
    Internal wrapper for a two-way fixed-effects treatment model.

    With `att=True`, fits a static model with a single `is_treated`
    coefficient. With `att=False`, fits a dynamic event study with one
    coefficient per event time, using the period before treatment as the
    reference.

    Use [pf.event_study()](/reference/did.estimation.event_study.qmd) to fit a model.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        yname: str,
        idname: str,
        tname: str,
        gname: str,
        xfml: str | None = None,
        att: bool = True,
        cluster: str | None = "idname",
    ) -> None:
        super().__init__(
            data=data,
            yname=yname,
            idname=idname,
            tname=tname,
            gname=gname,
            xfml=xfml,
            att=att,
            cluster=cluster,
        )

        if self._att:
            treatment = "is_treated"
        else:
            # Dynamic TWFE: one indicator per event time, relative to the period
            # before treatment. Never-treated units, and cohorts first treated
            # after the last period, are placed in the reference period: every
            # indicator is zero for them, so they stay in the sample as controls.
            period = self._data[tname]
            cohort = self._data[gname]
            in_panel_cohort = (cohort > 0) & (cohort <= period.max())
            self._data["rel_time"] = (
                (period - cohort).where(in_panel_cohort, -1).astype(int)
            )
            treatment = "i(rel_time, ref=-1)"

        if self._xfml is not None:
            self._fml = f"{yname} ~ {treatment} + {xfml} | {idname} + {tname}"
        else:
            self._fml = f"{yname} ~ {treatment} | {idname} + {tname}"

    def estimate(self):
        """Estimate the TWFE model."""
        _fml = self._fml
        _data = self._data

        fit = cast(Feols, feols(fml=_fml, data=_data))
        self._fit = fit

        return fit

    def vcov(self):
        """
        Variance-covariance matrix.

        The vcov matrix is calculated via the [Feols](/reference/estimation.models.feols_.Feols.qmd) object.

        Notes
        -----
        Method not needed.
        """
        pass

    def iplot(
        self,
        alpha: float = 0.05,
        figsize: tuple[int, int] = (500, 300),
        yintercept: int | None = None,
        xintercept: int | None = None,
        rotate_xticks: int = 0,
        title: str = "TWFE Event Study Estimate",
        coord_flip: bool = False,
    ):
        """Plot TWFE estimates."""
        self.iplot(
            alpha=alpha,
            figsize=figsize,
            yintercept=yintercept,
            xintercept=xintercept,
            rotate_xticks=rotate_xticks,
            title=title,
            coord_flip=coord_flip,
        )

    def tidy(self):  # noqa: D102
        return self.tidy()

    def summary(self):  # noqa: D102
        return self.summary()
