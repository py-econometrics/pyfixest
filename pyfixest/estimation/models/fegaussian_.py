from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from pyfixest.estimation.internals.families import GAUSSIAN, GlmFamily
from pyfixest.estimation.internals.inference import ResidualVariance, SandwichVcovInputs
from pyfixest.estimation.models.feglm_ import Feglm


class Fegaussian(Feglm):
    """Fitted Gaussian GLM returned by `pf.feglm(..., family="gaussian")`.

    Inherits its methods and attributes from `Feglm`, and also populates
    linear fit statistics (`r2`, `adj_r2`, `rmse`) on `fit.fitstat`.

    See Also
    --------
    [pf.feglm()](/reference/estimation.api.feglm.feglm.qmd),
    [Feglm](/reference/estimation.models.feglm_.Feglm.qmd).
    """

    _family: ClassVar[GlmFamily] = GAUSSIAN

    def _vcov_inputs(self) -> SandwichVcovInputs:
        "Use the working residuals for iid inference with the identity link."
        return replace(
            super()._vcov_inputs(),
            iid=ResidualVariance(residuals=self.working_state.working_residuals),
        )
