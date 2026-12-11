from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from pyfixest.estimation.internals.families import GAUSSIAN, GlmFamily
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    linear_fit_statistics,
)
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

    def _sandwich_vcov_inputs(self) -> SandwichVcovInputs:
        "Use the working residuals for iid inference with the identity link."
        return replace(
            super()._sandwich_vcov_inputs(),
            iid=ResidualVariance(residuals=self.working_state.working_residuals),
        )

    def _fit_statistics(self) -> FitStatistics:
        """Add the linear fit statistics to the deviance.

        Gaussian fits retain their demeaned response and residuals in
        working_state rather than the linear model's within_data and _u_hat.
        The identity link puts those arrays in the units of Y, so they can
        be passed to the same kernel used for OLS. The original response
        comes from model_matrix for the overall R².
        """
        working_state = self.working_state
        return linear_fit_statistics(
            Y=self.model_matrix.dependent.to_numpy(),
            Y_within=working_state.working_response_within.reshape((-1, 1)),
            residuals=working_state.response_residuals,
            weights=self.observation_weights.values,
            N=self.sample_info.n_obs,
            k=self._k,
            k_fe=self.fixef_counts.fixef_dof,
            has_intercept=not self.options.drop_intercept,
            has_fixef=self.model.has_fixef,
            deviance=super()._fit_statistics().deviance,
        )
