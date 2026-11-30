from __future__ import annotations

from typing import ClassVar

from pyfixest.estimation.internals.families import POISSON, GlmFamily
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    poisson_fit_statistics,
)
from pyfixest.estimation.internals.model_state import Capabilities
from pyfixest.estimation.models.feglm_ import Feglm


class Fepois(Feglm):
    """Fitted Poisson model returned by `pf.fepois()`.

    `pf.feglm(..., family="poisson")` returns the same class. Fitted with
    IWLS.

    Attributes
    ----------
    options : GlmEstimationOptions
        Estimation options, IWLS controls, separation check, acceleration, and
        offset expression.
    working_state : GlmWorkingState
        Final IWLS design, working dependent variable, working weights,
        predictors, and residuals. Removed by `lean=True`.
    fitted_values : FittedValues
        Linear predictor and fitted mean in estimation-sample order. Removed by
        `lean=True`.
    sandwich : SandwichComponents
        IWLS scores, weighted Hessian, and its inverse. Removed by `lean=True`.
    fitstat : FitStatistics
        Deviance, likelihood measures, and Pearson statistic. Null likelihood
        and pseudo R-squared are unavailable for weighted fits.
    convergence : bool
        Whether IWLS converged.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.fepois("Y ~ X1 + X2 | f1", pf.get_data(model="Fepois"))
    fit.tidy()
    fit.predict(type="response")[:3]
    ```

    Notes
    -----
    Use `fit.coef().index` for coefficient names. Supported operations are
    listed in [model support](/reference-guide/model-support.qmd). Predictions
    and fixed-effect estimates are on the link scale by default. Prediction
    standard errors and prediction intervals raise `NotImplementedError`.

    See Also
    --------
    [pf.fepois()](/reference/estimation.api.fepois.fepois.qmd),
    [Feglm](/reference/estimation.models.feglm_.Feglm.qmd).
    """

    _family: ClassVar[GlmFamily] = POISSON
    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=True,
        hac_inference=True,
        multiway_clustering=True,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=True,
        prediction_inference=False,
        fixed_effect_recovery=True,
        randomization_inference=True,
        sherman_morrison_update=False,
        anytime_valid_inference=False,
    )

    def _fit_statistics(self) -> FitStatistics:
        "Add the Poisson likelihood measures to the deviance."
        # ``None`` is the allocation-free unweighted path shared with the rest
        # of the estimation core; no vector of ones is materialised.
        return poisson_fit_statistics(
            y=self.model_matrix.dependent.to_numpy().flatten(),
            mu=self.working_state.mu,
            weights=self.observation_weights.values,
            deviance=super()._fit_statistics().deviance,
        )
