from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np

from pyfixest.estimation.internals.inference import (
    InferenceUpdate,
    QuantileVcovInputs,
)
from pyfixest.estimation.internals.literals import QuantregMethodOptions
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    QuantregEstimationOptions,
    VcovSpec,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.quantreg.frisch_newton_ip import QuantregSolution

if TYPE_CHECKING:
    from pyfixest.estimation.estimators.quantile import QuantileComponents


class Quantreg(Feols):
    """Fitted quantile regression model returned by `pf.quantreg()`.

    Passing multiple quantiles returns a `FixestMulti` container instead.

    Attributes
    ----------
    options : QuantregEstimationOptions
        Fitted quantile, solver variant, tolerance, iteration limit, seed, and
        shared estimation options.
    solution : QuantregSolution
        Solver coefficients, convergence flag, iteration index, and primal/dual
        iterates. With `multi_method="cfm2"`, only the central quantile retains
        a solver solution. Removed by `lean=True`.
    fitted_values : FittedValues
        Fitted conditional quantiles in estimation-sample order (`link` and
        `response` are identical). Removed by `lean=True`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.quantreg("Y ~ X1 + X2", pf.get_data(), quantile=0.5)
    fit.tidy()
    ```

    ```{python}
    fits = pf.quantreg("Y ~ X1 + X2", pf.get_data(), quantile=[0.25, 0.5, 0.75])
    pf.etable(fits)
    ```

    Notes
    -----
    Fixed effects and observation weights are unsupported. Supported variance
    estimators are `"nid"`, `"iid"`, `"hetero"` (and its HC aliases), and
    one-way `"CRV1"`. See [model support](/reference-guide/model-support.qmd)
    for other operations.

    The interior-point solver follows Portnoy and Koenker (1997),
    [Statistical Science](https://doi.org/10.1214/ss/1030037960).

    See Also
    --------
    [pf.quantreg()](/reference/estimation.api.quantreg.quantreg.qmd),
    [pf.qplot()](/reference/report.qplot.qmd),
    [quantile regression tutorial](/tutorials/quantile-regression.qmd).
    """

    @property
    def options(self) -> QuantregEstimationOptions:
        """Estimation options of a quantile-regression fit."""
        return cast(QuantregEstimationOptions, self._options)

    # Quantile loss fit: no single least-squares solve to shortcut.
    _closed_form_ols = False

    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=False,
        hac_inference=False,
        multiway_clustering=False,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=True,
        prediction_inference=False,
        fixed_effect_recovery=False,
        randomization_inference=False,
        sherman_morrison_update=False,
        anytime_valid_inference=False,
    )

    solution: QuantregSolution

    def __init__(
        self, components: QuantileComponents, inference: InferenceUpdate
    ) -> None:
        omitted = self._init_components(components, inference)
        if "within_data" not in omitted:
            self.within_data = components.within_data
        if "_u_hat" not in omitted:
            self._u_hat = components.residuals
        self._method_map = components.solver_by_method
        self._fit = components.solver_by_method[components.options.method]
        # "cfm2" solves only the central quantile; elsewhere the attribute is absent.
        if components.solution is not None and "solution" not in omitted:
            self.solution = components.solution

    def _vcov_inputs(self) -> QuantileVcovInputs:
        "Pass the fit's stored values to the quantile variance estimators."
        require_retained(self, "vcov", "within_data", "_u_hat")
        return QuantileVcovInputs(
            design=self.within_data.design,
            response=self.within_data.response,
            residuals=self._u_hat,
            coefficients=self._beta_hat,
            quantile=self.options.quantile,
            n_rows=self.sample_info.n_rows,
            method=cast(QuantregMethodOptions, self.model.method),
            fit=self._fit,
        )

    def _check_vcov_support(self, spec: VcovSpec) -> None:
        """Accept ``"nid"``, which only quantile regression supports."""
        if spec.vcov_type != "nid":
            super()._check_vcov_support(spec)

    @property
    def objective_value(self):
        """Return the total check loss `sum(u * (tau - I(u < 0)))` of the fit.

        This is the objective that quantile regression minimizes, as reported
        by `rho` in R `quantreg`. Unavailable after `lean=True`.
        """
        require_retained(self, "objective_value", "_u_hat")
        return np.sum(self._u_hat * (self.options.quantile - (self._u_hat < 0)))
