import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd

from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.demean_ import DemeanCache
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.inference import QuantileVcovInputs
from pyfixest.estimation.internals.literals import QuantregMethodOptions
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    FittedValues,
    ModelDescription,
    QuantregEstimationOptions,
    SampleSplit,
    VcovSpec,
    WithinLinearData,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.quantreg.frisch_newton_ip import (
    QuantregSolution,
    fit_qreg_fn,
    fit_qreg_pfn,
)
from pyfixest.utils.dev_utils import _find_stack_level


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
        self,
        FixestFormula: FixestFormula,
        data: pd.DataFrame,
        *,
        options: QuantregEstimationOptions,
        demean_cache: DemeanCache,
        sample_split: SampleSplit | None = None,
    ) -> None:
        self._init_in_steps(
            FixestFormula=FixestFormula,
            data=data,
            options=options,
            demean_cache=demean_cache,
            sample_split=sample_split,
        )

        warnings.warn(
            """
           The Quantile Regression implementation is experimental and may change in future releases.
           But mostly, we expect the API to remain unchanged.
           """,
            FutureWarning,
            stacklevel=_find_stack_level(),
        )

        quantile = options.quantile
        method = options.method

        self._method_map: dict[str, Callable[..., QuantregSolution]] = {
            "fn": partial(
                self.fit_qreg_fn,
                q=quantile,
                tol=options.quantile_tol,
                maxiter=options.quantile_maxiter,
                beta_init=None,
            ),
            "pfn": partial(
                self.fit_qreg_pfn,
                q=quantile,
                rng=np.random.default_rng(options.seed),
                tol=options.quantile_tol,
                maxiter=options.quantile_maxiter,
                beta_init=None,
            ),
        }

        try:
            self._fit = self._method_map[method]
        except KeyError as exc:
            valid = ", ".join(self._method_map)
            raise ValueError(
                f"`method` must be one of {{{valid}}}; got {method!r}."
            ) from exc

    def _describe_model(self, **kwargs: Any) -> ModelDescription:
        """Name the quantile solver and append the quantile to the model name."""
        description = super()._describe_model(**kwargs)
        return replace(
            description,
            method=f"quantreg_{self.options.method}",
            model_name=f"{description.model_name} (q = {self.options.quantile})",
        )

    def to_array(self):
        "Publish quantile-regression arrays from the formula state."
        response = self.model_matrix.dependent.to_numpy(dtype=np.float64)
        design = self.model_matrix.independent.to_numpy(dtype=np.float64)
        self.within_data = WithinLinearData(response=response, design=design)

    def drop_multicol_vars(self):
        """Remove collinear regressors using the same rank check as OLS.

        Quantile models do not support fixed effects, so `within_data` holds
        the original response and regressor arrays without demeaning.
        """
        self._set_within_data(self._drop_multicollinear_within_data(self.within_data))

    def _check_varying_slopes_support(self) -> None:
        """Defer to the rejection of every fixed effect in `prepare_model_matrix`."""

    def prepare_model_matrix(self, model_matrix: ModelMatrix) -> None:
        "Publish the model matrix and reject fixed effects."
        super().prepare_model_matrix(model_matrix)

        if self.model_matrix.fixed_effects is not None:
            raise NotImplementedError(
                "Fixed effects are not yet supported for Quantile Regression. "
                "Remove the fixed-effects part after '|' from the quantreg() "
                "formula. See https://pyfixest.org/tutorials/quantile-regression.html"
            )

    def get_fit(self) -> None:
        """Fit a quantile regression model using the interior point method."""
        self.to_array()
        self.drop_multicol_vars()

        self.solution = self._fit(
            X=self.within_data.design, Y=self.within_data.response
        )
        self._beta_hat = self.solution.beta

        fitted = self.within_data.design @ self._beta_hat
        self.fitted_values = FittedValues(link=fitted, response=fitted)

        self._u_hat = (
            self.within_data.response.flatten()
            - self.within_data.design @ self._beta_hat
        )

    def _fit_statistics(self) -> FitStatistics:
        """Leave the goodness-of-fit measures of a quantile fit undefined."""
        return FitStatistics()

    def fit_qreg_fn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        q: float,
        tol: float | None = None,
        maxiter: int | None = None,
        beta_init: np.ndarray | None = None,
    ) -> QuantregSolution:
        """Fit a quantile regression model using the Frisch-Newton Interior Point Solver."""
        return fit_qreg_fn(
            X=X,
            Y=Y,
            q=q,
            tol=tol,
            maxiter=maxiter,
            beta_init=beta_init,
            reported_quantile=self.options.quantile,
        )

    def fit_qreg_pfn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        q: float,
        m: float | None = None,
        tol: float | None = None,
        maxiter: int | None = None,
        beta_init: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        eta: float | None = None,
    ) -> QuantregSolution:
        """Fit a quantile regression model using the Frisch-Newton Interior Point Solver with pre-processing."""
        return fit_qreg_pfn(
            X=X,
            Y=Y,
            q=q,
            m=m,
            tol=tol,
            maxiter=maxiter,
            beta_init=beta_init,
            rng=rng,
            eta=eta,
            reported_quantile=self.options.quantile,
        )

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
