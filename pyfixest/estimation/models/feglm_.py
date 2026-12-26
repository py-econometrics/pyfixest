from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import pandas as pd

from pyfixest.estimation.internals.families import GlmFamily
from pyfixest.estimation.internals.inference import (
    BreadOnly,
    InferenceUpdate,
    SandwichVcovInputs,
)
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    GlmEstimationOptions,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.models.feols_ import (
    Feols,
    PredictionErrorOptions,
    PredictionType,
)
from pyfixest.utils.dev_utils import DataFrameType

if TYPE_CHECKING:
    from pyfixest.estimation.estimators.glm import GlmComponents


class Feglm(Feols):
    """Fitted generalized linear model returned by `pf.feglm()`.

    The `family` argument selects the subclass: `Felogit`, `Feprobit`,
    `Fegaussian`, or `Fepois`.

    Attributes
    ----------
    options : GlmEstimationOptions
        Estimation options plus IWLS tolerance, iteration limit, separation
        check, and acceleration.
    working_state : GlmWorkingState
        Final IWLS working dependent variable, design, working weights, and
        working residuals. Removed by `lean=True`.
    fitted_values : FittedValues
        Linear predictor (`link`) and fitted mean (`response`), in
        estimation-sample order. Removed by `lean=True`.
    sandwich : SandwichComponents
        Final scores, weighted Hessian, and its inverse. Removed by `lean=True`.
    convergence : bool
        Whether IWLS converged.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    data["Y_bin"] = (data["Y"] > 0).astype(int)
    fit = pf.feglm("Y_bin ~ X1 + X2 | f1", data, family="logit")
    fit.tidy()
    fit.predict(type="response")[:3]
    ```

    Notes
    -----
    Supported operations differ by family; see
    [model support](/reference-guide/model-support.qmd). Predictions and
    fixed-effect estimates are on the link scale by default; pass
    `type="response"` to `predict()` for predicted means or probabilities.

    Fixed effects are absorbed within IWLS following Stammann (2018),
    [arXiv:1707.01815](https://arxiv.org/abs/1707.01815).

    See Also
    --------
    [pf.feglm()](/reference/estimation.api.feglm.feglm.qmd),
    [Fepois](/reference/estimation.models.fepois_.Fepois.qmd).
    """

    @property
    def options(self) -> GlmEstimationOptions:
        """Estimation options plus IWLS tolerance, iteration limit, separation checks."""
        return cast(GlmEstimationOptions, self._options)

    # Iterative IRLS fit: no single least-squares solve to shortcut.
    _closed_form_ols = False
    # Link, variance, deviance, and method name; each subclass declares one.
    _family: ClassVar[GlmFamily]

    # No CRV3: the inherited slow jackknife refits with the linear/Poisson
    # APIs and cannot yet preserve a generic GLM family's estimation contract.
    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=False,
        hac_inference=True,
        multiway_clustering=True,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=True,
        prediction_inference=False,
        fixed_effect_recovery=True,
        randomization_inference=False,
        sherman_morrison_update=False,
        anytime_valid_inference=False,
    )

    def __init__(self, components: GlmComponents, inference: InferenceUpdate) -> None:
        omitted = self._init_components(components, inference)
        if "working_state" not in omitted:
            self.working_state = components.working_state
        if "sandwich" not in omitted:
            self.sandwich = components.sandwich
        self.convergence = components.convergence

    def _prediction_design(self) -> np.ndarray:
        """Supply the final IWLS design to the inherited predict() method.

        Unlike linear models, GLMs store this coefficient-ordered design in
        working_state. It is not multiplied by square-root working weights.
        """
        require_retained(self, "predict", "working_state")
        return self.working_state.design_within

    def _fixef_dependent(self) -> np.ndarray:
        """Return the linear predictor net of the offset for `fixef()`.

        The fixed effects are recovered from the estimated linear predictor,
        equation (5.2) in Stammann (2018), http://arxiv.org/abs/1707.01815;
        the observed response is not used. The linear predictor includes
        the offset; subtracting it makes `sumFE` the pure fixed-effect
        contribution, so predict() can add the offset back from newdata
        without double-counting.
        """
        eta = self.fitted_values.link
        if self.options.offset is not None:
            offset = self.model_matrix.offset
            assert offset is not None
            eta = eta - offset.to_numpy().flatten()
        return eta

    def _vcov_inputs(self) -> SandwichVcovInputs:
        "Pass the final IWLS iteration to the sandwich variance estimators."
        # The IWLS design is unpremultiplied, so the HC2/HC3 leverage takes the
        # final IWLS weights, which already contain the observation weights.
        require_retained(
            self, "vcov", "working_state", "sandwich", "observation_weights"
        )
        working_state = self.working_state
        return self._sandwich_inputs(
            design=working_state.design_within,
            iid=BreadOnly(),
            normal_equation_weights=working_state.working_weights,
        )

    def resid(self, type: str = "response") -> np.ndarray:
        """Return residuals from a fitted GLM.

        Parameters
        ----------
        type : str, optional
            Residual type: `"response"` (default) or `"working"`.

        Returns
        -------
        np.ndarray
            A flat array of length `fit.sample_info.n_rows`, in estimation-sample
            order. `type="response"` returns `Y - mu` (in the dependent
            variable's units); `type="working"` returns working residuals from
            the final IWLS iteration.

        Notes
        -----
        Unavailable after `lean=True`.

        Examples
        --------
        ```{python}
        import pyfixest as pf

        fit = pf.fepois("Y ~ X1", pf.get_data(model="Fepois"))
        fit.resid(type="response")[:3]
        ```
        """
        if type not in {"response", "working"}:
            raise ValueError("type must be one of 'response' or 'working'.")
        require_retained(self, "resid", "working_state")
        if type == "response":
            return self.working_state.response_residuals.flatten()
        return self.working_state.working_residuals.flatten()

    def predict(
        self,
        newdata: DataFrameType | None = None,
        atol: float = 1e-6,
        btol: float = 1e-6,
        type: PredictionType = "link",
        se_fit: bool | None = False,
        interval: PredictionErrorOptions | None = None,
        alpha: float = 0.05,
    ) -> np.ndarray | pd.DataFrame:
        """Return predicted values from a fitted GLM.

        Unseen fixed-effect or categorical levels in `newdata` produce `NaN`
        predictions.

        Parameters
        ----------
        newdata : DataFrameType, optional
            A Narwhals-compatible DataFrame for out-of-sample prediction. If
            `None` (default), returns fitted values on the estimation sample.
        atol : float, default 1e-6
            Stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
        btol : float, default 1e-6
            Second stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
        type : str, optional
            Prediction scale: `"link"` (default) or `"response"`. `"link"`
            returns the linear predictor `X @ beta` (plus fixed effects and
            offset); `"response"` applies the inverse link to return expected
            values `E(Y | X)` such as counts or probabilities.
        se_fit : bool, optional
            Prediction standard errors are not supported for GLMs: `True`
            raises `NotImplementedError`. Defaults to `False`.
        interval : str, optional
            Prediction intervals are not supported for GLMs: `"prediction"`
            raises `NotImplementedError`. Defaults to `None`.
        alpha : float, optional
            Unused, because GLMs do not support prediction intervals.

        Returns
        -------
        np.ndarray
            A flat array in estimation-sample order when `newdata` is `None`,
            or one entry per row of `newdata`. Missing regressor or
            fixed-effect values and unseen levels yield `NaN`; a missing
            Poisson offset expression in `newdata` raises `ValueError`.

        Examples
        --------
        ```{python}
        import pyfixest as pf

        data = pf.get_data()
        data["Y_bin"] = (data["Y"] > 0).astype(int)
        fit = pf.feglm("Y_bin ~ X1 + X2", data, family="logit")
        fit.predict(type="response")[:3]
        ```

        Notes
        -----
        Retention options limit which predictions remain available; see
        [data retention](/reference-guide/model-retention.qmd). `atol` and
        `btol` follow the fixed-effect cache rule of
        [Feols.predict()](/reference/estimation.models.feols_.Feols.predict.qmd).
        """
        yhat = super().predict(
            newdata=newdata,
            type="link",
            atol=atol,
            btol=btol,
            se_fit=se_fit,
            interval=interval,
            alpha=alpha,
        )
        if type == "response":
            return self._family.inv_link(
                yhat.to_numpy() if isinstance(yhat, pd.DataFrame) else yhat
            )
        else:
            return yhat
