from __future__ import annotations

import warnings
from dataclasses import replace
from numbers import Integral
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
from within import Effect

from pyfixest.core.demean import Preconditioner
from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.demean_ import DemeanedData
from pyfixest.estimation.internals.families import GlmFamily
from pyfixest.estimation.internals.fit_glm_ import fit_glm_irls
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.literals import (
    DropStageOptions,
    HeteroVcovTypeOptions,
)
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    FittedValues,
    GlmEstimationOptions,
    ModelDescription,
    SampleSplit,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.internals.separation import check_for_separation
from pyfixest.estimation.internals.vcov_ import meat_hetero, vcov_iid_glm
from pyfixest.estimation.internals.vcov_utils import VcovTerm
from pyfixest.estimation.models.feols_ import (
    Feols,
    PredictionErrorOptions,
    PredictionType,
)
from pyfixest.utils.dev_utils import DataFrameType, _find_stack_level


def _intercept_fixed_effects(model_matrix: ModelMatrix) -> pd.DataFrame:
    """Return the codes of the fixed effects that have level intercepts."""
    assert model_matrix.fixed_effects is not None
    return model_matrix.fixed_effects.loc[
        :, [spec.intercept for spec in model_matrix.fixed_effect_specifications]
    ]


def _singleton_rows(model_matrix: ModelMatrix) -> list[int]:
    """Return the labels of the rows alone in a level of an intercept effect."""
    fe = _intercept_fixed_effects(model_matrix)
    if fe.shape[1] == 0:
        return []
    is_singleton = detect_singletons(fe.to_numpy())
    return fe.index[is_singleton].tolist()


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

    options: GlmEstimationOptions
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

    def __init__(
        self,
        FixestFormula: FixestFormula,
        data: pd.DataFrame,
        *,
        options: GlmEstimationOptions,
        lookup_demeaned_data: dict[frozenset[int], DemeanedData],
        lookup_preconditioner: dict[frozenset[int], Preconditioner] | None = None,
        sample_split: SampleSplit | None = None,
    ) -> None:
        super().__init__(
            FixestFormula=FixestFormula,
            data=data,
            options=options,
            lookup_demeaned_data=lookup_demeaned_data,
            lookup_preconditioner=lookup_preconditioner,
            sample_split=sample_split,
        )

        _glm_input_checks(
            tol=options.tol,
            maxiter=options.maxiter,
        )

    def _describe_model(self, **kwargs: Any) -> ModelDescription:
        """Describe a GLM fit by its family's method and inference distribution."""
        return replace(
            super()._describe_model(**kwargs),
            method=self._family.method,
            inference_dist=self._family.inference_dist,
        )

    def prepare_model_matrix(self) -> ModelMatrix:
        "Prepare model inputs for estimation."
        model_matrix = super().prepare_model_matrix()

        if not (
            # Families without outcome bounds, such as Gaussian, cannot separate.
            self._family.outcome_bounds
            and model_matrix.fixed_effects is not None
            and self.options.separation_check
        ):
            return model_matrix

        # Dropping separated rows can leave singletons, and dropping those can
        # separate other rows, so both filters repeat until neither drops a row,
        # as in fixest.
        while True:
            na_separation = check_for_separation(
                Y=model_matrix.dependent,
                X=model_matrix.independent,
                fe=_intercept_fixed_effects(model_matrix),
                effects=self._fixed_effects_for_demeaning(),
                outcome_bounds=self._family.outcome_bounds,
                demeaner=self.options.demeaner,
                collin_tol=self.options.collin_tol,
                methods=self.options.separation_check,
            )
            if not na_separation:
                break
            model_matrix = self._drop_rows(
                model_matrix, na_separation, stage="separation"
            )
            if not self.options.drop_singletons:
                break
            na_singleton = _singleton_rows(model_matrix)
            if not na_singleton:
                break
            n_singletons = len(na_singleton)
            rows, them = ("row", "it") if n_singletons == 1 else ("rows", "them")
            warnings.warn(
                f"Dropped {n_singletons} {rows} in singleton fixed-effect levels "
                f'left by dropping separated rows. Set fixef_rm="none" to keep {them}.',
                UserWarning,
                stacklevel=_find_stack_level(),
            )
            model_matrix = self._drop_rows(
                model_matrix, na_singleton, stage="singleton"
            )

        return model_matrix

    def _drop_rows(
        self, model_matrix: ModelMatrix, rows: list[int], *, stage: DropStageOptions
    ) -> ModelMatrix:
        """Drop ``rows`` from the data and the model matrix, counted under ``stage``."""
        self._data = self._data.drop(rows, axis=0)
        model_matrix = model_matrix.without_rows(rows, stage=stage)
        self._publish_model_matrix(model_matrix)
        return model_matrix

    def get_fit(self) -> None:
        "Fit the GLM via IWLS and write results onto `self.*` attributes."
        model_matrix = self.model_matrix
        response = model_matrix.dependent.to_numpy()
        design = model_matrix.independent.to_numpy()
        fixed_effect_frame = model_matrix.fixed_effects
        offset_frame = model_matrix.offset
        fixed_effects = (
            None if fixed_effect_frame is None else self._fixed_effects_for_demeaning()
        )
        offset = (
            None if offset_frame is None else offset_frame.to_numpy().reshape((-1, 1))
        )

        def _demean(
            v: np.ndarray, X: np.ndarray, weights: np.ndarray, tol: float
        ) -> tuple[np.ndarray, np.ndarray]:
            return self.residualize(
                v=v,
                X=X,
                flist=fixed_effects,
                weights=weights,
                tol=tol,
            )

        fit = fit_glm_irls(
            X=design,
            Y=response,
            family=self._family,
            demean=_demean,
            coefnames=self._coefnames,
            collin_tol=self.options.collin_tol,
            accelerate=self.options.accelerate and fixed_effects is not None,
            offset=offset,
            weights=self.observation_weights.values,
            solver=self.options.solver,
            maxiter=self.options.maxiter,
            tol=self.options.tol,
            fixef_tol=self.options.fixef_tol,
        )

        self.collinearity = fit.collinearity
        self._coefnames = list(fit.collinearity.coefnames)
        working_state = fit.working_state
        self.working_state = working_state
        self.fitted_values = FittedValues(
            link=working_state.eta, response=working_state.mu
        )
        design_within = working_state.design_within
        self._X_is_empty = design_within.shape[1] == 0
        self._k = design_within.shape[1]

        self._beta_hat = fit.beta
        self.sandwich = fit.sandwich
        self.convergence = fit.converged

    def _fit_statistics(self) -> FitStatistics:
        """Compute the deviance of the final IWLS iteration.

        Families with further measures extend this in their subclass.
        """
        deviance = self._family.deviance(
            self.model_matrix.dependent.to_numpy().flatten(),
            self.working_state.mu,
            self.observation_weights.values,
        )
        return FitStatistics(deviance=deviance)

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

    def _vcov_iid(self) -> VcovTerm:
        return VcovTerm(vcov=vcov_iid_glm(bread=self.sandwich.bread), meat=None)

    def _vcov_hetero(self, *, vcov_type_detail: str) -> VcovTerm:
        # The IRLS design is unpremultiplied, so the HC2/HC3 leverage takes the
        # final IRLS weights, which already contain the observation weights.
        observation_weights = self.observation_weights.values
        meat = meat_hetero(
            sandwich=self.sandwich,
            X=self.working_state.design_within,
            frequency_weights=(
                observation_weights.reshape((-1, 1))
                if observation_weights is not None
                and self.options.weights_type == "fweights"
                else None
            ),
            normal_equation_weights=self.working_state.working_weights,
            vcov_type_detail=cast(HeteroVcovTypeOptions, vcov_type_detail),
        )
        bread = self.sandwich.bread
        return VcovTerm(vcov=bread @ meat @ bread, meat=meat)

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

    def residualize(
        self,
        v: np.ndarray,
        X: np.ndarray,
        flist: np.ndarray | list[Effect] | None,
        weights: np.ndarray,
        tol: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Demean v and X with current working weights and a reused preconditioner."""
        if flist is None:
            return v, X

        effective_demeaner = self.options.demeaner.with_tol(tol)
        vX_tilde = self._demean_cache.demean_array(
            x=np.c_[v, X],
            flist=flist,
            weights=weights.flatten(),
            na_index=self.sample_info.dropped_row_index,
            demeaner=effective_demeaner,
        )
        return vX_tilde[:, 0], vX_tilde[:, 1:]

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
        [data retention](/reference-guide/model-retention.qmd).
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

    def _validate_response(self) -> None:
        """Validate the prepared response against the family's constraints."""
        try:
            self._family.check_y(self.model_matrix.dependent.to_numpy())
        except ValueError as exc:
            exc.add_note(f"Dependent variable {self.model.depvar!r}.")
            raise

    def _finalize_fit(self) -> None:
        """Skip the OLS Wald test; GLMs run no Wald test at fit time."""


def _glm_input_checks(tol: float, maxiter: int) -> None:
    if not isinstance(tol, (int, float)):
        raise TypeError(f"iwls_tol must be numeric; got {tol!r}.")
    if not 0 < tol < 1:
        raise ValueError(
            f"iwls_tol must be greater than 0 and less than 1; got {tol!r}."
        )
    if isinstance(maxiter, bool) or not isinstance(maxiter, Integral):
        raise TypeError(f"iwls_maxiter must be an integer; got {maxiter!r}.")
    if maxiter <= 0:
        raise ValueError(f"iwls_maxiter must be greater than 0; got {maxiter!r}.")
