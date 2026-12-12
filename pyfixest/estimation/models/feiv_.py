from __future__ import annotations

from copy import copy
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.collinear import find_collinear_variables
from pyfixest.core.demean import Preconditioner
from pyfixest.errors import IVIdentificationError
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import DemeanedData
from pyfixest.estimation.internals.fit_ import fit_iv, project_onto_design
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.inference import (
    InferenceUpdate,
    get_ssc,
    wald_test_from_covariance,
)
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    CollinearityCheck,
    EstimationOptions,
    FirstStage,
    FirstStageDiagnostics,
    FittedValues,
    ModelDescription,
    SampleSplit,
    VcovSpec,
    WithinIvData,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.internals.vcov_ import meat_hetero
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.refit import refit


class Feiv(Feols):
    """Fitted instrumental-variables model returned by `pf.feols()`.

    An instrument block in the formula, such as `"Y ~ X + [D ~ Z] | fe"`,
    selects two-stage least squares instead of OLS.

    Attributes
    ----------
    first_stage : FirstStage
        First-stage coefficients, demeaned fitted values and residuals, fitted
        first-stage model, instrument names, and weak-instrument diagnostics.
    collinearity_instruments : CollinearityCheck
        Instrument columns retained or dropped by the rank check.
    within_data : WithinIvData
        Demeaned exogenous regressors, instruments, endogenous regressor, and
        dependent variable (not multiplied by square-root observation weights).
        Removed by `lean=True`.
    sandwich : SandwichComponents
        Weighted scores from the first-stage projection, 2SLS Hessian, and
        bread. Removed by `lean=True`.
    capabilities : Capabilities
        Inference and post-estimation capabilities supported by this fit.

    Raises
    ------
    IVIdentificationError
        If the exogenous regressors and instruments fully explain an
        endogenous regressor, or the instruments add no explanatory power for
        it.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
    fit.tidy()
    fit.first_stage.diagnostics.f_stat
    ```

    Inspect the first-stage fit with `fit.first_stage.model.tidy()`, or call
    `fit.IV_Diag()` to compute weak-instrument diagnostics such as the
    effective F-statistic.

    Notes
    -----
    IV fits support fewer operations than OLS fits; see
    [model support](/reference-guide/model-support.qmd).

    See Also
    --------
    [pf.feols()](/reference/estimation.api.feols.feols.qmd),
    [FirstStage](/reference/estimation.state.FirstStage.qmd),
    [instrumental variables tutorial](/tutorials/instrumental-variables.qmd).
    """

    first_stage: FirstStage
    collinearity_instruments: CollinearityCheck
    # Two-stage fit: no single least-squares solve to shortcut.
    _closed_form_ols = False
    _runs_joint_wald_test = False

    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=False,
        hac_inference=True,
        multiway_clustering=True,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=False,
        prediction_inference=False,
        fixed_effect_recovery=False,
        randomization_inference=False,
        sherman_morrison_update=False,
        anytime_valid_inference=False,
    )

    def __init__(
        self,
        FixestFormula: FixestFormula,
        data: pd.DataFrame,
        *,
        options: EstimationOptions,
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

    def _publish_model_matrix(self, model_matrix):
        """Publish the base model-matrix state plus the instrument names."""
        super()._publish_model_matrix(model_matrix)
        self._coefnames_z: list[str] = model_matrix.instruments.columns.tolist()

    def _describe_model(self, **kwargs: Any) -> ModelDescription:
        """Describe the second stage of an instrumental-variable fit."""
        return replace(super()._describe_model(**kwargs), is_iv=True)

    def _demean(self) -> WithinIvData:
        """Return second-stage and full instrument arrays on within scale."""
        linear_data = super()._demean()
        endogenous_frame = self.model_matrix.endogenous
        instrument_frame = self.model_matrix.instruments
        assert endogenous_frame is not None
        assert instrument_frame is not None
        endogenous = endogenous_frame.to_numpy(dtype=np.float64)
        instruments = instrument_frame.to_numpy(dtype=np.float64)
        fixed_effects = self.model_matrix.fixed_effects
        if fixed_effects is not None:
            endogenous, instruments, _ = self._demean_cache.demean_yx(
                endogenous,
                instruments,
                y_keys=self.model_matrix.column_keys("endogenous"),
                x_keys=self.model_matrix.column_keys("instruments"),
                fe=self._fixed_effects_for_demeaning(),
                weights=self.observation_weights.values,
                na_index=self.sample_info.dropped_row_index,
                demeaner=self.options.demeaner,
            )
        return WithinIvData(
            response=linear_data.response,
            design=linear_data.design,
            instruments=instruments,
            endogenous=endogenous,
        )

    def _validate_iv_identification(
        self,
        within_data: WithinIvData,
        *,
        projected_design: NDArray[np.float64],
        sqrt_weights: NDArray[np.float64] | None,
    ) -> None:
        """Check each endogenous regressor's first-stage SSRs.

        Runs before structural column selection, which could otherwise drop an
        endogenous regressor.
        """
        endogenous_frame = self.model_matrix.endogenous
        assert endogenous_frame is not None

        endogenous_names = endogenous_frame.columns
        endogenous_positions = self.model_matrix.independent.columns.get_indexer(
            endogenous_names
        )
        # A missing name would select no columns, which broadcast to zero SSRs.
        if np.any(endogenous_positions < 0):
            raise RuntimeError(
                "Endogenous variables are missing from the second-stage design: "
                f"{list(endogenous_names[endogenous_positions < 0])}. "
                f"The first-stage terms did not match the main equation for "
                f"{self.model.model_name!r}. Report this with a minimal formula and data example."
            )
        exogenous_mask = np.ones(projected_design.shape[1], dtype=bool)
        exogenous_mask[endogenous_positions] = False

        endogenous = within_data.endogenous
        fitted_endogenous = projected_design[:, endogenous_positions]
        exogenous = within_data.design[:, exogenous_mask]

        # Drop collinear controls before the controls-only regression.
        if exogenous.shape[1] > 0:
            collinear, _, _ = find_collinear_variables(
                np.ascontiguousarray(exogenous.T @ exogenous, dtype=np.float64),
                self.options.collin_tol,
            )
            exogenous = exogenous[:, ~np.asarray(collinear, dtype=bool)]

        residuals = endogenous - fitted_endogenous

        if exogenous.shape[1] == 0:
            residuals_without_instruments = endogenous
        else:
            fitted_without_instruments = project_onto_design(
                response=endogenous,
                design=exogenous,
                sqrt_weights=sqrt_weights,
                solver=self.options.solver,
            )
            residuals_without_instruments = endogenous - fitted_without_instruments

        if sqrt_weights is not None:
            residuals = residuals * sqrt_weights
            residuals_without_instruments = residuals_without_instruments * sqrt_weights

        ssr = np.sum(residuals**2, axis=0)
        ssr_without_instruments = np.sum(residuals_without_instruments**2, axis=0)

        # Absolute thresholds on the first-stage SSRs.
        for name, ssr_i, ssr_without_instruments_i in zip(
            endogenous_names, ssr, ssr_without_instruments, strict=True
        ):
            if ssr_i < 1e-10:
                raise IVIdentificationError(
                    f"The endogenous regressor '{name}' is fully explained by the "
                    "exogenous regressors and instruments in the first stage. "
                    "Check for a duplicate or transformation of the endogenous regressor "
                    "among those terms. See https://pyfixest.org/tutorials/instrumental-variables.html"
                )
            if abs(ssr_without_instruments_i - ssr_i) < 1e-10:
                raise IVIdentificationError(
                    "The instruments add no explanatory power for the endogenous "
                    f"regressor '{name}' in the first stage. Check that the instruments "
                    "predict this regressor after accounting for exogenous regressors and "
                    "any fixed effects. See https://pyfixest.org/tutorials/instrumental-variables.html"
                )

    def get_fit(self) -> None:
        """Fit a IV model using a 2SLS estimator."""
        within_data = self._demean()
        instruments, instrument_collinearity = drop_multicollinear_variables(
            X=within_data.instruments,
            names=self._coefnames_z,
            collin_tol=self.options.collin_tol,
            matrix="instrument",
        )
        self.collinearity_instruments = instrument_collinearity
        self._coefnames_z = list(instrument_collinearity.coefnames)

        weights = self.observation_weights.values
        sqrt_weights = (
            None if weights is None else np.sqrt(weights.reshape(-1))[:, None]
        )
        projected_design = project_onto_design(
            response=within_data.design,
            design=instruments,
            sqrt_weights=sqrt_weights,
            solver=self.options.solver,
        )

        # Validate identification using first-stage projection
        # before collinearity removal can drop the endogenous regressor
        self._validate_iv_identification(
            within_data=within_data,
            projected_design=projected_design,
            sqrt_weights=sqrt_weights,
        )

        structural_data = self._drop_multicollinear_within_data(within_data)
        assert isinstance(structural_data, WithinIvData)
        within_data = replace(structural_data, instruments=instruments)
        self._set_within_data(within_data)

        fit = fit_iv(
            X=within_data.design,
            X_hat=self.collinearity.select(projected_design),
            Y=within_data.response,
            weights=self.observation_weights.values,
            solver=self.options.solver,
        )

        self._beta_hat = fit.beta
        self._u_hat = fit.residuals
        self.sandwich = fit.sandwich

        # The response minus the residual carries the fixed-effect
        # contribution, which `design @ beta_hat` alone would omit.
        fitted = self.model_matrix.dependent.to_numpy().flatten() - self.resid()
        self.fitted_values = FittedValues(link=fitted, response=fitted)

    def _fit_statistics(self) -> FitStatistics:
        """Leave the goodness-of-fit measures of a 2SLS fit undefined."""
        return FitStatistics()

    def _fit_first_stage(self) -> None:
        """Fit the first-stage regression and publish it as `first_stage`."""
        require_retained(self, "_fit_first_stage", "_data")
        # The excluded instruments are the instrument-matrix columns that are
        # not also second-stage regressors, kept in instrument-matrix order.
        exogenous = set(self._coefnames)
        instruments = tuple(
            str(name) for name in self._coefnames_z if name not in exogenous
        )

        # The first stage uses the second stage's rows and options.
        model1 = refit(
            self,
            formula=self.model.parsed_formula.as_first_stage(),
            data=self._data,
            vcov=self.variance_covariance.spec,
            same_sample=True,
        )

        self.first_stage = FirstStage(
            coefficients=model1._beta_hat,
            # note that model1.within_data.design is demeaned
            fitted_values=model1.within_data.design @ model1._beta_hat,
            residuals=model1._u_hat,
            model=model1,
            instruments=instruments,
            diagnostics=first_stage_f_test(
                model=model1,
                instrument_positions=_instrument_positions(
                    model=model1, instruments=instruments
                ),
            ),
        )

    def _finalize_fit(self) -> None:
        """Fit and retain the first-stage model after second-stage inference."""
        self._fit_first_stage()

    def _compute_inference(self, spec: VcovSpec) -> InferenceUpdate:
        """Add the first stage under `spec` to the second-stage inference.

        Estimation has no first stage yet at this point; `_finalize_fit()`
        fits it under `spec` afterwards.
        """
        update = super()._compute_inference(spec)
        first_stage = getattr(self, "first_stage", None)
        if first_stage is None:
            return update
        # Update a copy: the published first-stage model stays as it is until
        # `_publish_inference()` replaces the whole first stage.
        model = copy(first_stage.model)
        model._vcov_from_spec(spec)
        instrument_positions = _instrument_positions(
            model=model, instruments=first_stage.instruments
        )
        diagnostics = first_stage_f_test(
            model=model, instrument_positions=instrument_positions
        )
        if first_stage.diagnostics.eff_f is not None:
            # An effective F statistic the user computed follows the variance
            # estimator like the F test; one never computed stays absent.
            diagnostics = replace(
                diagnostics,
                eff_f=first_stage_effective_f(
                    model=model, instrument_positions=instrument_positions
                ),
            )
        return replace(
            update,
            first_stage=replace(first_stage, model=model, diagnostics=diagnostics),
        )

    def _publish_inference(self, update: InferenceUpdate) -> None:
        """Replace the second-stage inference and, if present, the first stage."""
        super()._publish_inference(update)
        if update.first_stage is not None:
            self.first_stage = update.first_stage

    def _clear_attributes(self) -> None:
        """Apply the retention policy to this model and its first stage."""
        first_stage = getattr(self, "first_stage", None)
        if first_stage is not None:
            # the first stage replays this model's storage options
            first_stage.model._clear_attributes()
        super()._clear_attributes()

    def IV_Diag(self, statistics: list[str] | None = None) -> FirstStageDiagnostics:
        """Compute weak-instrument diagnostics for the first stage.

        Returns the first-stage F-statistic, its p-value, and the effective
        F-statistic (Olea and Pflueger, 2013), and stores them in
        `fit.first_stage.diagnostics`.

        Parameters
        ----------
        statistics : list[str], optional
            Diagnostic statistics to compute, out of `"f_stat"` and
            `"effective_f"`; other values raise a `ValueError`. The selection
            has no effect: both statistics are always computed.

        Returns
        -------
        FirstStageDiagnostics
            The diagnostics with `eff_f` filled; the same object is stored as
            `fit.first_stage.diagnostics`. See
            [FirstStageDiagnostics](/reference/estimation.state.FirstStageDiagnostics.qmd).

        Notes
        -----
        Unavailable after `lean=True`; see `eff_F()`. Both statistics use the
        first-stage model's current variance estimator, which `fit.vcov()`
        changes together with the second stage's. `fit.vcov()` recomputes the
        stored diagnostics, including an effective F-statistic computed here.

        Examples
        --------
        ```{python}
        import numpy as np
        import pandas as pd
        import pyfixest as pf

        rng = np.random.default_rng(1)
        n = 1000

        z = rng.binomial(1, 0.5, size=n)
        d = 0.5 * z + rng.normal(size=n)
        c1 = rng.normal(size=n)
        y = 1.0 + 1.5 * d + 0.8 * c1 + rng.normal(size=n)
        data = pd.DataFrame({"y": y, "d": d, "z": z, "c1": c1})

        fit_iv = pf.feols("y ~ c1 + [d ~ z]", data=data, vcov="hetero")
        fit_iv.IV_Diag()
        ```
        """
        iv_diag_stat = ["f_stat", "effective_f"]

        iv_diag_stat_allowed = ["f_stat", "effective_f"]

        if statistics:
            invalid_stats = [
                stat for stat in statistics if stat not in iv_diag_stat_allowed
            ]

            if invalid_stats:
                raise ValueError(
                    f"IV_Diag() received unsupported statistics {invalid_stats!r}. "
                    f"Pass statistics from {iv_diag_stat_allowed!r}."
                )

            iv_diag_stat += statistics

        return self.IV_weakness_test(iv_diag_stat)

    def IV_weakness_test(
        self, iv_diag_statistics: list[str] | None = None
    ) -> FirstStageDiagnostics:
        """Implement IV weakness test (F-test).

        This method covers hetero-robust and clustered-robust F statistics.
        It recomputes the selected statistics, stores them in
        `fit.first_stage.diagnostics` and returns the diagnostics:

        - `f_stat` and `p_value`: F statistic of the first stage
        - `eff_f`: effective F statistic (Olea and Pflueger 2013) of the
          first stage

        Notes
        -----
        `f_stat` is adjusted to the specification of vcov.

        Parameters
        ----------
        iv_diag_statistics : list, optional
            Names to recompute: ``"f_stat"`` and/or ``"effective_f"``.
            The default ``None`` recomputes nothing. Unknown names are ignored.

        Returns
        -------
        FirstStageDiagnostics
            `fit.first_stage.diagnostics` with the selected statistics
            recomputed.
        """
        iv_diag_statistics = iv_diag_statistics or []

        if "f_stat" in iv_diag_statistics:
            published = self.first_stage
            diagnostics = first_stage_f_test(
                model=published.model,
                instrument_positions=_instrument_positions(
                    model=published.model, instruments=published.instruments
                ),
            )
            self.first_stage = replace(
                published,
                diagnostics=replace(diagnostics, eff_f=published.diagnostics.eff_f),
            )

        if "effective_f" in iv_diag_statistics:
            self.eff_F()

        return self.first_stage.diagnostics

    def eff_F(self) -> float:
        """Compute the effective first-stage F statistic.

        Uses Olea and Pflueger (2013),
        [Journal of Business & Economic Statistics](https://doi.org/10.1080/00401706.2013.806694).
        For an `"iid"` fit, computes a heteroskedasticity-robust instrument
        variance-covariance matrix; otherwise uses the first-stage model's
        current variance-covariance matrix.

        Returns
        -------
        float
            The effective F statistic. It is also stored as
            `fit.first_stage.diagnostics.eff_f`, where `fit.vcov()` recomputes
            it.

        Notes
        -----
        Requires retained first-stage demeaned data, observation weights, and
        sandwich components. Refit with `lean=False` when needed.
        """
        published = self.first_stage
        require_retained(published.model, "eff_F", "within_data", "observation_weights")
        eff_f = first_stage_effective_f(
            model=published.model,
            instrument_positions=_instrument_positions(
                model=published.model, instruments=published.instruments
            ),
        )
        self.first_stage = replace(
            published, diagnostics=replace(published.diagnostics, eff_f=eff_f)
        )
        return eff_f


def _instrument_positions(*, model: Feols, instruments: tuple[str, ...]) -> list[int]:
    """Locate the instruments among the first-stage coefficients."""
    coefnames = list(model._coefnames)
    return [coefnames.index(instrument) for instrument in instruments]


def first_stage_f_test(
    *, model: Feols, instrument_positions: list[int]
) -> FirstStageDiagnostics:
    r"""Test that the instruments are jointly irrelevant.

    Wald test of

    H0 : \beta_{z_1} = 0 & ... & \beta_{z_{p_iv}} = 0
         where z_1, ..., z_{p_iv} are the instruments
    H1 : H0 does not hold

    under the first stage's own variance estimator, so the statistic is
    heteroskedasticity- or cluster-robust whenever that estimator is.

    Parameters
    ----------
    model : Feols
        The fitted first-stage model.
    instrument_positions : list[int]
        Positions of the instruments among `model`'s coefficients.

    Returns
    -------
    FirstStageDiagnostics
        The F statistic and its p-value; `eff_f` is not computed here.
    """
    # Pad an identity matrix of size p_iv by p_iv with zeros to select the
    # excluded instruments out of the first stage's k coefficients.
    p_iv = len(instrument_positions)
    R = np.zeros((p_iv, model._k))
    R[:, instrument_positions] = np.eye(p_iv)

    wald = wald_test_from_covariance(
        coefficients=model._beta_hat,
        variance_covariance=model.variance_covariance,
        counts=model._dof_counts(),
        R=R,
        q=None,
        distribution="chi2",
    )
    return FirstStageDiagnostics(
        f_stat=wald.f_statistic, p_value=wald.pvalue, eff_f=None
    )


def first_stage_effective_f(*, model: Feols, instrument_positions: list[int]) -> float:
    """Compute the effective F statistic of a fitted first-stage model.

    Parameters
    ----------
    model : Feols
        The fitted first-stage model, with its demeaned data retained.
    instrument_positions : list[int]
        Positions of the instruments among `model`'s coefficients.

    Returns
    -------
    float
        The effective F statistic under a heteroskedasticity-robust
        variance-covariance matrix for an `"iid"` model and under the model's
        own otherwise.
    """
    if model.variance_covariance.spec.vcov_type_detail == "iid":
        observation_weights = model.observation_weights.values
        hetero_meat = meat_hetero(
            sandwich=model.sandwich,
            X=model.within_data.design,
            frequency_weights=(
                observation_weights.reshape((-1, 1))
                if observation_weights is not None
                and model.options.weights_type == "fweights"
                else None
            ),
            normal_equation_weights=observation_weights,
            vcov_type_detail="hetero",
        )
        bread = model.sandwich.bread
        correction = get_ssc(
            ssc_options=model.options.ssc,
            counts=model._dof_counts(),
            vcov_type="hetero",
        )
        vcv = bread @ (hetero_meat * correction.adj[0]) @ bread
    else:
        vcv = model.variance_covariance.vcov

    return effective_f_statistic(
        pi_hat=model._beta_hat[instrument_positions],
        instruments_within=model.within_data.design[:, instrument_positions],
        instrument_vcov=vcv[np.ix_(instrument_positions, instrument_positions)],
        weights=model.observation_weights.values,
    )


def effective_f_statistic(
    *,
    pi_hat: NDArray[np.float64],
    instruments_within: NDArray[np.float64],
    instrument_vcov: NDArray[np.float64],
    weights: NDArray[np.float64] | None,
) -> float:
    """Compute the effective F statistic of Olea and Pflueger (2013).

    Given demeaned instruments Z, their first-stage coefficients pi,
    and the variance-covariance matrix Sigma of those coefficients,

        F_eff = pi' Q_zz pi / trace(Sigma Q_zz),   Q_zz = Z' W Z.

    See [Olea and Pflueger
    (2013)](https://doi.org/10.1080/00401706.2013.806694).

    Parameters
    ----------
    pi_hat : NDArray[np.float64]
        First-stage coefficients on the instruments, shape (p_iv,).
    instruments_within : NDArray[np.float64]
        Within-scale instruments, shape (n_rows, p_iv).
    instrument_vcov : NDArray[np.float64]
        Heteroskedasticity-robust variance-covariance matrix of `pi_hat`, shape (p_iv, p_iv).
    weights : NDArray[np.float64] or None
        Observation weights, or `None` for an unweighted fit.

    Returns
    -------
    float
        The effective F statistic.
    """
    Z = instruments_within
    Q_zz = Z.T @ Z if weights is None else Z.T @ (weights[:, None] * Z)
    return float((pi_hat.T @ Q_zz @ pi_hat) / np.sum(np.diag(instrument_vcov @ Q_zz)))
