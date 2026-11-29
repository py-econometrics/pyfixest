from __future__ import annotations

import warnings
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
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    CollinearityCheck,
    EstimationOptions,
    FirstStage,
    FirstStageDiagnostics,
    FittedValues,
    ModelDescription,
    SampleSplit,
    WithinIvData,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.internals.vcov_ import meat_hetero
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.refit import refit
from pyfixest.utils.utils import get_ssc


class Feiv(Feols):
    """
    Non user-facing class to estimate an IV model using a 2SLS estimator.

    Inherits from the Feols class. Users should not directly instantiate this class,
    but rather use the [feols()](/reference/estimation.api.feols.feols.qmd)
    function. This class constructs the second-stage and instrument within
    arrays through the shared ``DemeanCache`` supplied by the estimation runner.

    Parameters
    ----------
    FixestFormula : Formula
        Parsed fixest formula, including the first stage.
    data : pd.DataFrame
        Estimation data, already converted to pandas and reindexed.
    options : EstimationOptions
        Every estimation option the fit is built with, as built by the
        estimation function.
    lookup_demeaned_data : dict[frozenset[int], DemeanedData]
        Demeaning cache shared across the models of one cache block.
    lookup_preconditioner : Optional[dict[frozenset[int], Preconditioner]]
        Preconditioner cache shared across the models of one cache block.
    sample_split : SampleSplit or None
        The variable and value by which the estimation sample was split.
        ``None`` if the model was fit on the entire input data set (minus
        dropping of missings etc). For all model classes.

    Attributes
    ----------
    _Z : np.ndarray
        Processed instruments after handling multicollinearity.
    _weights_type_feiv : str
        Type of the weights variable defined in Feiv class.
        Either "aweights" for analytic weights or "fweights"
        for frequency weights.
    _coefnames_z : list[str]
        Names of coefficients for Z after handling multicollinearity.
    collinearity_instruments : CollinearityCheck
        Names and column mask of the instruments dropped by the rank check,
        set in get_fit().
    capabilities : Capabilities
        Inference and post-estimation features this model class supports.
    sandwich : SandwichComponents
        Weighted scores of the first-stage projection X_hat, the 2SLS Hessian
        X_hat' W X_hat, and its inverse, set in get_fit().
    _beta_hat : np.ndarray
        Estimated regression coefficients.
    fitted_values : FittedValues
        In-sample predictions on the link and the response scale, set in
        get_fit().
    _u_hat : np.ndarray
        Residuals of the regression model.
    first_stage : FirstStage
        First-stage regression fitted after second-stage inference: the
        coefficients pi_hat, the fitted values X_hat, the residuals v_hat, the
        fitted first-stage model, the instruments, and the
        instrument-strength `diagnostics`.
    _data: pd.DataFrame
        The data frame used in the estimation. None if arguments `lean = True` or
        `store_data = False`.


    Raises
    ------
    IVIdentificationError
        If the exogenous regressors and instruments fully explain an
        endogenous regressor, or the instruments add no explanatory power for
        it.

    Examples
    --------
    `Feiv` is returned by [feols()](/reference/estimation.api.feols.feols.qmd)
    when the formula includes an instrument block, i.e.
    `depvar ~ exog + [endog ~ instruments] | fe`.

    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
    fit.tidy()
    ```

    The first stage F-statistic is stored on the fitted object.

    ```{python}
    fit.first_stage.diagnostics.f_stat
    ```

    See the
    [instrumental variables tutorial](/tutorials/instrumental-variables.qmd) for
    details.
    """

    first_stage: FirstStage
    collinearity_instruments: CollinearityCheck
    # Two-stage fit: no single least-squares solve to shortcut.
    _closed_form_ols = False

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

    def _clear_attributes(self) -> None:
        """Apply the retention policy to this model and its first stage."""
        first_stage = getattr(self, "first_stage", None)
        if first_stage is not None:
            # the first stage replays this model's storage options
            first_stage.model._clear_attributes()
        super()._clear_attributes()

    def IV_Diag(self, statistics: list[str] | None = None):
        """Implement IV diagnostic tests.

        Notes
        -----
        This method covers diagnostic tests related with IV regression.
        We currently have IV weak tests only. More test will be updated
        in future updates!

        Parameters
        ----------
        statistics : list[str], optional
            List of IV diagnostic statistics

        Example
        -------
        The following is an example usage of this method:

            ```{python}

            import numpy as np
            import pandas as pd
            from pyfixest.estimation import feols

            # Seeded generator for reproducibility
            rng = np.random.default_rng(1)

            # Number of observations
            n = 1000

            # Simulate the data
            # Instrumental variable
            z = rng.binomial(1, 0.5, size=n)
            z2 = rng.binomial(1, 0.5, size=n)

            # Endogenous variable
            d = 0.5 * z + 1.5 * z2 + rng.normal(size=n)

            # Control variables
            c1 = rng.normal(size=n)
            c2 = rng.normal(size=n)

            # Outcome variable
            y = 1.0 + 1.5 * d + 0.8 * c1 + 0.5 * c2 + rng.normal(size=n)

            # Cluster variable
            cluster = rng.integers(1, 50, size=n)
            weights = rng.uniform(1, 3, size=n)

            # Create a DataFrame
            data = pd.DataFrame({
                'd': d,
                'y': y,
                'z': z,
                'z2': z2,
                'c1': c1,
                'c2': c2,
                'cluster': cluster,
                'weights': weights
            })

            vcov_detail = "iid"

            # Fit OLS model
            fit_ols = feols("y ~ 1 + d + c1 + c2", data=data, vcov=vcov_detail)

            # Fit IV model
            fit_iv = feols("y ~ 1 + c1 + c2 + [d ~ z]", data=data,
                     vcov=vcov_detail,
                     weights="weights")
            F_stat_pf = fit_iv.first_stage.diagnostics.f_stat
            fit_iv.IV_Diag()
            F_stat_eff_pf = fit_iv.first_stage.diagnostics.eff_f

            print("(Unadjusted) F stat :", F_stat_pf)
            print("Effective F stat :", F_stat_eff_pf)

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

        self.IV_weakness_test(iv_diag_stat)

    def IV_weakness_test(self, iv_diag_statistics: list[str] | None = None) -> None:
        """Implement IV weakness test (F-test).

        This method covers hetero-robust and clustered-robust F statistics.
        It republishes `first_stage` with two updated statistics:

        - `first_stage.diagnostics.f_stat`: F statistic of the first stage
        - `first_stage.diagnostics.eff_f`: effective F statistic
          (Olea and Pflueger 2013) of the first stage

        Notes
        -----
        `f_stat` is adjusted to the specification of vcov.

        Parameters
        ----------
        iv_diag_statistics : list, optional
            Names to recompute: ``"f_stat"`` and/or ``"effective_f"``.
            The default ``None`` performs no update. Unknown names are ignored.

        Returns
        -------
        None
            Republishes the selected fields in ``fit.first_stage.diagnostics``.

        See Also
        --------
        [fitted-result overview](/reference-guide/fitted-results.qmd),
        [model support](/reference-guide/model-support.qmd).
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

    def eff_F(self) -> None:
        """Compute and store the effective first-stage F statistic.

        Uses Olea and Pflueger (2013),
        [Journal of Business & Economic Statistics](https://doi.org/10.1080/00401706.2013.806694).
        For an iid fit, computes a heteroskedasticity-robust instrument covariance;
        otherwise uses the first-stage model's current covariance.

        Returns
        -------
        None
            Updates ``fit.first_stage.diagnostics.eff_f``.

        Notes
        -----
        Requires retained first-stage within-scale arrays, observation weights,
        and sandwich components. Refit with ``lean=False`` when needed.

        See Also
        --------
        [fitted-result overview](/reference-guide/fitted-results.qmd),
        [model support](/reference-guide/model-support.qmd).
        """
        published = self.first_stage
        model = published.model
        require_retained(model, "eff_F", "within_data", "observation_weights")

        instrument_positions = _instrument_positions(
            model=model, instruments=published.instruments
        )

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
                model.options.ssc,
                model._dof_counts(G=model.sample_info.n_obs),
                vcov_type="hetero",
            )
            vcv = bread @ (hetero_meat * correction.adj) @ bread
        else:
            vcv = model.variance_covariance.vcov

        eff_f = effective_f_statistic(
            pi_hat=model._beta_hat[instrument_positions],
            instruments_within=model.within_data.design[:, instrument_positions],
            instrument_vcov=vcv[np.ix_(instrument_positions, instrument_positions)],
            weights=model.observation_weights.values,
        )
        self.first_stage = replace(
            published, diagnostics=replace(published.diagnostics, eff_f=eff_f)
        )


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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wald = model.wald_test(R=R)
    return FirstStageDiagnostics(
        f_stat=wald.f_statistic, p_value=wald.pvalue, eff_f=None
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
