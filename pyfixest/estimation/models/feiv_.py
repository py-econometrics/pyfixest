from __future__ import annotations

from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

import numpy as np
from numpy.typing import NDArray

from pyfixest.errors import FeatureDeprecationError
from pyfixest.estimation.internals.inference import (
    InferenceUpdate,
    get_ssc,
    wald_test_from_covariance,
)
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    CollinearityCheck,
    FirstStage,
    FirstStageDiagnostics,
    VcovSpec,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.internals.vcov_ import meat_hetero
from pyfixest.estimation.models.feols_ import Feols

if TYPE_CHECKING:
    from pyfixest.estimation.estimators.iv import IvComponents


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

    Inspect the first-stage fit with `fit.first_stage.model.tidy()`, and call
    `fit.eff_F()` for the effective F statistic.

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

    def __init__(self, components: IvComponents, inference: InferenceUpdate) -> None:
        omitted = self._init_components(components, inference)
        if "within_data" not in omitted:
            self.within_data = components.within_data
        if "_u_hat" not in omitted:
            self._u_hat = components.residuals
        if "sandwich" not in omitted:
            self.sandwich = components.sandwich
        self.collinearity_instruments = components.collinearity_instruments
        self._coefnames_z = list(components.collinearity_instruments.coefnames)

    def _compute_inference(self, spec: VcovSpec) -> InferenceUpdate:
        """Add the first stage under `spec` to the second-stage inference."""
        update = super()._compute_inference(spec)
        first_stage = self.first_stage
        # Update a copy: the published first-stage model stays as it is until
        # `_publish_inference()` replaces the whole first stage.
        model = copy(first_stage.model)
        model._vcov_from_spec(spec)
        diagnostics = first_stage_f_test(
            model=model,
            instrument_positions=_instrument_positions(
                model=model, instruments=first_stage.instruments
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

    def IV_Diag(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Raise `FeatureDeprecationError`; removed in pyfixest 0.80.0."""
        _raise_removed_iv_method("IV_Diag")

    def IV_weakness_test(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Raise `FeatureDeprecationError`; removed in pyfixest 0.80.0."""
        _raise_removed_iv_method("IV_weakness_test")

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
            The effective F statistic. It is not stored on the fit.

        Notes
        -----
        Requires retained first-stage demeaned data, observation weights, and
        sandwich components. Refit with `lean=False` when needed.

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
        fit_iv.eff_F()
        ```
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


def _raise_removed_iv_method(name: str) -> NoReturn:
    raise FeatureDeprecationError(
        f"`fit.{name}()` was removed in pyfixest 0.80.0. Use "
        "`fit.first_stage.diagnostics` for the first-stage F statistic and its "
        "p-value, which `fit.vcov()` keeps up to date, and `fit.eff_F()` for the "
        "effective F statistic."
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
        The F statistic and its p-value.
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
    return FirstStageDiagnostics(f_stat=wald.f_statistic, p_value=wald.pvalue)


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
