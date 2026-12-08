from __future__ import annotations

import re
import warnings
from dataclasses import replace
from functools import partial
from importlib import import_module
from itertools import compress
from typing import ClassVar, Literal, cast, overload

import formulaic
import numpy as np
import pandas as pd
from formulaic.errors import FactorEvaluationError
from scipy.sparse import csc_matrix, diags
from scipy.stats import t
from within import Effect

from pyfixest.core.demean import Preconditioner
from pyfixest.demeaners import LsmrDemeaner
from pyfixest.errors import (
    EmptyEstimationSampleError,
    PyfixestDeprecationWarning,
    VcovTypeNotSupportedError,
)
from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    formula_required_variables,
    i_term_columns,
    materialize_model_spec_with_unseen_mask,
)
from pyfixest.estimation.formula.model_matrix import (
    ModelMatrix,
    _ModelMatrixKey,
    create_model_matrix,
)
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import DemeanCache, DemeanedData
from pyfixest.estimation.internals.families import T_DIST
from pyfixest.estimation.internals.fit_ import fit_ols
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    linear_fit_statistics,
)
from pyfixest.estimation.internals.inference import (
    DegreesOfFreedomCounts,
    VcovTerm,
    combine_terms,
    get_ssc,
    prepare_cluster_state,
    vcov_columns,
)
from pyfixest.estimation.internals.literals import (
    HacVcovTypeOptions,
    HeteroVcovTypeOptions,
    PredictionErrorOptions,
    PredictionType,
    WaldDistributionOptions,
    WeightsTypeOptions,
    _validate_literal_argument,
)
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    CollinearityCheck,
    DroppedRowCounts,
    EstimationOptions,
    EstimationSample,
    FittedValues,
    FixedEffectCounts,
    ModelDescription,
    ObservationWeights,
    RitestStatistics,
    SampleSplit,
    SandwichComponents,
    VarianceCovariance,
    VcovSpec,
    WaldTest,
    WithinLinearData,
)
from pyfixest.estimation.internals.retention import (
    omitted_attributes,
    require_retained,
)
from pyfixest.estimation.internals.solvers import solve_lsqr
from pyfixest.estimation.internals.vcov_ import (
    meat_crv1,
    meat_hac,
    meat_hetero,
    vcov_crv3_fast,
    vcov_iid_ols,
)
from pyfixest.estimation.models._deprecated_attributes import DeprecatedAttributes
from pyfixest.estimation.models._result_accessor_mixin import ResultAccessorMixin
from pyfixest.estimation.post_estimation.decomposition import (
    GelbachDecomposition,
    _decompose_arg_check,
)
from pyfixest.estimation.post_estimation.fixed_effects import (
    FixedEffectEstimates,
    build_fixed_effect_dummies,
    build_fixed_effects,
    fixed_effects_to_frame,
    sum_fixed_effects,
)
from pyfixest.estimation.post_estimation.prediction import _compute_prediction_error
from pyfixest.estimation.post_estimation.wald import _normalize_q, wald_test
from pyfixest.estimation.refit import refit
from pyfixest.utils.dev_utils import (
    DataFrameType,
    _find_stack_level,
    _narwhals_to_pandas,
)

decomposition_type = Literal["gelbach"]
prediction_type = Literal["response", "link"]


def _fixed_effect_names(model_matrix: ModelMatrix) -> tuple[str, ...]:
    """Name each absorbed term in materialized fixed-effect column order.

    Empty when the materialized model matrix carries no fixed-effect block.
    """
    fixed_effects = model_matrix.fixed_effects
    if fixed_effects is None:
        return ()
    return tuple(fixed_effects.columns)


def _fixed_effect_counts(model_matrix: ModelMatrix) -> FixedEffectCounts:
    """Count levels, intercepts, and slopes of the materialized fixed effects."""
    fixed_effects = model_matrix.fixed_effects
    if fixed_effects is None:
        return FixedEffectCounts()
    n_levels_by_fe = tuple(int(size) for size in fixed_effects.nunique(axis=0))
    specifications = model_matrix.fixed_effect_specifications
    return FixedEffectCounts(
        n_levels_by_fe=n_levels_by_fe,
        has_intercept_by_fe=tuple(spec.intercept for spec in specifications),
        n_slopes_by_fe=tuple(len(spec.slopes) for spec in specifications),
    )


class Feols(ResultAccessorMixin, DeprecatedAttributes):
    """Fitted linear model returned by `pf.feols()`.

    Multiple models in one call return a `FixestMulti` container instead, and
    an IV formula returns the `Feiv` subclass.

    Use `fit.tidy()` for coefficient inference, `fit.predict()` for
    predictions, and `fit.fitstat` for fit statistics. The
    [fitted-model overview](/reference-guide/fitted-models.qmd) groups common
    operations by task.

    Attributes
    ----------
    model : ModelDescription
        Model formula, estimator, dependent variable, absorbed fixed effects,
        interaction names, and sample-split metadata.
    options : EstimationOptions
        Estimation options and retention policy.
    coeftable : CoefficientTable
        Coefficient arrays and confidence bounds, updated during estimation,
        by `vcov()`, and by `tidy()`. Prefer `tidy()` for labeled output.
    fitstat : FitStatistics
        Fit statistics; unavailable measures are `NaN`.
    sample_info : EstimationSample
        Estimation sample counts and dropped row positions/counts.
    collinearity : CollinearityCheck
        Retained coefficient names and collinear regressors dropped during
        estimation.
    fixef_counts : FixedEffectCounts
        Counts of absorbed fixed-effect levels, intercepts, and varying slopes
        used in inference.
    variance_covariance : VarianceCovariance
        Current variance-covariance matrix, variance estimator, small-sample
        correction, and degrees of freedom. Updated by `vcov()`.
    capabilities : Capabilities
        Operations supported by this fit. Individual methods can also require
        specific weights, fixed effects, or retained data.
    fitted_values : FittedValues
        Fitted values in estimation-sample order. Removed by `lean=True`.
    model_matrix : ModelMatrix
        Formula-derived model matrix. Removed by `store_data=False` or
        `lean=True`.
    within_data : WithinLinearData
        Demeaned dependent variable and regressors after collinear regressors
        are dropped (not multiplied by square-root weights). Removed by
        `lean=True`.
    observation_weights : ObservationWeights
        Observation weights and their interpretation (`aweights` or `fweights`).
        Removed by `lean=True`.
    sandwich : SandwichComponents
        Scores, Hessian, and bread for the variance-covariance matrix. Absent
        on fixed-effects-only fits; removed by `lean=True`.
    wald : WaldTest
        Latest Wald test. Non-IV OLS fits with coefficients run the joint test
        automatically; `wald_test()` updates this attribute.
    fixef_estimates : FixedEffectEstimates
        Populated by `fixef()`: fixed-effect estimates and their per-row
        contribution `sumFE`.
    ritest_statistics : RitestStatistics
        Populated by `ritest(store_ritest_statistics=True)` for inspection or
        plotting with `plot_ritest()`.
    preconditioner : Preconditioner or None
        Within-backend preconditioner used in demeaning, when available. Can
        be reused on a later fit over the same design.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
    fit.tidy()
    fit.fitstat.r2_within
    ```

    Notes
    -----
    Retention options remove attributes rather than setting them to `None`;
    see [data retention](/reference-guide/model-retention.qmd). Subclasses
    inherit these methods but do not support every operation; see
    [model support](/reference-guide/model-support.qmd).

    The private attributes of PyFixest 0.60, such as `_se`, `_vcov`, or `_N`,
    now live on the structured attributes above. Names read by table and
    marginal-effects integrations remain as compatibility aliases; other 0.60
    private attributes raise `AttributeError`; see
    [Migrating Fitted-Model Attributes](/how-to/migrate-fit-attributes.qmd).

    See Also
    --------
    [pf.feols()](/reference/estimation.api.feols.feols.qmd),
    [FixestMulti](/reference/estimation.FixestMulti_.FixestMulti.qmd).
    """

    collinearity: CollinearityCheck
    sandwich: SandwichComponents
    fitted_values: FittedValues
    fitstat: FitStatistics
    variance_covariance: VarianceCovariance
    wald: WaldTest
    ritest_statistics: RitestStatistics
    fixef_estimates: FixedEffectEstimates

    # The fit is a single least-squares solve, so the fast CRV3 jackknife and
    # the fast ritest algorithm apply. Subclasses with other fits override it.
    _closed_form_ols: bool = True

    # Features this model class supports; __init__ copies them to
    # `capabilities`. Each subclass declares its own value in full.
    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=True,
        hac_inference=True,
        multiway_clustering=True,
        wildboottest=True,
        cluster_causal_variance=True,
        decomposition=True,
        prediction=True,
        prediction_inference=True,
        fixed_effect_recovery=True,
        randomization_inference=True,
        sherman_morrison_update=True,
        anytime_valid_inference=True,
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
        self.options = options
        self.model = self._describe_model(
            parsed_formula=FixestFormula, sample_split=sample_split
        )
        if FixestFormula.has_varying_slopes:
            self._check_varying_slopes_support()
        self._model_name_plot = self.model.model_name

        if sample_split is None:
            pass
        elif sample_split.value is None:
            data = data.loc[data[sample_split.var].notnull()]
        else:
            data = data.loc[data[sample_split.var] == sample_split.value]

        data = data.reset_index(drop=True)

        self._data = data.copy() if options.copy_data else data
        self._demean_cache = DemeanCache(lookup_demeaned_data, lookup_preconditioner)

        self.capabilities = self._declared_capabilities
        if self.options.has_weights:
            self.capabilities = replace(self.capabilities, wildboottest=False)
        if FixestFormula.has_varying_slopes:
            # These methods rebuild or reuse plain fixed-effect codes.
            self.capabilities = replace(
                self.capabilities,
                crv3_inference=False,
                hac_inference=False,
                wildboottest=False,
                decomposition=False,
                prediction=False,
                fixed_effect_recovery=False,
                randomization_inference=False,
            )

    def _check_varying_slopes_support(self) -> None:
        """Reject estimators and demeaners that cannot absorb varying slopes."""
        demeaner = self.options.demeaner
        if not isinstance(demeaner, LsmrDemeaner) or demeaner.backend != "within":
            raise ValueError(
                "Varying slopes such as `f1[z]` require "
                "`LsmrDemeaner(backend='within')`, the default demeaner."
            )

    def _describe_model(
        self,
        *,
        parsed_formula: FixestFormula,
        sample_split: SampleSplit | None,
    ) -> ModelDescription:
        """Describe the model this class fits, before its model matrix exists.

        Subclasses override this to name their estimation function and its
        inference distribution. The matrix-time fields stay empty until
        `_publish_model_matrix()` republishes the description with them. An
        unsplit fit publishes ``None`` as its split variable and value.
        """
        model_name = parsed_formula.render()
        if sample_split is not None:
            sample_label = (
                "all" if sample_split.value is None else repr(sample_split.value)
            )
            model_name += f" (Sample: {sample_split.var} = {sample_label})"

        return ModelDescription(
            parsed_formula=parsed_formula,
            method="feols",
            is_iv=False,
            model_name=model_name,
            sample_split=sample_split,
            inference_dist=T_DIST,
        )

    def prepare_model_matrix(self):
        """Build and retain the canonical formula-derived estimator inputs."""
        if len(self._data) == 0:
            self._raise_empty_sample(dropped=DroppedRowCounts())
        model_matrix = create_model_matrix(
            formula=self.model.parsed_formula,
            data=self._data,
            drop_singletons=self.options.drop_singletons,
            drop_intercept=self.options.drop_intercept,
            weights=self.options.weights,
            offset=self.options.offset,
            context=self.options.context,
        )
        self._publish_model_matrix(model_matrix)

        # an empty drop still rebuilds the whole frame, so guard it
        if model_matrix.dropped_row_index:
            self._data = self._data.drop(index=list(model_matrix.dropped_row_index))

        return model_matrix

    def _publish_model_matrix(self, model_matrix):
        """Publish structurally immutable formula, sample, and weight state."""
        if model_matrix.n_rows == 0:
            self._raise_empty_sample(dropped=model_matrix.dropped_by_stage)
        self.model_matrix = model_matrix
        independent = model_matrix.independent
        self.model = replace(
            self.model,
            depvar=model_matrix.dependent.columns[0],
            fixed_effects=_fixed_effect_names(model_matrix=model_matrix),
            interacted_covariates=(
                tuple(i_term_columns(model_matrix.model_spec[_ModelMatrixKey.main].rhs))
            ),
            model_spec=model_matrix.model_spec,
        )
        self._X_is_empty = independent.shape[1] == 0

        self._coefnames = independent.columns.tolist()

        self.fixef_counts = _fixed_effect_counts(model_matrix=model_matrix)

        self.observation_weights = self._set_observation_weights()
        weights = self.observation_weights
        n_rows = model_matrix.n_rows
        # Frequency weights count repeated observations; other fits count rows.
        if weights.weights_type == "fweights":
            assert weights.values is not None
            n_obs: int | float = float(weights.values.sum())
        else:
            n_obs = n_rows
        self.sample_info = EstimationSample(
            dropped_row_index=model_matrix.dropped_row_index,
            n_rows=n_rows,
            n_obs=n_obs,
            dropped_by_stage=model_matrix.dropped_by_stage,
        )

    def _raise_empty_sample(self, *, dropped: DroppedRowCounts) -> None:
        if dropped.total:
            stages = {
                "missing values": dropped.missing,
                "infinite values": dropped.infinite,
                "zero weights": dropped.zero_weight,
                "singleton fixed-effect levels": dropped.singleton,
                "separation": dropped.separation,
            }
            reasons = ", ".join(
                f"{reason}={count}" for reason, count in stages.items() if count
            )
            explanation = (
                f"Filtering removed all {dropped.total} input rows ({reasons})."
            )
            remedy = "Check these inputs before refitting."
        else:
            explanation = "The model received 0 input rows."
            remedy = "Pass data with observations for this model."
        raise EmptyEstimationSampleError(
            f"No observations are available for {self.model.model_name!r}. "
            f"{explanation} {remedy}"
        )

    def _validate_response(self) -> None:
        """Validate estimator-specific response constraints, if any."""

    def _set_observation_weights(self) -> ObservationWeights:
        """Build canonical user-scale observation weights for this row sample."""
        weights = self.model_matrix.weights
        if weights is None:
            return ObservationWeights.unweighted()

        weights_type = cast(WeightsTypeOptions, self.options.weights_type)
        return ObservationWeights.from_values(
            weights.to_numpy().reshape(-1),
            weights_type=weights_type,
        )

    def _fixed_effects_for_demeaning(self) -> np.ndarray | list[Effect]:
        """Return the fixed effects in the form the demeaner consumes.

        Slope designs need complete effects; plain codes keep the single-factor
        MAP fallback available.
        """
        if self.model.parsed_formula.has_varying_slopes:
            effects = self.model_matrix.effects
            assert effects is not None
            return effects
        fixed_effects = self.model_matrix.fixed_effects
        assert fixed_effects is not None
        return fixed_effects.to_numpy()

    def _demean(self) -> WithinLinearData:
        """Convert the dependent variable and regressors to arrays and demean them.

        The returned arrays are in the units of the data; they are not
        multiplied by square-root weights.
        """
        response_frame = self.model_matrix.dependent
        design_frame = self.model_matrix.independent
        response = response_frame.to_numpy(dtype=np.float64)
        design = design_frame.to_numpy(dtype=np.float64)

        fixed_effects = self.model_matrix.fixed_effects
        if fixed_effects is not None:
            response, design, _ = self._demean_cache.demean_yx(
                response,
                design,
                y_keys=self.model_matrix.column_keys("dependent"),
                x_keys=self.model_matrix.column_keys("independent"),
                fe=self._fixed_effects_for_demeaning(),
                weights=self.observation_weights.values,
                na_index=self.sample_info.dropped_row_index,
                demeaner=self.options.demeaner,
            )
        return WithinLinearData(response=response, design=design)

    @property
    def preconditioner(self) -> Preconditioner | None:
        """The within preconditioner used during demeaning, if any.

        ``None`` when no preconditioner participated in the solve —
        ``preconditioner='off'``, single-FE designs (MAP fallback), or any
        non-within backend. Otherwise the instance built on the first solve
        for this model's row sample, or the additive Schwarz preconditioner
        that replaced it when a later adaptive solve escalated. Pass it back via
        ``LsmrDemeaner(backend='within', preconditioner=...)`` to skip the
        setup phase on a later fit over the same design.
        """
        return self._demean_cache.lookup_preconditioner.get(
            self.sample_info.dropped_row_index
        )

    def _drop_multicollinear_within_data(
        self, within_data: WithinLinearData
    ) -> WithinLinearData:
        """Return demeaned data after the established unweighted rank check."""
        design = within_data.design
        if design.shape[1] == 0:
            # Fixed-effects-only model: nothing to check, but the attribute is
            # published for every fitted model.
            self.collinearity = CollinearityCheck(
                dropped_coef_names=(),
                mask=tuple(False for _ in self._coefnames),
                coefnames=tuple(self._coefnames),
            )
            return within_data

        design, collinearity = drop_multicollinear_variables(
            design,
            self._coefnames,
            self.options.collin_tol,
        )
        self.collinearity = collinearity
        self._coefnames = list(collinearity.coefnames)

        return replace(within_data, design=design)

    def _set_within_data(self, within_data: WithinLinearData) -> None:
        """Publish canonical demeaned data after column selection."""
        self.within_data = within_data
        self._X_is_empty = within_data.design.shape[1] == 0
        self._k = within_data.design.shape[1]

    def _prediction_design(self) -> np.ndarray:
        """Return the coefficient-ordered design for the shared predict() method.

        Linear and quantile models retain it in within_data. The GLM override
        reads the corresponding final IWLS design from working_state.
        """
        require_retained(self, "predict", "within_data")
        return self.within_data.design

    def _fixef_dependent(self) -> np.ndarray:
        """Return the dependent variable of the fixed-effect regression in `fixef()`.

        `fixef()` regresses this variable minus `X @ beta_hat` on the fixed
        effects. Linear models use the observed `Y` of the estimation sample;
        the GLM override uses the linear predictor net of the offset.
        """
        return self.model_matrix.dependent.to_numpy().flatten().astype(np.float64)

    def get_fit(self) -> None:
        """
        Fit an OLS model.

        Returns
        -------
        None
        """
        within_data = self._drop_multicollinear_within_data(self._demean())
        self._set_within_data(within_data)

        if self._X_is_empty:
            # Fixed-effects-only model: no coefficients, residuals are the
            # within-transformed response, and the plan skips vcov().
            self._beta_hat = np.empty(0)
            self._u_hat = within_data.response.flatten()
        else:
            fit = fit_ols(
                X=within_data.design,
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

    def _publish_fit_statistics(self) -> None:
        """Publish `_fit_statistics()` as `fitstat`."""
        self.fitstat = self._fit_statistics()

    def _fit_statistics(self) -> FitStatistics:
        """Compute the goodness-of-fit measures of the fitted model.

        `_publish_fit_statistics()` stores the result as `fitstat` right after
        `get_fit()`, before `lean=True` clears the arrays read here.
        Subclasses override this hook to compute their own measures; an
        override returns ``FitStatistics()`` where the estimator defines none.
        """
        # Empty designs are used only for demeaning and may have no residual
        # degrees of freedom. Leave their fit statistics undefined.
        if self._X_is_empty:
            return FitStatistics()
        return linear_fit_statistics(
            Y=self.model_matrix.dependent.to_numpy(),
            Y_within=self.within_data.response,
            residuals=self._u_hat,
            weights=self.observation_weights.values,
            N=self.sample_info.n_obs,
            k=self._k,
            k_fe=self.fixef_counts.fixef_dof,
            has_intercept=not self.options.drop_intercept,
            has_fixef=self.model.has_fixef,
        )

    def _finalize_fit(self) -> None:
        """Run the Wald test that every coefficient except the intercept is zero."""
        self.wald_test()

    def _default_wald_restrictions(self) -> np.ndarray:
        """Select every coefficient except the intercept."""
        return np.eye(self._k)[[name != "Intercept" for name in self._coefnames]]

    def _iter_fitted_models(self) -> tuple[Feols, ...]:
        """Yield this fitted model to the result container."""
        return (self,)

    def vcov(
        self,
        vcov: str | dict[str, str],
        vcov_kwargs: dict[str, str | int] | None = None,
        data: DataFrameType | None = None,
    ) -> Feols:
        """Update a fitted model's variance-covariance matrix and inference in place.

        Returns the same fitted model without refitting coefficients, updating
        `variance_covariance` and `coeftable`.

        Parameters
        ----------
        vcov : str or dict[str, str]
            Variance estimator: `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`,
            `"NW"` (Newey-West), or `"DK"` (Driscoll-Kraay); quantile
            regression fits also accept `"nid"`. For cluster-robust inference,
            pass a dict such as `{"CRV1": "clustervar"}` or
            `{"CRV3": "clustervar"}` (join multiple cluster variables with
            `+`, e.g. `{"CRV1": "f1 + f2"}`).
            Unsupported choices raise an error: `"HC2"` and `"HC3"` reject
            fixed effects and IV; `"CRV3"` rejects IV, non-Poisson GLMs,
            varying slopes, and quantile regression; HAC rejects quantile
            regression, varying slopes, and `weights_type="fweights"`; quantile
            regression rejects multiway clustering; `did2s()` rejects `vcov()`
            entirely. See `fit.capabilities`.
        vcov_kwargs : dict[str, str | int], optional
            Additional arguments for HAC variance estimators: `"lag"` (number
            of lags; required for time-series Newey-West), `"time_id"`
            (required for `"NW"` and `"DK"`), and `"panel_id"` (required for
            `"DK"` and panel Newey-West).
        data : DataFrameType, optional
            No longer supported; passing a DataFrame raises `ValueError`.
            `vcov()` uses the estimation sample retained on the fitted model.
            This argument will be removed in a future release.

        Notes
        -----
        All `vcov()` updates—including `"iid"` and `"hetero"`—require the
        retained estimation sample (`store_data=True, lean=False`). Cluster and
        time variables are read from that sample, so they need not appear in
        the formula. When fitting with `store_data=False` or `lean=True`,
        choose `vcov` at estimation time instead.

        Returns
        -------
        Feols
            The same fitted model (preserving its subclass), with updated
            inference.

        Examples
        --------
        Update the variance estimator in place and inspect the new table:

        ```{python}
        import pyfixest as pf

        fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
        fit.vcov("iid").tidy()
        ```

        ```{python}
        # switch to cluster-robust inference
        fit.vcov({"CRV1": "f1"}).tidy()
        ```

        See [Small-sample corrections](/explanation/ssc.qmd) for how `ssc`
        interacts with each variance estimator.
        """
        if data is not None:
            raise ValueError(
                "The `data` argument of `vcov()` is no longer supported: the "
                "covariance matrix uses the estimation sample stored on the "
                "model. Call `vcov()` without `data`. To cluster on a variable "
                "missing from the estimation data, refit with it included."
            )
        self._require_capability(
            capability="covariance_update",
            method="vcov",
            exception_type=VcovTypeNotSupportedError,
        )
        spec = VcovSpec.from_user_input(vcov, vcov_kwargs)
        if self._X_is_empty:
            # Fixed-effects-only model: no coefficients, so there is no
            # covariance to compute; estimation skips this step as well, after
            # rejecting cluster and HAC columns that are not in the data.
            self._check_vcov_columns(spec)
            return self
        self._check_vcov_support(spec)
        return self._vcov_from_spec(spec)

    def _check_vcov_columns(self, spec: VcovSpec) -> None:
        """Reject cluster and HAC columns absent from a retained estimation sample."""
        if not hasattr(self, "_data"):
            return
        columns = (*spec.clustervar, spec.time_id, spec.panel_id)
        missing = [
            column
            for column in columns
            if column is not None and column not in self._data.columns
        ]
        if missing:
            raise ValueError(
                f"vcov() columns {missing!r} are absent from the model's estimation "
                "sample. Pass existing columns to vcov() or refit with those "
                "columns included."
            )

    def _check_vcov_support(self, spec: VcovSpec) -> None:
        """Reject a variance estimator this model cannot compute.

        Reads only the model description, options, and capabilities, so the
        estimation pipeline runs it before fitting.
        """
        if spec.vcov_type_detail in ("HC2", "HC3"):
            if self.model.has_fixef:
                raise VcovTypeNotSupportedError(
                    "The HC2 and HC3 variance estimators are not supported for models with fixed effects. "
                    f"Got vcov={spec.vcov_type_detail!r}. Use an available variance estimator "
                    "such as HC1 if appropriate."
                )
            if self.model.is_iv:
                raise VcovTypeNotSupportedError(
                    "The HC2 and HC3 variance estimators are not supported for IV models. "
                    f"Got vcov={spec.vcov_type_detail!r}. Use an available variance estimator "
                    "such as HC1 if appropriate."
                )
        if spec.vcov_type == "CRV":
            if len(spec.clustervar) > 1 and not self.capabilities.multiway_clustering:
                raise NotImplementedError(
                    f"Multiway clustering is not supported for {type(self).__name__} models. "
                    f"Got vcov={spec.vcov_type_detail!r} with columns {spec.clustervar!r}."
                )
            if spec.vcov_type_detail == "CRV3" and not self.capabilities.crv3_inference:
                raise VcovTypeNotSupportedError(
                    f"CRV3 inference is not supported for {self._describe_fits()}. "
                    "Use CRV1 if it is appropriate for the sampling design."
                )
        if spec.vcov_type == "HAC":
            if not self.capabilities.hac_inference:
                raise NotImplementedError(
                    f"HAC inference is not supported for {self._describe_fits()}. "
                    f"Got vcov={spec.vcov_type_detail!r}. "
                    "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
                )
            if self.options.has_weights and self.options.weights_type == "fweights":
                raise NotImplementedError(
                    "HAC inference (NW, DK) is not supported with `weights_type='fweights'`. "
                    f"Got vcov={spec.vcov_type_detail!r}."
                )
        if spec.vcov_type == "nid":
            raise NotImplementedError(
                "Only models of type Quantreg support a variance-covariance matrix of type 'nid'. "
                "Choose a covariance type supported by the fitted estimator. "
                "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
            )

    def _vcov_from_spec(self, spec: VcovSpec) -> Feols:
        """Compute and publish the variance-covariance matrix for `spec`.

        `vcov()` parses and checks the user's input first; the estimation
        pipeline passes the spec it parsed before fitting.
        """
        require_retained(self, "vcov", "_data")

        vcov_type = spec.vcov_type

        # Every estimator follows the same three steps: small-sample factors,
        # one unadjusted term per cluster dimension, and their combination.
        G: tuple[int, ...] = ()
        columns = vcov_columns(spec=spec, data=self._data)
        if vcov_type == "CRV":
            if columns.clusters is None:
                raise ValueError(
                    "Clustered inference needs the cluster columns. "
                    "Please report this pyfixest bug."
                )
            # Only level intercepts can be nested in clusters; every
            # varying-slope coefficient counts.
            has_intercept = self.fixef_counts.has_intercept_by_fe
            fixed_effects = self.model_matrix.fixed_effects
            prep = prepare_cluster_state(
                cluster_df=columns.clusters,
                ssc=self.options.ssc,
                fixef=tuple(compress(self.model.fixed_effects, has_intercept)),
                fe=None
                if fixed_effects is None
                else fixed_effects.loc[:, list(has_intercept)],
                n_levels_by_fe=tuple(
                    compress(self.fixef_counts.n_levels_by_fe, has_intercept)
                ),
            )
            G = tuple(int(g) for g in prep.G)
            correction = get_ssc(
                ssc_options=self.options.ssc,
                counts=self._dof_counts(
                    G=G,
                    k_fe_nested=prep.k_fe_nested,
                    n_fe_fully_nested=prep.n_fe_fully_nested,
                ),
                vcov_type=vcov_type,
            )
            adj_factors = correction.adj * np.array(prep.vcov_signs)
            terms = [
                self._vcov_crv_cluster(
                    clustid=clustid,
                    cluster_col=cluster_col,
                    vcov_type_detail=spec.vcov_type_detail,
                )
                for clustid, cluster_col in prep.dimensions()
            ]
        else:
            time_periods: tuple[int, ...] = ()
            if vcov_type == "iid":
                term = self._vcov_iid()
            elif vcov_type == "hetero":
                term = self._vcov_hetero(vcov_type_detail=spec.vcov_type_detail)
            elif vcov_type == "HAC":
                if columns.time is None:
                    raise ValueError(
                        "HAC inference needs the time column. "
                        "Please report this pyfixest bug."
                    )
                term = self._vcov_hac(spec, time=columns.time, panel=columns.panel)
                time_periods = (np.unique(np.asarray(columns.time)).shape[0],)
            elif vcov_type == "nid":
                term = self._vcov_nid()
            else:
                raise ValueError(f"Unknown vcov type {vcov_type!r}.")
            correction = get_ssc(
                ssc_options=self.options.ssc,
                counts=self._dof_counts(G=time_periods),
                vcov_type=vcov_type,
            )
            adj_factors = correction.adj
            terms = [term]
        term = combine_terms(terms, adj_factors)

        self.variance_covariance = VarianceCovariance(
            vcov=term.vcov,
            meat=term.meat,
            ssc=adj_factors,
            df_k=correction.df_k,
            df_t=correction.df_t,
            spec=spec,
            G=G,
        )
        self.get_inference()

        return self

    def _dof_counts(
        self,
        *,
        G: tuple[int, ...] = (),
        k_fe_nested: int = 0,
        n_fe_fully_nested: int = 0,
    ) -> DegreesOfFreedomCounts:
        "Bundle the model counts that enter get_ssc()."
        return DegreesOfFreedomCounts(
            N=self.sample_info.n_obs,
            k=self._k,
            k_fe=self.fixef_counts.n_levels,
            n_fe=self.fixef_counts.n_fixef,
            k_fe_nested=k_fe_nested,
            n_fe_fully_nested=n_fe_fully_nested,
            k_slopes=self.fixef_counts.n_slope_coefficients,
            G=G,
        )

    def _vcov_crv_cluster(
        self,
        *,
        clustid: np.ndarray,
        cluster_col: np.ndarray,
        vcov_type_detail: str,
    ) -> VcovTerm:
        "Pick CRV1 / CRV3-fast / CRV3-slow for one cluster column."
        if vcov_type_detail == "CRV1":
            return self._vcov_crv1(clustid=clustid, cluster_col=cluster_col)

        use_fast = self._closed_form_ols and not self.model.has_fixef
        crv3 = self._vcov_crv3_fast if use_fast else self._vcov_crv3_slow
        return VcovTerm(vcov=crv3(clustid=clustid, cluster_col=cluster_col), meat=None)

    def _vcov_iid(self) -> VcovTerm:
        vcov = vcov_iid_ols(
            residuals=self._u_hat,
            bread=self.sandwich.bread,
            N=self.sample_info.n_obs,
            weights=self.observation_weights.values,
        )
        return VcovTerm(vcov=vcov, meat=None)

    def _vcov_hetero(self, *, vcov_type_detail: str) -> VcovTerm:
        observation_weights = self.observation_weights.values
        meat = meat_hetero(
            sandwich=self.sandwich,
            X=self.within_data.design,
            frequency_weights=(
                observation_weights.reshape((-1, 1))
                if observation_weights is not None
                and self.options.weights_type == "fweights"
                else None
            ),
            normal_equation_weights=observation_weights,
            vcov_type_detail=cast(HeteroVcovTypeOptions, vcov_type_detail),
        )
        bread = self.sandwich.bread
        return VcovTerm(vcov=bread @ meat @ bread, meat=meat)

    def _vcov_hac(
        self, spec: VcovSpec, *, time: pd.Series, panel: pd.Series | None
    ) -> VcovTerm:
        time_id, panel_id = spec.time_id, spec.panel_id
        detail = cast(HacVcovTypeOptions, spec.vcov_type_detail)
        try:
            sortable = np.issubdtype(time, np.number) or np.issubdtype(
                time, np.datetime64
            )
        except (TypeError, ValueError):
            sortable = False
        if not sortable:
            raise ValueError(
                f"vcov={detail!r} needs a numeric or datetime time_id column. "
                f"Column {time_id!r} has dtype {time.dtype}. Convert it to a "
                "chronologically ordered numeric or datetime column."
            )

        time_arr = time.to_numpy()
        panel_arr = panel.to_numpy() if panel is not None else None
        if panel_arr is None and detail == "NW":
            missing_time = int(pd.isna(time_arr).sum())
            if missing_time:
                raise ValueError(
                    f"Time-series Newey-West inference found {missing_time} missing "
                    f"values in time_id column {time_id!r} on the estimation sample. "
                    "Supply a time value for every observation before refitting. "
                    "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
                )

        meat = meat_hac(
            scores=self.sandwich.scores,
            time_arr=time_arr,
            panel_arr=panel_arr,
            lag=spec.lag,
            vcov_type_detail=detail,
            time_id=time_id,
            panel_id=panel_id,
        )
        bread = self.sandwich.bread
        return VcovTerm(vcov=bread @ meat @ bread, meat=meat)

    def _vcov_nid(self) -> VcovTerm:
        raise NotImplementedError(
            "Only models of type Quantreg support a variance-covariance matrix of type 'nid'. "
            "Choose a covariance type supported by the fitted estimator. "
            "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
        )

    def _vcov_crv1(self, clustid: np.ndarray, cluster_col: np.ndarray) -> VcovTerm:
        meat = meat_crv1(
            scores=self.sandwich.scores,
            clustid=clustid,
            cluster_col=cluster_col,
        )
        bread = self.sandwich.bread
        return VcovTerm(vcov=bread @ meat @ bread, meat=meat)

    def _vcov_crv3_fast(self, clustid, cluster_col) -> np.ndarray:
        return vcov_crv3_fast(
            X=self.within_data.design,
            Y=self.within_data.response,
            weights=self.observation_weights.values,
            beta_hat=self._beta_hat,
            clustid=clustid,
            cluster_col=cluster_col,
        )

    def _vcov_crv3_slow(self, clustid, cluster_col) -> np.ndarray:
        beta_jack = np.zeros((len(clustid), self._k))

        for ixg, g in enumerate(clustid):
            data = self._data[~np.equal(g, cluster_col)]
            fit = refit(
                self,
                data=data,
                # inference not needed, iid fastest to compute
                vcov=VcovSpec(vcov_type="iid", vcov_type_detail="iid"),
            )
            beta_jack[ixg, :] = fit.coef().to_numpy()

        beta_center = self._beta_hat

        vcov_mat = np.zeros((self._k, self._k))
        for ixg, _ in enumerate(clustid):
            beta_centered = beta_jack[ixg, :] - beta_center
            vcov_mat += np.outer(beta_centered, beta_centered)

        return vcov_mat

    def _clear_attributes(self):
        """Apply the configured fitted-model retention policy.

        Only instance state is dropped; the class-level descriptors of the
        deprecated 0.60 attributes stay and read the remaining typed state.
        """
        state = vars(self)
        for attr in omitted_attributes(self.options.retention):
            state.pop(attr, None)

    def wald_test(
        self,
        R: np.ndarray | None = None,
        q: float | np.ndarray | None = None,
        distribution: WaldDistributionOptions = "F",
    ) -> WaldTest:
        """Conduct Wald test.

        Compute a Wald test for a linear hypothesis of the form `R * beta = q`.
        where R is m x k matrix, beta is a k x 1 vector of coefficients,
        and q is m x 1 vector.
        By default, tests the joint null hypothesis that all coefficients except
        the intercept are zero.

        Parameters
        ----------
        R : array-like, optional
            The matrix R of the linear hypothesis.
            If `None`, selects every coefficient except the intercept.
        q : array-like, optional
            The vector q of the linear hypothesis.
            If `None`, defaults to a vector of zeros.
        distribution : str, optional
            The distribution to use for the p-value. Can be either `F` or `chi2`.
            Defaults to `F`. The F distribution is only used for the default
            joint null and for an identity `R` with zero `q`; any other
            restriction falls back to `chi2` with a warning.

        Returns
        -------
        WaldTest
            The test statistic of the reference distribution used, its p-value,
            both scalings of the Wald quadratic form, and the degrees of
            freedom. See [WaldTest](/reference/estimation.state.WaldTest.qmd).

        Examples
        --------
        ```{python}
        import numpy as np
        import pyfixest as pf

        data = pf.get_data()
        fit = pf.feols("Y ~ X1 + X2| f1", data, vcov={"CRV1": "f1"}, ssc=pf.ssc(k_adj=False))

        R = np.array([[1,-1]] )
        q = np.array([0.0])

        # Wald test
        wald = fit.wald_test(R=R, q=q, distribution = "chi2")

        print(f"Python statistic: {wald.stat}")
        print(f"Python p-value: {wald.pvalue}")
        ```

        Notes
        -----
        Stores the result on `fit.wald`. Columns of `R` must follow
        `fit.coef().index` order, and the test uses the model's current
        variance-covariance matrix. Without `R`, a fit whose only coefficient
        is the intercept has nothing to test: the statistics and the p-value
        are `nan` and `df1` is 0.
        """
        _validate_literal_argument(
            distribution, WaldDistributionOptions, name="distribution"
        )

        uses_default_R = R is None
        R = (
            self._default_wald_restrictions()
            if R is None
            else np.atleast_2d(np.asarray(R, dtype=float))
        )
        q = _normalize_q(q=q, n_restrictions=R.shape[0])

        covariance = self.variance_covariance
        if covariance.spec.is_clustered:
            df2: int | float = min(covariance.G) - 1
        else:
            df2 = (
                self.sample_info.n_obs
                - self._k
                - self.fixef_counts.n_levels
                - self.fixef_counts.n_slope_coefficients
            )

        if uses_default_R and R.shape[0] == 0:
            self.wald = WaldTest(
                stat=np.nan,
                pvalue=np.nan,
                df1=0,
                df2=df2,
                distribution=distribution,
                vcov_type=covariance.spec.vcov_type_detail,
                wald_statistic=np.nan,
                f_statistic=np.nan,
            )
            return self.wald

        # The F distribution is only used for the default joint test and for
        # the joint test that all coefficients are zero (R identity), q zero.
        R_is_joint_null = uses_default_R or np.array_equal(R, np.eye(self._k))
        q_is_zero = not np.any(q)
        if distribution == "F" and not (R_is_joint_null and q_is_zero):
            reasons = []
            if not R_is_joint_null:
                reasons.append("R is not an identity matrix")
            if not q_is_zero:
                reasons.append("q is not a zero vector")
            warnings.warn(
                f"Distribution changed to chi2, as {' and '.join(reasons)}.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )
            distribution = "chi2"

        self.wald = wald_test(
            beta_hat=self._beta_hat,
            vcov=covariance.vcov,
            R=R,
            q=q,
            df2=df2,
            distribution=distribution,
            vcov_type=covariance.spec.vcov_type_detail,
        )

        return self.wald

    def wildboottest(
        self,
        reps: int,
        cluster: str | None = None,
        param: str | None = None,
        weights_type: str = "rademacher",
        impose_null: bool = True,
        bootstrap_type: str = "11",
        seed: int | None = None,
        k_adj: bool = True,
        G_adj: bool = True,
        parallel: bool = False,
        return_bootstrapped_t_stats=False,
    ):
        """Run a wild bootstrap test for one coefficient.

        Requires the optional `wildboottest` package. Only unweighted OLS fits
        without varying slopes support the wild bootstrap; IV, GLM, Poisson,
        quantile regression, varying-slope, `did2s()`, and weighted fits raise
        `NotImplementedError`.

        Parameters
        ----------
        reps : int
            Number of bootstrap replications.
        cluster : str or list[str], optional
            Cluster variable. Defaults to `None`, which uses the fit's cluster
            variable (`fit.variance_covariance.spec.clustervar`) if clustered,
            or runs a heteroskedastic wild bootstrap otherwise. Only one
            cluster variable is supported.
        param : str
            Name of the coefficient to test (null: coefficient equals zero).
            Required; passing `None` raises `ValueError`.
        weights_type : str, optional
            Bootstrap weights: `"rademacher"` (default), `"mammen"`, `"webb"`,
            or `"norm"`. The heteroskedastic bootstrap supports only
            `"rademacher"` and `"norm"`.
        impose_null : bool, optional
            Whether to impose the null hypothesis on the bootstrap DGP.
            Defaults to `True`.
        bootstrap_type : str, optional
            Bootstrap type following MacKinnon, Nielsen, and Webb (2023):
            `"11"` (default) or `"31"`; the heteroskedastic bootstrap also
            accepts `"21"`.
        seed : int, optional
            Random seed for reproducibility. Defaults to `None`.
        k_adj : bool, optional
            Whether to apply the small-sample correction for observations and
            regressors (cluster bootstrap only). Defaults to `True`.
        G_adj : bool, optional
            Whether to apply the small-sample correction for the number of
            clusters (cluster bootstrap only). Defaults to `True`.
        parallel : bool, optional
            Whether to run the bootstrap in parallel. Defaults to `False`.
        return_bootstrapped_t_stats : bool, optional
            If `True`, return a tuple of the summary `Series` and the
            bootstrapped t-statistics. Defaults to `False`.

        Returns
        -------
        pd.Series
            A `Series` with entries `param`, `t value` (non-bootstrapped
            t-statistic), `Pr(>|t|)` (bootstrapped p-value), `bootstrap_type`,
            `inference` (`"HC"` or `"CRV(<cluster>)"`), `impose_null`, and
            `ssc`. Returns `(Series, bootstrapped_t_stats)` when
            `return_bootstrapped_t_stats=True`.

        Examples
        --------
        ```{python}
        import pyfixest as pf

        data = pf.get_data()
        fit = pf.feols("Y ~ X1 + X2 | f1", data)

        fit.wildboottest(param="X1", reps=99, seed=822)
        ```

        A wild cluster bootstrap with the WCR31 bootstrap type:

        ```{python}
        fit.wildboottest(
            param="X1", reps=99, seed=822, cluster="group_id", bootstrap_type="31"
        )
        ```

        Notes
        -----
        Install the optional package with `pip install wildboottest`. Leaves
        the fitted model's stored inference unchanged.
        """
        if param is not None and param not in self._coefnames:
            raise ValueError(
                f"wildboottest() param={param!r} is absent from the model's coefficients. "
                "Choose a name from fit.coef().index."
            )

        if not self.capabilities.wildboottest:
            if self.options.has_weights:
                raise NotImplementedError(
                    "Wild cluster bootstrap is not supported for WLS estimation. "
                    "See https://pyfixest.org/reference/estimation.models.feols_.Feols.wildboottest.html"
                )
            if self.model.parsed_formula.has_varying_slopes:
                raise NotImplementedError(
                    "Wild cluster bootstrap is not supported for models with varying slopes. "
                    "See https://pyfixest.org/reference/estimation.models.feols_.Feols.wildboottest.html"
                )
            raise NotImplementedError(
                "Wild cluster bootstrap is only supported for unweighted OLS models; "
                "it is not available for IV, GLM, quantile regression, or DID2S fits. "
                "See https://pyfixest.org/reference/estimation.models.feols_.Feols.wildboottest.html"
            )

        if param is None:
            raise ValueError(
                "param must name a coefficient to test; "
                f"choose from {list(self._coefnames)}."
            )

        cluster_list = []

        if cluster is not None and isinstance(cluster, str):
            cluster_list = [cluster]
        if cluster is not None and isinstance(cluster, list):
            cluster_list = cluster

        if cluster is None and self.variance_covariance.spec.is_clustered:
            cluster_list = list(self.variance_covariance.spec.clustervar)

        run_heteroskedastic = not cluster_list

        if not run_heteroskedastic and not len(cluster_list) == 1:
            raise NotImplementedError(
                "Multiway clustering is currently not supported with the wild cluster bootstrap."
            )

        if self.model.has_fixef or not run_heteroskedastic:
            require_retained(self, "wildboottest", "_data")
        else:
            require_retained(self, "wildboottest", "within_data")

        if not run_heteroskedastic and cluster_list[0] not in self._data.columns:
            raise ValueError(
                f"wildboottest() cluster={cluster_list[0]!r} is absent from the model's "
                "estimation sample. Pass an existing cluster variable or refit with it included."
            )

        try:
            from wildboottest.wildboottest import WildboottestCL, WildboottestHC
        except ImportError as exc:
            raise ImportError(
                "wildboottest() requires the optional `wildboottest` package. "
                "Install it with `pip install wildboottest`."
            ) from exc

        _Y, _X, _xnames = self._model_matrix_one_hot()

        R = np.zeros(len(_xnames))
        R[_xnames.index(param)] = 1
        r = 0

        if run_heteroskedastic:
            inference = "HC"

            boot = WildboottestHC(X=_X, Y=_Y, R=R, r=r, B=reps, seed=seed)
            boot.get_adjustments(bootstrap_type=bootstrap_type)
            boot.get_uhat(impose_null=impose_null)
            boot.get_tboot(weights_type=weights_type)
            boot.get_tstat()
            boot.get_pvalue(pval_type="two-tailed")
            full_enumeration_warn = False
            ssc_value = boot.small_sample_correction

        else:
            inference = f"CRV({cluster_list[0]})"

            cluster_array = self._data[cluster_list[0]].to_numpy().flatten()

            boot = WildboottestCL(
                X=_X,
                Y=_Y,
                cluster=cluster_array,
                R=R,
                B=reps,
                seed=seed,
                parallel=parallel,
            )
            boot.get_scores(
                bootstrap_type=bootstrap_type,
                impose_null=impose_null,
                adj=k_adj,
                cluster_adj=G_adj,
            )
            _, _, full_enumeration_warn = boot.get_weights(weights_type=weights_type)
            boot.get_numer()
            boot.get_denom()
            boot.get_tboot()
            boot.get_vcov()
            boot.get_tstat()
            boot.get_pvalue(pval_type="two-tailed")

            if full_enumeration_warn:
                warnings.warn(
                    "2^G < the number of boot iterations, setting full_enumeration to True.",
                    UserWarning,
                    stacklevel=_find_stack_level(),
                )
            ssc_value = boot.ssc

        if np.isscalar(boot.t_stat):
            boot.t_stat = np.asarray(boot.t_stat)
        else:
            boot.t_stat = boot.t_stat[0]

        res = {
            "param": param,
            "t value": boot.t_stat.astype(np.float64),
            "Pr(>|t|)": np.asarray(boot.pvalue).astype(np.float64),
            "bootstrap_type": bootstrap_type,
            "inference": inference,
            "impose_null": impose_null,
            "ssc": ssc_value,
        }

        res_df = pd.Series(res)

        if return_bootstrapped_t_stats:
            return res_df, boot.t_boot
        else:
            return res_df

    def ccv(
        self,
        treatment,
        cluster: str | None = None,
        seed: int | None = None,
        n_splits: int = 8,
        pk: float = 1,
        qk: float = 1,
    ) -> pd.DataFrame:
        """Compute the causal cluster variance following Abadie et al. (QJE 2023).

        Parameters
        ----------
        treatment : str
            Name of the binary (0/1) treatment regressor.
        cluster : str, optional
            Name of the cluster variable. Defaults to `None`, which uses the
            fit's cluster variable.
        seed : int, optional
            Random seed for cross-fitting splits. Defaults to `None`.
        n_splits : int, optional
            Number of cross-fitting splits. Defaults to 8.
        pk : float, optional
            Proportion of population clusters sampled. Defaults to 1.
        qk : float, optional
            Proportion of observations sampled within each cluster. Defaults
            to 1.

        Returns
        -------
        pd.DataFrame
            A `DataFrame` with two rows (`CCV` and `CRV1`) comparing causal
            cluster variance and standard CRV1 estimates, standard errors,
            test statistics, p-values, and 95% confidence bounds.

        Examples
        --------
        ```{python}
        import pyfixest as pf
        import numpy as np

        data = pf.get_data()
        rng = np.random.default_rng(123)
        data["D"] = rng.choice([0, 1], size=data.shape[0])

        fit = pf.feols("Y ~ D", data=data, vcov={"CRV1": "group_id"})
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=8, seed=123).head()
        ```

        Notes
        -----
        Requires an unweighted OLS fit without fixed effects and retained data
        (`store_data=True, lean=False`). `treatment` must be a binary (0/1)
        regressor in the model; see
        [model support](/reference-guide/model-support.qmd). Leaves the fit's
        stored inference unchanged.
        """
        if not self.capabilities.cluster_causal_variance:
            raise NotImplementedError(
                "The causal cluster variance estimator is not supported for "
                f"{self._describe_fits()}. ccv() requires an unweighted OLS fit "
                "without fixed effects. "
                "See https://pyfixest.org/reference/estimation.models.feols_.Feols.ccv.html"
            )
        if not isinstance(treatment, str):
            raise TypeError(f"ccv() treatment must be a string; got {treatment!r}.")
        if not (isinstance(cluster, str) or cluster is None):
            raise TypeError(f"ccv() cluster must be a string or None; got {cluster!r}.")
        if not (isinstance(seed, int) or seed is None):
            raise TypeError(f"ccv() seed must be an integer or None; got {seed!r}.")
        if not isinstance(n_splits, int):
            raise TypeError(f"ccv() n_splits must be an integer; got {n_splits!r}.")
        if n_splits < 1:
            raise ValueError(
                f"ccv() n_splits must be a positive integer; got {n_splits!r}."
            )
        for name, share in (("pk", pk), ("qk", qk)):
            if not isinstance(share, (int, float)):
                raise TypeError(f"ccv() {name} must be a number; got {share!r}.")
            if not 0 <= share <= 1:
                raise ValueError(
                    f"ccv() {name} must be between 0 and 1; got {share!r}."
                )

        if self.model.has_fixef:
            raise NotImplementedError(
                "The causal cluster variance estimator is currently not supported for models with fixed effects."
            )
        if self.options.has_weights:
            raise NotImplementedError(
                "The causal cluster variance estimator is currently not supported for models with weights."
            )

        if treatment not in self._coefnames:
            raise ValueError(
                f"ccv() treatment={treatment!r} is absent from the fitted coefficients. "
                "Choose a treatment coefficient from fit.coef().index."
            )

        if cluster is None:
            clustervar = self.variance_covariance.spec.clustervar
            if not clustervar:
                raise ValueError(
                    "No cluster variable found in the model fit. Pass a column name, "
                    "for example fit.ccv(treatment='treated', cluster='group')."
                )
            elif len(clustervar) > 1:
                raise ValueError(
                    "Multiway clustering is currently not supported with the causal cluster variance "
                    "estimator."
                )
            else:
                cluster = clustervar[0]

        require_retained(self, "ccv", "_data", "within_data")
        if cluster not in self._data.columns:
            raise ValueError(
                f"ccv() cluster={cluster!r} is absent from the model's estimation sample. "
                "Pass an existing cluster variable or refit with it included."
            )

        # Abadie et al. (2023): the cluster component in the CCV mixture and
        # its comparison row must use the same clusters as the split scores.
        # Refit locally to retain the fit's SSC and leave its inference intact.
        crv1_spec = VcovSpec.from_user_input({"CRV1": cluster})
        crv1_fit = (
            self
            if self.variance_covariance.spec == crv1_spec
            else refit(self, data=self._data, vcov=crv1_spec, same_sample=True)
        )

        rng = np.random.default_rng(seed)

        data = self._data
        Y = self.within_data.response.flatten()
        W = data[treatment].to_numpy()
        if not np.all(np.isin(W, [0, 1])):
            raise ValueError(
                f"Treatment variable '{treatment}' must be binary with values 0 and 1. "
                f"Observed values include {np.unique(W)[:5].tolist()!r}. Check the coding."
            )
        X = self.within_data.design
        cluster_vec = data[cluster].to_numpy()
        unique_clusters = np.unique(cluster_vec)

        tau_full = float(self.coef().loc[treatment])

        N = self.sample_info.n_obs
        G = len(unique_clusters)

        ccv_module = import_module("pyfixest.estimation.post_estimation.ccv")
        _compute_CCV = ccv_module._compute_CCV

        vcov_splits = 0.0
        for _ in range(n_splits):
            vcov_ccv = _compute_CCV(
                fit_fn=partial(
                    refit,
                    self,
                    # only the coefficients are read; iid is fastest to compute
                    vcov=VcovSpec(vcov_type="iid", vcov_type_detail="iid"),
                ),
                Y=Y,
                X=X,
                W=W,
                rng=rng,
                data=data,
                treatment=treatment,
                cluster_vec=cluster_vec,
                pk=pk,
                tau_full=tau_full,
            )
            vcov_splits += vcov_ccv

        vcov_splits /= n_splits
        vcov_splits /= N

        crv1_idx = self._coefnames.index(treatment)
        vcov_crv1 = crv1_fit.variance_covariance.vcov[crv1_idx, crv1_idx]
        vcov_ccv = qk * vcov_splits + (1 - qk) * vcov_crv1

        se = np.sqrt(vcov_ccv)
        tstat = tau_full / se
        df = G - 1
        pvalue = 2 * (1 - t.cdf(np.abs(tstat), df))
        alpha = 0.95
        z = np.abs(t.ppf((1 - alpha) / 2, df))
        z_se = z * se
        conf_int = np.array([tau_full - z_se, tau_full + z_se])

        res_ccv_dict: dict[str, float | np.ndarray] = {
            "Estimate": tau_full,
            "Std. Error": se,
            "t value": tstat,
            "Pr(>|t|)": pvalue,
            "2.5%": conf_int[0],
            "97.5%": conf_int[1],
        }

        res_ccv = pd.Series(res_ccv_dict)

        res_ccv.name = "CCV"

        res_crv1 = cast(pd.Series, crv1_fit.tidy().xs(treatment))
        res_crv1.name = "CRV1"

        return pd.concat([res_ccv, res_crv1], axis=1).T

    @overload
    def _model_matrix_one_hot(
        self, output: Literal["numpy"] = ...
    ) -> tuple[np.ndarray, np.ndarray, list[str]]: ...

    @overload
    def _model_matrix_one_hot(
        self, output: Literal["sparse"]
    ) -> tuple[np.ndarray, csc_matrix, list[str]]: ...

    def _model_matrix_one_hot(
        self, output: Literal["numpy", "sparse"] = "numpy"
    ) -> tuple[np.ndarray, np.ndarray | csc_matrix, list[str]]:
        """
        Transform a model matrix with fixed effects into a one-hot encoded matrix.

        Parameters
        ----------
        output : str, optional
            The type of output. Defaults to "numpy", in which case the returned matrices
            Y and X are numpy arrays. If set to "sparse", the returned design matrix X will
            be sparse.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, list[str]]
            A tuple with the dependent variable, the model matrix, and the column names.
        """
        if self.model.has_fixef:
            fml_linear, fixef = self.model.formula.split("|")
            fixef_vars = fixef.split("+")
            fixef_vars_C = [f"C({x})" for x in fixef_vars]
            fixef_fml = "+".join(fixef_vars_C)
            fml_dummies = f"{fml_linear} + {fixef_fml}"

            Y, X = formulaic.Formula(fml_dummies).get_model_matrix(
                self._data,
                output=output,
                context=FORMULAIC_TRANSFORMS | {**self.options.context},
            )
            xnames = X.model_spec.column_names
            Y = Y.toarray().flatten() if output == "sparse" else Y.flatten()
            X = csc_matrix(X) if output == "sparse" else X

            collinear = set(self.collinearity.dropped_coef_names)
            if collinear:
                keep = [i for i, name in enumerate(xnames) if name not in collinear]
                X = X[:, keep]
                xnames = [xnames[i] for i in keep]

        else:
            Y = self.within_data.response.flatten()
            X = self.within_data.design
            xnames = self._coefnames

        X = csc_matrix(X) if output == "sparse" else X

        return Y, X, xnames

    def _require_capability(
        self,
        *,
        capability: str,
        method: str,
        exception_type: type[Exception] = NotImplementedError,
        remedy: str = "See https://pyfixest.org/reference/ for supported fitted-model operations.",
    ) -> None:
        """Reject a post-estimation method the model class does not support."""
        if getattr(self.capabilities, capability):
            return
        raise exception_type(
            f"{method}() is not supported for {self._describe_fits()}: "
            f"fit.capabilities.{capability} is False. {remedy}"
        )

    def _describe_fits(self) -> str:
        """Name the kind of fit in messages about unsupported features."""
        features = []
        if self.model.is_iv:
            features.append("instruments")
        if self.model.parsed_formula.has_varying_slopes:
            features.append("varying slopes")
        estimator = f"'{self.model.method}' fits"
        return f"{estimator} with {' and '.join(features)}" if features else estimator

    def decompose(
        self,
        param: str | None = None,
        x1_vars: list[str] | str | None = None,
        decomp_var: str | None = None,
        type: decomposition_type = "gelbach",
        cluster: str | None = None,
        combine_covariates: dict[str, list[str]] | None = None,
        reps: int = 1000,
        seed: int | None = None,
        nthreads: int | None = None,
        agg_first: bool | None = None,
        only_coef: bool = False,
        digits=4,
    ) -> GelbachDecomposition:
        """Implement the Gelbach (2016) decomposition method for mediation analysis.

        Compares a short model of the dependent variable on `decomp_var` (and
        `x1_vars`) with the long model specified in the original `feols()` call.

        For details, take a look at
        "When do covariates matter?" by Gelbach (2016, JoLe). You can find
        an ungated version of the paper on SSRN under the following link:
        https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1425737 .

        Weighted fits are supported only with frequency weights
        (`weights_type="fweights"`) and only with `only_coef=True`; analytic
        weights raise a `NotImplementedError`.

        Parameters
        ----------
        param : str, optional
            Deprecated alias of `decomp_var`; passing it emits a
            `PyfixestDeprecationWarning`. Use `decomp_var` instead.
        x1_vars : list[str] or str, optional
            Regressors that are included in both the short and the long
            regression, as a list or as a `"+"`-separated string.
        decomp_var : str
            The name of the focal regressor whose effect is to be decomposed into direct
            and indirect components with respect to the rest of the right-hand side.
            Required unless the deprecated `param` is passed.
        type : str, optional
            The type of decomposition method to use. Defaults to `gelbach`, which
            currently is the only supported option.
        cluster : str, optional
            The name of the cluster variable for the bootstrap. If `None`, uses the
            cluster variable from the model fit. Only one-way clustering is
            supported; a fit with multiway clustering raises ``ValueError`` unless
            a single cluster variable is passed here. Defaults to `None`.
        combine_covariates : dict[str, list[str] | re.Pattern], optional
            A dictionary that maps group names to the regressors combined into
            that group, given as a list of names or as a compiled regular
            expression. See the examples. Defaults to `None`.
        reps : int, optional
            The number of bootstrap iterations to run. Defaults to 1000.
        seed : int, optional
            An integer to set the random seed. Defaults to `None`.
        nthreads : int, optional
            The number of threads to use for the bootstrap. Defaults to `None`,
            which uses all available cores.
        agg_first : bool, optional
            If `True`, use the aggregate-first solver from Gelbach (2016).
            Defaults to `True` when `combine_covariates` is provided and
            `False` otherwise. Recommended when combining many regressors.
        only_coef : bool, optional
            If `True`, skip bootstrap inference and return point estimates
            only. Defaults to `False`.
        digits : int, optional
            Currently has no effect; results are not rounded. Defaults to 4.

        Returns
        -------
        GelbachDecomposition
            A `GelbachDecomposition` object with the decomposition results.
            Use `tidy()` and `etable()` to access the decomposition results.

        Examples
        --------
        ```{python}
        import re
        import pyfixest as pf
        from pyfixest.utils.dgps import gelbach_data

        data = gelbach_data(nobs=200)
        fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

        gb = fit.decompose(decomp_var="x1", reps=10, nthreads=1, seed=1)
        gb.tidy()
        ```

        Keep `x21` in both the short and the long model:

        ```{python}
        gb = fit.decompose(decomp_var="x1", x1_vars=["x21"], reps=10, nthreads=1, seed=1)
        gb.tidy()
        ```

        Combine regressors into groups, and skip inference:

        ```{python}
        gb = fit.decompose(
            decomp_var="x1",
            combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]},
            only_coef=True,
        )
        gb.etable(type="df")
        ```

        Groups can also be given as regular expressions:

        ```{python}
        gb = fit.decompose(
            decomp_var="x1",
            combine_covariates={"g1": re.compile("x2[1-2]"), "g2": re.compile("x23")},
            reps=10,
            nthreads=1,
            seed=1,
        )
        gb.tidy()
        ```

        Notes
        -----
        Requires `lean=False` on all fits, and `store_data=True` when the fit
        has fixed effects or clustering (including a `cluster` passed here);
        see [data retention](/reference-guide/model-retention.qmd). When
        `combine_covariates` lists only a subset of mediators, unlisted
        mediators are grouped under `"Other"`. The small bootstrap counts above
        are for illustration only; use more replications in applied work.

        See Also
        --------
        [GelbachDecomposition](/reference/estimation.post_estimation.decomposition.GelbachDecomposition.qmd).
        """
        self._require_capability(capability="decomposition", method="decompose")

        has_param = param is not None
        has_decomp = decomp_var is not None

        if not has_param and not has_decomp:
            raise ValueError(
                "Either 'param' or 'decomp_var' must be provided. "
                "Pass decomp_var with a name from fit.coef().index."
            )

        if has_param and has_decomp:
            raise ValueError(
                "The 'param' and 'decomp_var' arguments cannot be provided at the same time. "
                "Pass only decomp_var."
            )

        if has_param:
            warnings.warn(
                "The 'param' argument is deprecated. Please use 'decomp_var' instead.",
                PyfixestDeprecationWarning,
                stacklevel=_find_stack_level(),
            )
            decomp_var = param

        if x1_vars is not None:
            if isinstance(x1_vars, str):
                x1_vars = [x.strip() for x in x1_vars.split("+")]
            else:
                x1_vars = list(x1_vars)

        _decompose_arg_check(
            type=type,
            has_weights=self.options.has_weights,
            weights_type=self.options.weights_type,
            is_iv=self.model.is_iv,
            method=self.model.method,
            only_coef=only_coef,
        )

        require_retained(self, "decompose", "within_data", "observation_weights")
        if (
            self.model.has_fixef
            or cluster is not None
            or self.variance_covariance.spec.is_clustered
        ):
            require_retained(self, "decompose", "_data")

        nthreads_int = -1 if nthreads is None else nthreads

        rng = (
            np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        )

        if agg_first is None:
            agg_first = combine_covariates is not None

        cluster_df: pd.Series | None = None
        if cluster is not None:
            cluster_df = self._data[cluster]
        elif self.variance_covariance.spec.is_clustered:
            clustervar = self.variance_covariance.spec.clustervar
            if len(clustervar) > 1:
                raise ValueError(
                    "Multiway clustering is currently not supported with the Gelbach "
                    "decomposition bootstrap. Pass a single cluster variable via "
                    "`cluster` instead."
                )
            cluster_df = self._data[clustervar[0]]

        Y, X, xnames = self._model_matrix_one_hot(output="sparse")

        if combine_covariates is not None:
            for key, value in combine_covariates.items():
                if isinstance(value, re.Pattern):
                    matched = [x for x in xnames if value.search(x)]
                    if len(matched) == 0:
                        raise ValueError(
                            f"No regressors match combine_covariates pattern {value.pattern!r}. "
                            "Check the pattern against fit.coef().index."
                        )
                    combine_covariates[key] = matched

        med = GelbachDecomposition(
            decomp_var=cast(str, decomp_var),
            x1_vars=x1_vars,
            coefnames=xnames,
            depvarname=self.model.depvar,
            cluster_df=cluster_df,
            nthreads=nthreads_int,
            combine_covariates=combine_covariates,
            agg_first=agg_first,
            only_coef=only_coef,
            atol=1e-12,
            btol=1e-12,
        )

        med.fit(
            X=X,
            Y=Y,
            weights=(
                np.ones((self.sample_info.n_rows, 1))
                if self.observation_weights.values is None
                else self.observation_weights.values[:, None]
            ),
            store=True,
        )

        if not only_coef:
            med.bootstrap(rng=rng, B=reps)

        self.GelbachDecompositionResults = med

        return med

    def summary(self, **kwargs):
        """Print a model summary.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.summary()` with this fit as
            `models`.

        Returns
        -------
        None
            Prints the summary to standard output.

        See Also
        --------
        [pf.summary()](/reference/report.summary.qmd).
        """
        from pyfixest.report import summary

        return summary(models=self, **kwargs)

    def etable(self, **kwargs):
        """Create a regression table.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.etable()` with this fit as
            `models`.

        Returns
        -------
        pandas.DataFrame, GT, Document, str, or None
            Output selected by `type`: Great Tables object, `DataFrame`,
            document, or text (Markdown prints and returns `None`). See
            [pf.etable()](/reference/report.etable.qmd) for output formats and
            options.

        See Also
        --------
        [pf.etable()](/reference/report.etable.qmd).
        """
        from pyfixest.report import etable

        return etable(models=self, **kwargs)

    def coefplot(self, **kwargs):
        """Plot model coefficients.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.coefplot()` with this fit as
            `models`.

        Returns
        -------
        matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
            Plot object from the selected backend. See
            [pf.coefplot()](/reference/report.coefplot.qmd) for options and
            saving examples.

        See Also
        --------
        [pf.coefplot()](/reference/report.coefplot.qmd).
        """
        from pyfixest.report import coefplot

        return coefplot(models=self, **kwargs)

    def iplot(self, **kwargs):
        """Plot coefficients generated by `i()` terms.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.iplot()` with this fit as
            `models`.

        Returns
        -------
        matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
            Plot object from the selected backend. See
            [pf.iplot()](/reference/report.iplot.qmd) for options and saving
            examples.

        See Also
        --------
        [pf.iplot()](/reference/report.iplot.qmd).
        """
        from pyfixest.report import iplot

        return iplot(models=self, **kwargs)

    def fixef(self, atol: float = 1e-06, btol: float = 1e-06) -> pd.DataFrame:
        """Recover fixed-effect estimates for a fitted model.

        Stores the result on `fit.fixef_estimates` (`FixedEffectEstimates`),
        including the per-effect coefficient tables, the dummy-coded solution
        `alpha`, and the per-observation contribution `sumFE`.

        For GLM and Poisson fits, fixed-effect estimates are on the link scale.

        Parameters
        ----------
        atol : float, default 1e-6
            Stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
        btol : float, default 1e-6
            Second stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html

        Returns
        -------
        pd.DataFrame
            A tidy `DataFrame` with columns `variable`, `code`, `level`, and
            `coefficient` containing the fixed-effect estimates.

        Raises
        ------
        ValueError
            If the model has no fixed effects.
        NotImplementedError
            For models that do not support fixed-effect recovery (IV, varying
            slopes, quantile regression, and DID2S).
        NonConvergenceError
            If LSQR reaches its iteration limit or stops on an ill-conditioned
            system before meeting `atol` and `btol`.

        Examples
        --------
        ```{python}
        import pyfixest as pf

        fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data())
        fixed_effects = fit.fixef()
        fixed_effects.head()
        ```

        Notes
        -----
        Requires absorbed fixed effects and the retained model matrix
        (`store_data=True, lean=False`). IV, varying-slope, quantile, and
        DID2S fits do not support recovery. With two or more fixed effects,
        the solver sets the smallest observed level of the second and each
        later fixed effect to zero; individual level estimates depend on this
        normalization, while their per-row sum `sumFE` does not. See
        [FixedEffectEstimates](/reference/estimation.state.FixedEffectEstimates.qmd).
        """
        if not self.model.has_fixef:
            raise ValueError(
                "The regression model does not have fixed effects. Call fixef() on "
                "a fit with a fixed-effect term, such as 'y ~ x | group'."
            )

        self._require_capability(capability="fixed_effect_recovery", method="fixef")

        require_retained(self, "fixef", "model_matrix")

        fe_spec = self.model_matrix.model_spec[_ModelMatrixKey.fixed_effects]

        # flatten() copies: the weighting below scales uhat in place and must
        # not touch the fitted values the GLM hook may return.
        uhat = self._fixef_dependent().flatten()
        if not self._X_is_empty:
            # model_matrix keeps the columns the collinearity check dropped;
            # _coefnames names the estimated ones.
            X = self.model_matrix.independent[self._coefnames].to_numpy()
            uhat = uhat - X @ self._beta_hat
        # Recover from retained codes, omitting the first observed level of
        # the second and subsequent FEs under treatment normalization.
        # has_fixef guarantees that the retained matrix contains FE codes.
        fixed_effect_codes = cast(pd.DataFrame, self.model_matrix.fixed_effects)
        dummies = build_fixed_effect_dummies(
            codes=fixed_effect_codes, formulaic_columns=fe_spec.column_names
        )
        D = dummies.matrix
        D_w = D
        observation_weights = self.observation_weights.values
        if observation_weights is not None:
            weights_sqrt = np.sqrt(observation_weights)
            uhat *= weights_sqrt
            D_w = diags(weights_sqrt, 0).dot(D)

        alpha = solve_lsqr(
            A=D_w, b=uhat, atol=atol, btol=btol, task="Fixed-effect recovery"
        )

        self.fixef_estimates = FixedEffectEstimates(
            fixed_effects=build_fixed_effects(
                alpha=alpha,
                dummies=dummies,
                transform_state=fe_spec.transform_state,
            ),
            alpha=alpha,
            sumFE=D.dot(alpha),
        )

        return fixed_effects_to_frame(self.fixef_estimates.fixed_effects)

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
        """Compute fitted values or out-of-sample predictions.

        Without `newdata`, returns fitted values in estimation-sample order.
        With `newdata`, aligns with its row order and returns `NaN` for rows
        with missing regressor or fixed-effect values or unseen levels. For
        GLMs and Poisson fits, see
        [Feglm.predict()](/reference/estimation.models.feglm_.Feglm.predict.qmd).

        Parameters
        ----------
        newdata : DataFrameType, optional
            A Narwhals-compatible DataFrame (pandas, polars, etc.). Defaults
            to `None` (fitted values on the estimation sample).
        atol : float, default 1e-6
            Stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
        btol : float, default 1e-6
            Second stopping tolerance for `scipy.sparse.linalg.lsqr()`.
            See https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
        type : str, optional
            Prediction scale: `"link"` (default) or `"response"`. Both are
            identical for linear and quantile models; for GLMs, see
            [Feglm.predict()](/reference/estimation.models.feglm_.Feglm.predict.qmd).
        se_fit : bool, optional
            If `True`, return prediction standard errors instead of point
            predictions. Requires unweighted OLS without fixed effects
            (unsupported for fixed effects, weighted fits, GLMs, and quantile
            regression). Defaults to `False`.
        interval : str, optional
            `"prediction"` or `None` (default). Prediction intervals require
            unweighted OLS without fixed effects (unsupported for fixed
            effects, weighted fits, GLMs, and quantile regression).
        alpha : float, optional
            Significance level for prediction intervals (default `0.05`). Only
            used when `interval="prediction"`.

        Returns
        -------
        np.ndarray | pd.DataFrame
            With `interval="prediction"`, a `DataFrame` with columns `fit`,
            `se_fit`, `ci_low`, and `ci_high`. Otherwise a flat array of
            predictions (or prediction standard errors when `se_fit=True`).

        Examples
        --------
        Fitted values on the estimation sample:

        ```{python}
        import pyfixest as pf

        data = pf.get_data()
        fit = pf.feols("Y ~ X1 + X2 | f1", data)
        fit.predict()[:5]
        ```

        Pass `newdata` to predict out of sample (unseen fixed-effect levels
        return `NaN`):

        ```{python}
        fit.predict(newdata=data.head())
        ```

        Notes
        -----
        IV, varying-slope, and DID2S fits do not support prediction. Retention
        options limit which predictions remain available; see
        [data retention](/reference-guide/model-retention.qmd).
        """
        self._require_capability(capability="prediction", method="predict")

        if interval == "prediction" or se_fit:
            self._require_capability(
                capability="prediction_inference",
                method="predict",
                remedy=(
                    "For point predictions, call predict() with se_fit=False and interval=None. "
                    "See https://pyfixest.org/reference/estimation.models.feols_.Feols.predict.html"
                ),
            )
            if self.model.has_fixef:
                raise NotImplementedError(
                    "Prediction errors are currently not supported for models with fixed effects. "
                    "For point predictions, call predict() with se_fit=False and interval=None."
                )

            if self.options.has_weights:
                raise NotImplementedError(
                    "Prediction errors are currently not supported for models with weights. "
                    "For point predictions, call predict() with se_fit=False and interval=None."
                )

        _validate_literal_argument(type, PredictionType, name="type")
        if interval is not None:
            _validate_literal_argument(
                interval, PredictionErrorOptions, name="interval"
            )

        if newdata is None:
            # note: no need to worry about fixed effects, as not supported with
            # prediction errors; will throw error later;
            X = self._prediction_design()
            y_hat = getattr(self.fitted_values, type)
            n_observations = self.sample_info.n_rows
        else:
            newdata = _narwhals_to_pandas(newdata, argument="newdata").reset_index(
                drop=True
            )
            n_observations = newdata.shape[0]
            context = FORMULAIC_TRANSFORMS | {**self.options.context}
            # Use na_action="drop" on each sub-spec separately because dependent variable
            # may not be available in newdata, then intersect indices so a NaN in *any* variable
            # (covariate or FE) marks the whole row as NaN in the output.
            model_spec = self.model.model_spec
            assert model_spec is not None, (
                "predict() runs after the model matrix is built"
            )
            rhs_spec = model_spec[_ModelMatrixKey.main].rhs
            X_mm, unseen = materialize_model_spec_with_unseen_mask(
                rhs_spec, newdata, context
            )
            valid_idx = X_mm.index.to_numpy()
            # rows with a categorical level unseen during fitting (in C()/i()) would
            # be silently encoded as the reference level -> drop them to NaN instead,
            # matching how unseen fixed-effect levels are handled below.
            valid_idx = valid_idx[~unseen[valid_idx]]
            if self.model.has_fixef:
                fe_spec = model_spec[_ModelMatrixKey.fixed_effects]
                # na_action="ignore" keeps unseen-level rows as NaN codes
                try:
                    fe_mm = fe_spec.get_model_matrix(
                        newdata,
                        context=context,
                        na_action="ignore",
                    )
                except FactorEvaluationError as exc:
                    raise exc.__class__(
                        f"{exc} While predicting from {self.model.model_name!r}, "
                        "include the fixed-effect columns used during fitting in newdata."
                    ) from (exc.__cause__ or exc)
                valid_fixed_effects = fe_mm.notna().all(axis="columns").to_numpy()
                valid_idx = valid_idx[valid_fixed_effects[valid_idx]]
                if not hasattr(self, "fixef_estimates"):
                    require_retained(self, "predict", "_data")
                    self.fixef(atol, btol)
                fe_hat = sum_fixed_effects(
                    codes=fe_mm.loc[valid_idx],
                    fixed_effects=self.fixef_estimates.fixed_effects,
                )

            X_coef = X_mm.loc[valid_idx, self._coefnames].to_numpy()
            y_hat = np.full(n_observations, np.nan)
            y_hat[valid_idx] = X_coef @ self._beta_hat
            if self.model.has_fixef:
                y_hat[valid_idx] += fe_hat
            # Pad X to full size; NaN rows yield NaN SE/CI via einsum propagation.
            X = np.full((n_observations, X_coef.shape[1]), np.nan)
            X[valid_idx] = X_coef
            if self.options.offset is not None:
                try:
                    offset_mm = model_spec[_ModelMatrixKey.offset].get_model_matrix(
                        newdata,
                        context=context,
                        na_action="drop",
                        output="pandas",
                    )
                except FactorEvaluationError as exc:
                    raise exc.__class__(
                        f"{exc} predict() could not evaluate offset={self.options.offset!r}. "
                        "Include the columns needed to calculate this offset in newdata."
                    ) from (exc.__cause__ or exc)
                if not offset_mm.index.equals(newdata.index):
                    raise ValueError(
                        f"Offset expression '{self.options.offset}' evaluates to missing "
                        f"values for {len(newdata) - len(offset_mm)} of {len(newdata)} "
                        "rows in `newdata`."
                    )

                y_hat += offset_mm.iloc[:, 0].to_numpy()

        if se_fit or interval == "prediction":
            prediction_df = _compute_prediction_error(
                model=self,
                nobs=n_observations,
                yhat=y_hat,
                X=X,
                alpha=alpha,
            )
            if interval == "prediction":
                return prediction_df
            else:
                return prediction_df["se_fit"].to_numpy()
        else:
            return y_hat

    def ritest(
        self,
        resampvar: str,
        cluster: str | None = None,
        reps: int = 100,
        type: str = "randomization-c",
        rng: np.random.Generator | None = None,
        choose_algorithm: str = "auto",
        store_ritest_statistics: bool = False,
        level: float = 0.95,
    ) -> pd.Series:
        """Run a randomization inference test for one coefficient.

        Supported for unweighted `feols()` fits (without IV, varying slopes,
        or DiD wrappers) and unweighted `fepois()` fits; unsupported or
        weighted fits raise `NotImplementedError`.

        Each draw permutes the observed values of `resampvar` across
        observations, or across clusters when `cluster` is given, keeping the
        number of treated units fixed.

        Parameters
        ----------
        resampvar : str
            Variable to resample, optionally with a null hypothesis: `"X1"`
            tests `X1 = 0`, `"X1=0.5"` tests `X1 = 0.5` (two-sided), and
            `"X1>0"` or `"X1<0"` run one-sided tests.
        cluster : str, optional
            Cluster variable for cluster random assignment. When provided,
            `resampvar` must be constant within each cluster and its
            cluster-level values are permuted across clusters. Defaults to
            `None`.
        reps : int, optional
            Number of randomization draws. Defaults to 100.
        type : str, optional
            Test statistic: `"randomization-c"` (default, faster) or
            `"randomization-t"` (studentized, recommended by Wu and Ding,
            JASA 2021).
        rng : np.random.Generator, optional
            Random number generator. Defaults to `None`.
        choose_algorithm : str, optional
            Computation path: `"auto"` (default), `"fast"`, or `"slow"`.
            `"auto"` uses the fast path when `numba` is installed
            (`pip install pyfixest[numba]`) and the slow path otherwise;
            `"fast"` without `numba` raises `ImportError`. `"randomization-t"`,
            `fepois()` fits, and formulas where other terms or the dependent
            variable reference `resampvar` always use the slow path.
        store_ritest_statistics : bool, optional
            If `True`, store the permutation draws, centered sample statistic,
            and p-value on `fit.ritest_statistics` (`RitestStatistics`) for
            plotting with `plot_ritest()`. Defaults to `False`.
        level : float, optional
            Confidence level for the confidence interval around the
            randomization inference p-value. Defaults to `0.95`.

        Returns
        -------
        pd.Series
            Null hypothesis (`H0`), test type, estimated coefficient on
            `resampvar`, randomization p-value, its standard error and
            confidence interval, and `Cluster` if `cluster` was given.

        Examples
        --------
        ```{python}
        import numpy as np
        import pyfixest as pf

        data = pf.get_data()
        fit = pf.feols("Y ~ X1 + X2", data=data)

        fit.ritest("X1", reps=99, rng=np.random.default_rng(1))
        ```

        Use randomization-t instead of randomization-c:

        ```{python}
        fit.ritest("X1", reps=99, type="randomization-t", rng=np.random.default_rng(1))
        ```

        Store the statistics for `plot_ritest()`:

        ```{python}
        fit.ritest(
            "X1", reps=99, store_ritest_statistics=True, rng=np.random.default_rng(1)
        )
        fit.ritest_statistics.pvalue
        ```

        Notes
        -----
        Requires the retained estimation sample (`store_data=True, lean=False`).
        Leaves the fit's stored inference unchanged; with
        `store_ritest_statistics=True`, also saves draws on
        `fit.ritest_statistics` for `plot_ritest()`.

        See Also
        --------
        [fit.plot_ritest()](/reference/estimation.models.feols_.Feols.plot_ritest.qmd).
        """
        from pyfixest.estimation.post_estimation.ritest import (
            _HAS_NUMBA,
            _decode_resampvar,
            _get_ritest_pvalue,
            _get_ritest_stats_fast,
            _get_ritest_stats_slow,
        )

        if not isinstance(resampvar, str):
            raise TypeError(
                f"ritest() needs a coefficient name or hypothesis in resampvar; "
                f"got {resampvar.__class__.__name__}. Use a string such as 'x=0'."
            )
        resampvar = resampvar.replace(" ", "")
        resampvar_, h0_value, hypothesis, test_type = _decode_resampvar(resampvar)

        self._require_capability(capability="randomization_inference", method="ritest")

        if resampvar_ not in self._coefnames:
            raise ValueError(
                f"ritest() resampvar={resampvar_!r} is absent from the fitted "
                "coefficients. Choose a name from fit.coef().index."
            )

        if self.options.has_weights:
            raise NotImplementedError(
                "ritest() does not support observation weights, and this fitted "
                "model was estimated with them. Refit without `weights`."
            )

        require_retained(self, "ritest", "_data")

        if cluster is not None and cluster not in self._data:
            raise ValueError(
                f"ritest() cluster={cluster!r} is absent from the model's estimation sample. "
                "Pass the name of the column that identifies assignment clusters."
            )

        clustervar_arr = (
            self._data[cluster].to_numpy().reshape(-1, 1) if cluster else None
        )

        if clustervar_arr is not None and np.any(np.isnan(clustervar_arr)):
            count = int(np.isnan(clustervar_arr).sum())
            raise ValueError(
                f"The cluster variable {cluster!r} contains {count} missing values. "
                "Supply an assignment cluster for each estimation row before running ritest()."
            )

        if (
            cluster is not None
            and self._data.groupby(cluster)[resampvar_].nunique().gt(1).any()
        ):
            raise ValueError(
                f"`{resampvar_}` varies within clusters of `{cluster}`. Cluster "
                "random assignment requires a treatment that is constant within "
                "each cluster."
            )

        if type not in ["randomization-t", "randomization-c"]:
            raise ValueError(
                f"ritest() type must be 'randomization-t' or 'randomization-c'; got {type!r}."
            )

        if isinstance(reps, bool) or not isinstance(reps, int):
            raise TypeError(f"ritest() reps must be an integer; got {reps!r}.")
        if reps < 1:
            raise ValueError(f"ritest() reps must be a positive integer; got {reps!r}.")

        # An assignment-cluster override belongs to this test. Use a local
        # refit with the fit's SSC instead of replacing its stored inference.
        sample_fit = self
        if cluster is not None and type == "randomization-t":
            ri_vcov = VcovSpec.from_user_input({"CRV1": cluster})
            if ri_vcov != self.variance_covariance.spec:
                sample_fit = refit(
                    self, data=self._data, vcov=ri_vcov, same_sample=True
                )

        rng = np.random.default_rng() if rng is None else rng

        sample_coef = np.array(self.coef().xs(resampvar_))
        sample_stat = sample_coef - h0_value
        if type == "randomization-t":
            # Center the coefficient before studentization, so the null and
            # coefficient share units.
            sample_stat = (sample_coef - h0_value) / np.array(
                sample_fit.se().xs(resampvar_)
            )

        # always run slow algorithm for randomization-t
        choose_algorithm = "slow" if type == "randomization-t" else choose_algorithm

        if choose_algorithm == "auto":
            choose_algorithm = "fast" if _HAS_NUMBA else "slow"

        # The fast solver replaces only the bare treatment column. Formula
        # refits must rebuild interactions, transforms, and a response that
        # depends on the assignment.
        parsed_formula = self.model.parsed_formula
        other_terms = formulaic.formula.SimpleFormula(
            [term for term in parsed_formula.exogenous if term != resampvar_]
        )
        requires_refit = resampvar_ in formula_required_variables(other_terms)
        requires_refit |= resampvar_ in formula_required_variables(
            parsed_formula.dependent
        )
        if requires_refit:
            choose_algorithm = "slow"

        if choose_algorithm == "slow" or not self._closed_form_ols:
            # Wu and Ding (JASA, 2021): permuted statistics must use the
            # fitted covariance and SSC, just like the observed statistic.
            vcov_input = (
                self.variance_covariance.spec
                if cluster is None
                else VcovSpec.from_user_input({"CRV1": cluster})
            )

            if type == "randomization-c":
                vcov_input = VcovSpec.from_user_input("iid")

            ri_stats = _get_ritest_stats_slow(
                data=self._data,
                resampvar=resampvar_,
                clustervar_arr=clustervar_arr,
                reps=reps,
                type=type,
                rng=rng,
                fit_fn=partial(
                    refit,
                    self,
                    vcov=vcov_input,
                    # permutations change the treatment, not the rows
                    same_sample=True,
                ),
            )

        else:
            weights = (
                np.ones(self.sample_info.n_rows)
                if self.observation_weights.values is None
                else self.observation_weights.values
            )
            # encoded fixed effects also cover interactions and expressions
            fval_df = self.model_matrix.fixed_effects
            D = self._data[resampvar_].to_numpy()

            ri_stats = _get_ritest_stats_fast(
                Y=self.within_data.response,
                X=self.within_data.design,
                D=D,
                coefnames=self._coefnames,
                resampvar=resampvar_,
                clustervar_arr=clustervar_arr,
                reps=reps,
                rng=rng,
                fval_df=fval_df,
                weights=weights,
            )

        ri_pvalue, se_pvalue, ci_pvalue = _get_ritest_pvalue(
            sample_stat=sample_stat,
            ri_stats=ri_stats[1:],
            method=test_type,
            level=level,
        )

        if store_ritest_statistics:
            self.ritest_statistics = RitestStatistics(
                statistics=ri_stats,
                sample_stat=float(sample_stat),
                pvalue=float(ri_pvalue),
            )

        res = pd.Series(
            {
                "H0": hypothesis,
                "ri-type": type,
                "Estimate": sample_coef,
                "Pr(>|t|)": ri_pvalue,
                "Std. Error (Pr(>|t|))": se_pvalue,
            }
        )

        alpha = 1 - level
        ci_lower_name = str(f"{alpha / 2 * 100:.1f}% (Pr(>|t|))")
        ci_upper_name = str(f"{(1 - alpha / 2) * 100:.1f}% (Pr(>|t|))")
        res[ci_lower_name] = ci_pvalue[0]
        res[ci_upper_name] = ci_pvalue[1]

        if cluster is not None:
            res["Cluster"] = cluster

        return res

    def plot_ritest(self, plot_backend="lets_plot"):
        """Plot the distribution of stored randomization inference statistics.

        Parameters
        ----------
        plot_backend : str, optional
            Plotting backend: `"lets_plot"` (default) or `"matplotlib"`.

        Returns
        -------
        None
            Displays the density plot directly and returns `None`.

        Examples
        --------
        ```{python}
        import numpy as np
        import pyfixest as pf

        fit = pf.feols("Y ~ X1 + X2", pf.get_data(N=100))
        fit.ritest("X1", reps=99, rng=np.random.default_rng(1),
                   store_ritest_statistics=True)
        fit.plot_ritest(plot_backend="matplotlib")
        ```

        Notes
        -----
        Call `ritest(..., store_ritest_statistics=True)` first; otherwise this
        method raises `ValueError`.

        See Also
        --------
        [fit.ritest()](/reference/estimation.models.feols_.Feols.ritest.qmd).
        """
        from pyfixest.estimation.post_estimation.ritest import _plot_ritest_pvalue

        if not hasattr(self, "ritest_statistics"):
            raise ValueError(
                """
                            The randomization inference statistics have not been stored
                            in the model object. Please set `store_ritest_statistics=True`
                            when calling `ritest()`
                            """
            )

        stored = self.ritest_statistics

        return _plot_ritest_pvalue(
            ri_stats=stored.statistics,
            sample_stat=stored.sample_stat,
            plot_backend=plot_backend,
        )

    def update(
        self, X_new: np.ndarray, y_new: np.ndarray, inplace: bool = False
    ) -> np.ndarray:
        """Update coefficients for new observations using Sherman-Morrison formula.

        Parameters
        ----------
        X_new : np.ndarray
            Regressor values for new observations, in the fitted design matrix's
            column order.
        y_new : np.ndarray
            Dependent-variable values for new observations.
        inplace : bool, optional
            Must be `False`. In-place updates are unsupported because appending
            design rows cannot reconstruct the complete fitted-model state.

        Returns
        -------
        np.ndarray
            Updated coefficients.

        Notes
        -----
        Updates the coefficients in closed form via the Sherman-Morrison
        identity without mutating the fitted model. Columns of `X_new` must
        follow `fit.coef().index` order and include the intercept column. Only
        unweighted OLS fits without fixed effects are supported, and the fit
        must retain its demeaned data (`lean=False`).

        Examples
        --------
        Fit on all but the last observation, then add it:

        ```{python}
        import numpy as np
        import pyfixest as pf

        data = pf.get_data().dropna()
        fit = pf.feols("Y ~ X1 + X2", data.iloc[:-1])

        last = data.iloc[[-1]]
        X_new = np.column_stack(
            [np.ones(1), last["X1"].to_numpy(), last["X2"].to_numpy()]
        )
        y_new = last["Y"].to_numpy()

        fit.update(X_new, y_new)
        ```
        """
        if self.model.has_fixef:
            raise NotImplementedError(
                "The update() method is currently not supported for models with fixed effects. "
                "Refit the original formula on the combined data."
            )
        self._require_capability(capability="sherman_morrison_update", method="update")
        if self.options.has_weights:
            raise NotImplementedError(
                "The update() method is currently not supported for models with weights. "
                "Refit the original formula with weights on the combined data."
            )
        if inplace:
            raise NotImplementedError(
                "update(..., inplace=True) is not supported because appending design "
                "rows cannot safely update the complete fitted-result state; use the "
                "returned coefficients instead."
            )
        require_retained(self, "update", "within_data")
        if not np.all(X_new[:, 0] == 1):
            X_new = np.column_stack((np.ones(len(X_new)), X_new))
        X_n_plus_1 = np.vstack((self.within_data.design, X_new))
        epsi_n_plus_1 = y_new - X_new @ self._beta_hat
        gamma_n_plus_1 = np.linalg.inv(X_n_plus_1.T @ X_n_plus_1) @ X_new.T
        beta_n_plus_1 = self._beta_hat + gamma_n_plus_1 @ epsi_n_plus_1
        return beta_n_plus_1
