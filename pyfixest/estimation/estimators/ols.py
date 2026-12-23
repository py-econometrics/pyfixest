"""OLS as one function from a model spec to its fitted model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from within import Effect

from pyfixest.core.demean import Preconditioner
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.model_spec import i_columns
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import DemeanCache
from pyfixest.estimation.internals.families import T_DIST, InferenceDist
from pyfixest.estimation.internals.fit_ import fit_ols
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    linear_fit_statistics,
)
from pyfixest.estimation.internals.inference import (
    ClosedFormCRV3,
    InferenceUpdate,
    RefitCRV3,
    ResidualVariance,
    SandwichVcovInputs,
    compute_variance_covariance,
    degrees_of_freedom_counts,
    derive_inference,
    fixed_effects_with_intercepts,
    vcov_columns,
)
from pyfixest.estimation.internals.literals import EstimationMethod
from pyfixest.estimation.internals.model_checks import (
    check_varying_slopes_support,
    check_vcov_support,
    raise_empty_sample,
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
    SampleSplit,
    SandwichComponents,
    VcovSpec,
    WithinLinearData,
)
from pyfixest.estimation.models.feols_ import (
    Feols,
    _fixed_effect_counts,
    _fixed_effect_names,
)
from pyfixest.estimation.refit import refit_model

if TYPE_CHECKING:
    from pyfixest.estimation.plan_ import ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationComponents:
    """What every fitted model holds, except its inference.

    Each estimator extends this class with the components it adds, and its
    model class assigns them after `Feols._init_components()`.

    Attributes
    ----------
    data : pd.DataFrame
        The estimation sample, with every column of the input data.
    preconditioner : Preconditioner or None
        The one the fixed effects were demeaned with, see `Feols.preconditioner`.
    coefficients : NDArray[np.float64]
        Estimated coefficients, in the order of `collinearity.coefnames`.
    """

    model: ModelDescription
    options: EstimationOptions
    capabilities: Capabilities
    data: pd.DataFrame
    demean_cache: DemeanCache
    preconditioner: Preconditioner | None
    model_matrix: ModelMatrix
    sample_info: EstimationSample
    observation_weights: ObservationWeights
    fixef_counts: FixedEffectCounts
    collinearity: CollinearityCheck
    coefficients: NDArray[np.float64]
    fitted_values: FittedValues
    fitstat: FitStatistics


@dataclass(frozen=True, slots=True, kw_only=True)
class OlsComponents(EstimationComponents):
    """The components of an OLS fit.

    Attributes
    ----------
    within_data : WithinLinearData
        Demeaned data in the units of the data.
    residuals : NDArray[np.float64]
        Residuals in the units of the dependent variable.
    sandwich : SandwichComponents or None
        `None` without regressors; the fitted model then has no `sandwich`.
    """

    within_data: WithinLinearData
    residuals: NDArray[np.float64]
    sandwich: SandwichComponents | None = None


def estimate_ols(
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix] | None,
    demean_cache: DemeanCache,
    vcov: VcovSpec,
) -> tuple[Feols, ...]:
    """Fit the OLS model of `spec`; see `EstimatorCallable` for the arguments.

    Without regressors, the call demeans the dependent variable: the residuals
    are the demeaned values, and the fit has no inference.
    """
    formula, options = spec.formula, spec.options
    model_name = name_model(formula, sample_split=spec.sample_split)
    if formula.has_varying_slopes:
        check_varying_slopes_support(options.demeaner)

    # Estimation sample
    model_matrix = single_model_matrix(model_matrices, model_name=model_name)
    model = describe_model(
        spec, model_matrix, model_name=model_name, method="feols", inference_dist=T_DIST
    )
    capabilities = restrict_capabilities(
        Feols._declared_capabilities, formula=formula, options=options
    )
    dependent, design = model_matrix.dependent, model_matrix.independent
    has_regressors = design.shape[1] > 0
    if has_regressors:
        check_vcov_support(
            vcov,
            model=model,
            options=options,
            capabilities=capabilities,
            model_class=Feols,
        )
    data = estimation_data(spec, model_matrix, copy=options.copy_data)
    observation_weights = collect_observation_weights(model_matrix, options=options)
    weights = observation_weights.values
    sample_info = describe_sample(model_matrix, observation_weights=observation_weights)
    fixef_counts = _fixed_effect_counts(model_matrix)

    # Demeaning
    dependent_keys = model_matrix.column_keys("dependent")
    design_keys = model_matrix.column_keys("independent")
    response_within, design_within, _ = demean_cache.demean_yx(
        dependent.to_numpy(dtype=np.float64),
        design.to_numpy(dtype=np.float64),
        y_keys=dependent_keys,
        x_keys=design_keys,
        fe=fixed_effects_for_demeaning(model_matrix, formula=formula),
        weights=weights,
        na_index=sample_info.dropped_row_index,
        demeaner=options.demeaner,
    )

    sandwich = None
    fitstat = FitStatistics()
    if has_regressors:
        # Rank check on the unweighted demeaned regressors
        design_within, collinearity = drop_multicollinear_variables(
            design_within,
            design.columns.tolist(),
            options.collin_tol,
        )

        # Least squares
        fit = fit_ols(
            X=design_within,
            Y=response_within,
            weights=weights,
            solver=options.solver,
        )
        coefficients, residuals, sandwich = fit.beta, fit.residuals, fit.sandwich

        # Fit statistics
        fitstat = linear_fit_statistics(
            Y=dependent.to_numpy(),
            Y_within=response_within,
            residuals=residuals,
            weights=weights,
            N=sample_info.n_obs,
            k=design_within.shape[1],
            k_fe=fixef_counts.fixef_dof,
            has_intercept=not options.drop_intercept,
            has_fixef=model.has_fixef,
        )
    else:
        collinearity = CollinearityCheck(dropped_coef_names=(), mask=(), coefnames=())
        coefficients, residuals = np.empty(0), response_within.flatten()

    within_data = WithinLinearData(response=response_within, design=design_within)
    # The dependent variable minus the residual carries the fixed-effect
    # contribution, which `design @ coefficients` alone would omit.
    fitted = dependent.to_numpy().flatten() - residuals

    # Inference
    inference: InferenceUpdate | None = None
    if sandwich is not None:
        counts = degrees_of_freedom_counts(
            sample_info=sample_info,
            fixef_counts=fixef_counts,
            n_coefficients=len(coefficients),
        )
        crv3: ClosedFormCRV3 | RefitCRV3 | None = None
        if capabilities.crv3_inference:
            crv3 = (
                RefitCRV3(
                    leave_cluster_out=partial(
                        leave_cluster_out_coefficients,
                        method="feols",
                        formula=formula,
                        options=options,
                        data=data,
                    )
                )
                if model.has_fixef
                else ClosedFormCRV3(response=response_within)
            )
        inference = derive_inference(
            coefficients=coefficients,
            variance_covariance=compute_variance_covariance(
                spec=vcov,
                inputs=SandwichVcovInputs(
                    sandwich=sandwich,
                    coefficients=coefficients,
                    design=design_within,
                    iid=ResidualVariance(residuals=residuals),
                    observation_weights=observation_weights,
                    normal_equation_weights=weights,
                    crv3=crv3,
                    fixef_with_intercepts=fixed_effects_with_intercepts(
                        names=model.fixed_effects,
                        fixef_counts=fixef_counts,
                        fixed_effects=lambda: model_matrix.fixed_effects,
                    ),
                ),
                counts=counts,
                columns=vcov_columns(spec=vcov, data=data),
                ssc_options=options.ssc,
            ),
            counts=counts,
            inference_dist=model.inference_dist,
        )

    components = OlsComponents(
        model=model,
        options=options,
        capabilities=capabilities,
        data=data,
        demean_cache=demean_cache,
        preconditioner=demean_cache.lookup_preconditioner.get(
            sample_info.dropped_row_index
        ),
        model_matrix=model_matrix,
        sample_info=sample_info,
        observation_weights=observation_weights,
        fixef_counts=fixef_counts,
        collinearity=collinearity,
        coefficients=coefficients,
        fitted_values=FittedValues(link=fitted, response=fitted),
        fitstat=fitstat,
        within_data=within_data,
        residuals=residuals,
        sandwich=sandwich,
    )
    return (Feols(components, inference),)


def name_model(formula: Formula, *, sample_split: SampleSplit | None) -> str:
    """Name a model by its formula and its sample split."""
    model_name = formula.render()
    if sample_split is None:
        return model_name
    sample_label = "all" if sample_split.value is None else repr(sample_split.value)
    return f"{model_name} (Sample: {sample_split.var} = {sample_label})"


def single_model_matrix(
    model_matrices: Sequence[ModelMatrix] | None, *, model_name: str
) -> ModelMatrix:
    """Return the matrix of a one-model spec, or raise if it has no rows."""
    if model_matrices is None:
        raise_empty_sample(model_name=model_name, dropped=DroppedRowCounts())
    (model_matrix,) = model_matrices
    if model_matrix.n_rows == 0:
        raise_empty_sample(model_name=model_name, dropped=model_matrix.dropped_by_stage)
    return model_matrix


def describe_model(
    spec: ModelSpec,
    model_matrix: ModelMatrix,
    *,
    model_name: str,
    method: str,
    inference_dist: InferenceDist,
    is_iv: bool = False,
) -> ModelDescription:
    """Describe the model that `spec` and its model matrix define."""
    return ModelDescription(
        parsed_formula=spec.formula,
        method=method,
        is_iv=is_iv,
        model_name=model_name,
        sample_split=spec.sample_split,
        inference_dist=inference_dist,
        depvar=model_matrix.dependent.columns[0],
        fixed_effects=_fixed_effect_names(model_matrix),
        interacted_covariates=i_columns(model_matrix.model_spec),
        model_spec=model_matrix.model_spec,
    )


def restrict_capabilities(
    declared: Capabilities, *, formula: Formula, options: EstimationOptions
) -> Capabilities:
    """Switch off what an estimator cannot do with weights or varying slopes."""
    capabilities = declared
    if options.has_weights:
        capabilities = replace(capabilities, wildboottest=False)
    if formula.has_varying_slopes:
        # These methods rebuild or reuse plain fixed-effect codes.
        capabilities = replace(
            capabilities,
            crv3_inference=False,
            hac_inference=False,
            wildboottest=False,
            decomposition=False,
            prediction=False,
            fixed_effect_recovery=False,
            randomization_inference=False,
        )
    return capabilities


def estimation_data(
    spec: ModelSpec, model_matrix: ModelMatrix, *, copy: bool
) -> pd.DataFrame:
    """Return the rows of the data that the model is estimated on."""
    # reset_index gives each fit an independent frame.
    data = spec.data.reset_index(drop=True)
    if copy:
        data = data.copy()
    # an empty drop still rebuilds the whole frame, so guard it
    if model_matrix.dropped_row_index:
        data = data.drop(index=list(model_matrix.dropped_row_index))
    return data


def collect_observation_weights(
    model_matrix: ModelMatrix, *, options: EstimationOptions
) -> ObservationWeights:
    """Return the observation weights of the estimation sample."""
    weights = model_matrix.weights
    if weights is None:
        return ObservationWeights.unweighted()
    return ObservationWeights.from_values(
        weights.to_numpy().reshape(-1), weights_type=options.weights_type
    )


def describe_sample(
    model_matrix: ModelMatrix, *, observation_weights: ObservationWeights
) -> EstimationSample:
    """Count the rows, the observations, and the dropped rows."""
    n_obs: int | float = model_matrix.n_rows
    # Frequency weights count repeated observations; other fits count rows.
    if (
        observation_weights.weights_type == "fweights"
        and observation_weights.values is not None
    ):
        n_obs = float(observation_weights.values.sum())
    return EstimationSample(
        dropped_row_index=model_matrix.dropped_row_index,
        n_rows=model_matrix.n_rows,
        n_obs=n_obs,
        dropped_by_stage=model_matrix.dropped_by_stage,
    )


def fixed_effects_for_demeaning(
    model_matrix: ModelMatrix, *, formula: Formula
) -> NDArray | list[Effect] | None:
    """Return the fixed effects in the form the demeaner consumes.

    Varying slopes need complete effects; plain codes keep the single-factor
    MAP fallback available.
    """
    if formula.has_varying_slopes:
        return model_matrix.effects
    fixed_effects = model_matrix.fixed_effects
    return None if fixed_effects is None else fixed_effects.to_numpy()


def leave_cluster_out_coefficients(
    keep: NDArray[np.bool_],
    *,
    method: EstimationMethod,
    formula: Formula,
    options: EstimationOptions,
    data: pd.DataFrame,
) -> NDArray[np.float64]:
    """Refit on the rows of the estimation sample that `keep` selects."""
    fit = refit_model(
        method=method,
        formula=formula,
        options=options,
        data=data[keep],
        # inference not needed, iid fastest to compute
        vcov=VcovSpec(vcov_type="iid", vcov_type_detail="iid"),
    )
    return fit.coef().to_numpy()
