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
from pyfixest.estimation.internals.demean_ import (
    DemeanedColumns,
    DemeaningNonConvergenceError,
    PreconditionerCache,
    demean_or_raise,
)
from pyfixest.estimation.internals.families import T_DIST, InferenceDist
from pyfixest.estimation.internals.fit_ import fit_ols
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    linear_fit_statistics,
)
from pyfixest.estimation.internals.inference import (
    compute_inference,
    empty_inference,
    linear_vcov_inputs,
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
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import (
    Feols,
    _fixed_effect_counts,
    _fixed_effect_names,
)
from pyfixest.estimation.refit import refit_model

if TYPE_CHECKING:
    from pyfixest.estimation.formula.batch import ModelMatrixBatch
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
    demeaned: DemeanedColumns | None,
    preconditioner_cache: PreconditionerCache,
    vcov: VcovSpec,
) -> tuple[Feols, ...]:
    """Fit the OLS model of `spec`; see `EstimatorCallable` for the arguments."""
    model_name = name_model(spec.formula, sample_split=spec.sample_split)

    # Estimation sample
    model_matrix = single_model_matrix(model_matrices, model_name=model_name)
    dependent, design = model_matrix.dependent, model_matrix.independent
    has_regressors = design.shape[1] > 0
    model, capabilities = describe_linear_model(
        spec, model_matrix, vcov=vcov if has_regressors else None
    )

    # Demeaned columns
    response_demeaned = look_up_demeaned_values(
        dependent, model_matrix=model_matrix, demeaned=demeaned
    )
    design_demeaned = look_up_demeaned_values(
        design, model_matrix=model_matrix, demeaned=demeaned
    )

    # Rank check on the unweighted demeaned regressors
    collinearity = CollinearityCheck(dropped_coef_names=(), mask=(), coefnames=())
    if has_regressors:
        design_demeaned, collinearity = drop_multicollinear_variables(
            design_demeaned, design.columns.tolist(), spec.options.collin_tol
        )

    fit = estimate_demeaned_ols(
        spec,
        model_matrix=model_matrix,
        model=model,
        capabilities=capabilities,
        within_data=WithinLinearData(
            response=response_demeaned, design=design_demeaned
        ),
        collinearity=collinearity,
        preconditioner=None if demeaned is None else demeaned.preconditioner,
        vcov=vcov,
    )
    return (fit,)


def estimate_demeaned_ols(
    spec: ModelSpec,
    *,
    model_matrix: ModelMatrix,
    model: ModelDescription,
    capabilities: Capabilities,
    within_data: WithinLinearData,
    collinearity: CollinearityCheck,
    preconditioner: Preconditioner | None,
    vcov: VcovSpec,
) -> Feols:
    """Fit an OLS model whose columns are demeaned and checked for collinearity.

    `within_data` holds the demeaned dependent variable and the regressors that
    `collinearity` retains. Without regressors, the residuals are the demeaned
    dependent variable, and the fit has empty inference components.
    """
    formula, options = spec.formula, spec.options
    dependent = model_matrix.dependent
    response_demeaned, design_demeaned = within_data.response, within_data.design

    # Estimation sample
    data = estimation_data(spec, model_matrix)
    observation_weights = collect_observation_weights(model_matrix, options=options)
    weights = observation_weights.values
    sample_info = describe_sample(model_matrix, observation_weights=observation_weights)
    fixef_counts = _fixed_effect_counts(model_matrix)

    sandwich = None
    fitstat = FitStatistics()
    if design_demeaned.shape[1] > 0:
        # Least squares
        fit = fit_ols(
            X=design_demeaned,
            Y=response_demeaned,
            weights=weights,
            solver=options.solver,
        )
        coefficients, residuals, sandwich = fit.beta, fit.residuals, fit.sandwich

        # Fit statistics
        fitstat = linear_fit_statistics(
            Y=dependent.to_numpy(),
            Y_within=response_demeaned,
            residuals=residuals,
            weights=weights,
            N=sample_info.n_obs,
            k=design_demeaned.shape[1],
            k_fe=fixef_counts.fixef_dof,
            has_intercept=not options.drop_intercept,
            has_fixef=model.has_fixef,
        )
    else:
        coefficients, residuals = np.empty(0), response_demeaned.flatten()

    # The dependent variable minus the residual carries the fixed-effect
    # contribution, which `design @ coefficients` alone would omit.
    fitted = dependent.to_numpy().flatten() - residuals

    # Inference
    inference = empty_inference(vcov)
    if sandwich is not None:
        inference = compute_inference(
            vcov,
            inputs=linear_vcov_inputs(
                model=model,
                within_data=within_data,
                coefficients=coefficients,
                residuals=residuals,
                sandwich=sandwich,
                observation_weights=observation_weights,
                leave_cluster_out=partial(
                    leave_cluster_out_coefficients,
                    method=spec.method,
                    formula=formula,
                    options=options,
                    data=data,
                )
                if capabilities.crv3_inference
                else None,
            ),
            columns=vcov_columns(spec=vcov, data=data),
            model=model,
            sample_info=sample_info,
            fixef_counts=fixef_counts,
            fixed_effect_codes=lambda: model_matrix.fixed_effects,
            ssc_options=options.ssc,
        )

    components = OlsComponents(
        model=model,
        options=options,
        capabilities=capabilities,
        data=data,
        preconditioner=preconditioner,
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
    return Feols(components, inference)


def demean_batch(
    batch: ModelMatrixBatch, *, spec: ModelSpec, vcov: VcovSpec
) -> DemeanedColumns | None:
    """Demean the columns of all OLS or IV models of `batch` in one call.

    `spec` belongs to the first model of the batch. Returns `None` if there is
    nothing to demean: without fixed effects, or without rows, which the first
    model then reports.
    """
    formula, options = spec.formula, spec.options
    if not formula.is_fixed_effects:
        return None
    if formula.has_varying_slopes:
        check_varying_slopes_support(options.demeaner)
    # Every model of the batch has these fixed effects and weights.
    model_matrix = batch.model_matrix(batch.model_positions[0])
    fixed_effects = fixed_effects_for_demeaning(model_matrix, formula=formula)
    if fixed_effects is None or model_matrix.n_rows == 0:
        return None
    weights = collect_observation_weights(model_matrix, options=options).values

    # Check `vcov` early, before demeaning.
    if model_matrix.independent.shape[1] > 0:
        describe_linear_model(spec, model_matrix, vcov=vcov)

    # In a batch of several models, this is a copy that the demeaning can do without.
    del model_matrix
    columns = batch.columns_to_demean()
    try:
        values, preconditioner = demean_or_raise(
            columns.to_numpy(dtype=np.float64),
            flist=fixed_effects,
            weights=weights,
            demeaner=options.demeaner,
        )
    except DemeaningNonConvergenceError as exc:
        n_models = len(batch.model_positions)
        if n_models > 1:
            # The demeaner does not report which column failed.
            exc.add_note(
                f"The columns of {n_models} models with the same estimation sample "
                "and fixed effects were demeaned together. Fit each model separately "
                "to find the one that fails."
            )
        raise
    values.setflags(write=False)
    return DemeanedColumns(
        values=values,
        column_ids=tuple(columns.columns),
        preconditioner=preconditioner,
    )


def look_up_demeaned_values(
    columns: pd.DataFrame,
    *,
    model_matrix: ModelMatrix,
    demeaned: DemeanedColumns | None,
) -> NDArray[np.float64]:
    """Return the demeaned values of some columns of `model_matrix`.

    Nothing is demeaned here: `demeaned` holds the values for the whole batch.
    Without fixed effects it is `None`, and the original values are returned.
    """
    if demeaned is None:
        return columns.to_numpy(dtype=np.float64)
    return demeaned.select(model_matrix._column_ids(columns.columns))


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


def describe_linear_model(
    spec: ModelSpec, model_matrix: ModelMatrix, *, vcov: VcovSpec | None
) -> tuple[ModelDescription, Capabilities]:
    """Describe an OLS or IV model, and reject a `vcov` that it does not support.

    `vcov` is `None` for a model without regressors, which has no inference.
    """
    formula, options = spec.formula, spec.options
    is_iv = formula.is_instrumental_variable
    model_class = Feiv if is_iv else Feols
    model = describe_model(
        spec,
        model_matrix,
        model_name=name_model(formula, sample_split=spec.sample_split),
        method="feols",
        inference_dist=T_DIST,
        is_iv=is_iv,
    )
    capabilities = restrict_capabilities(
        model_class._declared_capabilities, formula=formula, options=options
    )
    if vcov is not None:
        check_vcov_support(
            vcov,
            model=model,
            options=options,
            capabilities=capabilities,
            model_class=model_class,
        )
    return model, capabilities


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


def estimation_data(spec: ModelSpec, model_matrix: ModelMatrix) -> pd.DataFrame:
    """Return the rows of the data that the model is estimated on."""
    # Each fit gets a frame of its own that shares memory with the others. Not
    # reset_index, which copies the values under pandas 2.
    data = spec.data.copy(deep=False)
    data.index = pd.RangeIndex(len(data))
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
