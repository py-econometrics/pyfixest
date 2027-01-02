"""GLMs as one function from a model spec to its fitted model."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.detect_singletons import detect_singletons
from pyfixest.estimation.estimators.ols import (
    EstimationComponents,
    collect_observation_weights,
    describe_model,
    describe_sample,
    estimation_data,
    fixed_effects_for_demeaning,
    leave_cluster_out_coefficients,
    name_model,
    restrict_capabilities,
    single_model_matrix,
)
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import DemeanedColumns, PreconditionerCache
from pyfixest.estimation.internals.families import GlmFamily
from pyfixest.estimation.internals.fit_glm_ import check_iwls_options, fit_glm_irls
from pyfixest.estimation.internals.fit_statistics import (
    FitStatistics,
    linear_fit_statistics,
    poisson_fit_statistics,
)
from pyfixest.estimation.internals.inference import (
    compute_inference,
    empty_inference,
    glm_vcov_inputs,
    vcov_columns,
)
from pyfixest.estimation.internals.model_checks import (
    check_varying_slopes_support,
    check_vcov_support,
    raise_empty_sample,
)
from pyfixest.estimation.internals.model_state import (
    FittedValues,
    GlmEstimationOptions,
    GlmWorkingState,
    SandwichComponents,
    VcovSpec,
)
from pyfixest.estimation.internals.separation import check_for_separation
from pyfixest.estimation.models.feglm_ import Feglm
from pyfixest.estimation.models.feols_ import _fixed_effect_counts
from pyfixest.utils.dev_utils import _find_stack_level

if TYPE_CHECKING:
    from pyfixest.estimation.plan_ import ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class GlmComponents(EstimationComponents):
    """The components of a GLM fit.

    Attributes
    ----------
    working_state : GlmWorkingState
        Arrays of the final IWLS iteration.
    sandwich : SandwichComponents
        Scores, weighted Hessian and its inverse at the final IWLS iteration.
    convergence : bool
        Whether IWLS converged.
    """

    working_state: GlmWorkingState
    sandwich: SandwichComponents
    convergence: bool


def estimate_glm(
    model_class: type[Feglm],
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix] | None,
    demeaned: DemeanedColumns | None,
    preconditioner_cache: PreconditionerCache,
    vcov: VcovSpec,
) -> tuple[Feglm, ...]:
    """Fit the GLM of `spec`; see `EstimatorCallable` for the other arguments.

    `model_class` is the class of the fitted model. It declares the family and
    what its fits support, so with `model_class` bound this is the
    `EstimatorCallable` of one family.
    """
    family = model_class._family
    formula, options = spec.formula, spec.options
    if not isinstance(options, GlmEstimationOptions):
        raise TypeError(
            f"{spec.method!r} models take GlmEstimationOptions; "
            f"got {type(options).__name__}."
        )
    model_name = name_model(formula, sample_split=spec.sample_split)
    if formula.has_varying_slopes:
        check_varying_slopes_support(options.demeaner)
    check_iwls_options(tol=options.tol, maxiter=options.maxiter)

    # Estimation sample
    model_matrix = drop_separated_rows(
        single_model_matrix(model_matrices, model_name=model_name),
        formula=formula,
        options=options,
        family=family,
    )
    if model_matrix.n_rows == 0:
        raise_empty_sample(model_name=model_name, dropped=model_matrix.dropped_by_stage)
    model = describe_model(
        spec,
        model_matrix,
        model_name=model_name,
        method=family.method,
        inference_dist=family.inference_dist,
    )
    capabilities = restrict_capabilities(
        model_class._declared_capabilities, formula=formula, options=options
    )
    response = model_matrix.dependent.to_numpy()
    design = model_matrix.independent
    has_regressors = design.shape[1] > 0
    try:
        family.check_y(response)
    except ValueError as exc:
        exc.add_note(f"Dependent variable {model.depvar!r}.")
        raise
    if has_regressors:
        check_vcov_support(
            vcov,
            model=model,
            options=options,
            capabilities=capabilities,
            model_class=model_class,
        )
    data = estimation_data(spec, model_matrix)
    observation_weights = collect_observation_weights(model_matrix, options=options)
    sample_info = describe_sample(model_matrix, observation_weights=observation_weights)
    fixef_counts = _fixed_effect_counts(model_matrix)

    # IWLS, which demeans with the working weights of every iteration
    fixed_effects = fixed_effects_for_demeaning(model_matrix, formula=formula)

    def residualize(
        v: NDArray[np.float64],
        X: NDArray[np.float64],
        weights: NDArray[np.float64],
        tol: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if fixed_effects is None:
            return v, X
        demeaned = preconditioner_cache.demean_array(
            x=np.c_[v, X],
            flist=fixed_effects,
            weights=weights,
            na_index=sample_info.dropped_row_index,
            demeaner=options.demeaner.with_tol(tol),
        )
        return demeaned[:, 0], demeaned[:, 1:]

    offset = model_matrix.offset
    fit = fit_glm_irls(
        X=design.to_numpy(),
        Y=response,
        family=family,
        demean=residualize,
        coefnames=design.columns.tolist(),
        collin_tol=options.collin_tol,
        accelerate=options.accelerate and fixed_effects is not None,
        offset=None if offset is None else offset.to_numpy(),
        weights=observation_weights.values,
        solver=options.solver,
        maxiter=options.maxiter,
        tol=options.tol,
        fixef_tol=options.fixef_tol,
    )
    coefficients, working_state = fit.beta, fit.working_state

    # Fit statistics
    deviance = family.deviance(
        response.flatten(), working_state.mu, observation_weights.values
    )
    if family.name == "poisson":
        fitstat = poisson_fit_statistics(
            y=response.flatten(),
            mu=working_state.mu,
            weights=observation_weights.values,
            deviance=deviance,
        )
    elif family.name == "gaussian":
        # The identity link puts the working arrays in the units of the
        # dependent variable.
        fitstat = linear_fit_statistics(
            Y=response,
            Y_within=working_state.working_response_within.reshape((-1, 1)),
            residuals=working_state.response_residuals,
            weights=observation_weights.values,
            N=sample_info.n_obs,
            k=len(coefficients),
            k_fe=fixef_counts.fixef_dof,
            has_intercept=not options.drop_intercept,
            has_fixef=model.has_fixef,
            deviance=deviance,
        )
    else:
        fitstat = FitStatistics(deviance=deviance)

    # Inference
    inference = empty_inference(vcov)
    if has_regressors:
        inference = compute_inference(
            vcov,
            inputs=glm_vcov_inputs(
                family=family,
                working_state=working_state,
                coefficients=coefficients,
                sandwich=fit.sandwich,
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

    components = GlmComponents(
        model=model,
        options=options,
        capabilities=capabilities,
        data=data,
        preconditioner=preconditioner_cache.lookup_preconditioner.get(
            sample_info.dropped_row_index
        ),
        model_matrix=model_matrix,
        sample_info=sample_info,
        observation_weights=observation_weights,
        fixef_counts=fixef_counts,
        collinearity=fit.collinearity,
        coefficients=coefficients,
        fitted_values=FittedValues(link=working_state.eta, response=working_state.mu),
        fitstat=fitstat,
        working_state=working_state,
        sandwich=fit.sandwich,
        convergence=fit.converged,
    )
    return (model_class(components, inference),)


def drop_separated_rows(
    model_matrix: ModelMatrix,
    *,
    formula: Formula,
    options: GlmEstimationOptions,
    family: GlmFamily,
) -> ModelMatrix:
    """Return the model matrix without the rows that a separation check finds.

    Dropping separated rows can leave singletons, and dropping those can
    separate other rows. With `drop_singletons`, both filters repeat until
    neither drops a row, as in fixest.
    """
    # Families without outcome bounds, such as Gaussian, cannot separate.
    if not (family.outcome_bounds and options.separation_check):
        return model_matrix
    while True:
        effects = fixed_effects_for_demeaning(model_matrix, formula=formula)
        if model_matrix.fixed_effects is None or effects is None:
            return model_matrix
        separated_rows = check_for_separation(
            Y=model_matrix.dependent,
            X=model_matrix.independent,
            fe=_intercept_fixed_effects(model_matrix),
            effects=effects,
            outcome_bounds=family.outcome_bounds,
            demeaner=options.demeaner,
            collin_tol=options.collin_tol,
            methods=options.separation_check,
        )
        if not separated_rows:
            return model_matrix
        model_matrix = model_matrix.without_rows(separated_rows, stage="separation")
        if not options.drop_singletons:
            return model_matrix
        singleton_rows = _singleton_rows(model_matrix)
        if not singleton_rows:
            return model_matrix
        n_singletons = len(singleton_rows)
        rows, them = ("row", "it") if n_singletons == 1 else ("rows", "them")
        warnings.warn(
            f"Dropped {n_singletons} {rows} in singleton fixed-effect levels "
            f'left by dropping separated rows. Set fixef_rm="none" to keep {them}.',
            UserWarning,
            stacklevel=_find_stack_level(),
        )
        model_matrix = model_matrix.without_rows(singleton_rows, stage="singleton")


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
    return fe.index[detect_singletons(fe.to_numpy())].tolist()
