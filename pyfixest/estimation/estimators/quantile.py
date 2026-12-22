"""Quantile regression as functions from a model spec to its fitted models."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from pyfixest.estimation.estimators.ols import (
    EstimationComponents,
    collect_observation_weights,
    describe_model,
    describe_sample,
    estimation_data,
    name_model,
    single_model_matrix,
)
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import DemeanCache
from pyfixest.estimation.internals.families import T_DIST
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.inference import (
    QuantileVcovInputs,
    compute_variance_covariance,
    degrees_of_freedom_counts,
    derive_inference,
    vcov_columns,
)
from pyfixest.estimation.internals.literals import QuantregMethodOptions
from pyfixest.estimation.internals.model_checks import check_vcov_support
from pyfixest.estimation.internals.model_state import (
    CollinearityCheck,
    FittedValues,
    FixedEffectCounts,
    ModelDescription,
    QuantregEstimationOptions,
    VcovSpec,
    WithinLinearData,
)
from pyfixest.estimation.quantreg.frisch_newton_ip import (
    QuantregSolution,
    fit_qreg_fn,
    fit_qreg_pfn,
)
from pyfixest.estimation.quantreg.quantreg_ import Quantreg
from pyfixest.utils.dev_utils import _find_stack_level

if TYPE_CHECKING:
    from pyfixest.estimation.plan_ import ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantileComponents(EstimationComponents):
    """The components of a quantile regression fit.

    Attributes
    ----------
    within_data : WithinLinearData
        The dependent variable and the regressors without the collinear ones.
        Nothing is demeaned, because quantile regression has no fixed effects.
    residuals : NDArray[np.float64]
        Residuals in the units of the dependent variable.
    solver_by_method : dict[str, Callable]
        Each solver regresses `Y` on `X` at the fitted quantile, or at the
        quantile `q`, which nid inference passes.
    solution : QuantregSolution or None
        `None` for a quantile that `multi_method="cfm2"` updates without
        solving it.
    """

    options: QuantregEstimationOptions
    within_data: WithinLinearData
    residuals: NDArray[np.float64]
    solver_by_method: dict[str, Callable[..., QuantregSolution]]
    solution: QuantregSolution | None


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantileProblem:
    """One quantile regression before it is solved; see `QuantileComponents`."""

    options: QuantregEstimationOptions
    solver_by_method: dict[str, Callable[..., QuantregSolution]]
    model: ModelDescription
    model_matrix: ModelMatrix
    within_data: WithinLinearData
    collinearity: CollinearityCheck


def estimate_quantile(
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix] | None,
    demean_cache: DemeanCache,
    vcov: VcovSpec,
) -> tuple[Quantreg, ...]:
    """Fit the quantile regression of `spec`; see `EstimatorCallable` for the arguments."""
    options = cast(QuantregEstimationOptions, spec.options)
    warn_experimental()
    solver_by_method = quantile_solvers(options)

    # Estimation sample
    model_matrix = single_model_matrix(
        model_matrices, model_name=name_quantile_model(spec, options=options)
    )
    model = describe_quantile_model(spec, model_matrix, options=options)
    if model_matrix.independent.shape[1] > 0:
        check_quantile_vcov_support(vcov, model=model, options=options)
    problem = state_problem(
        model_matrix, model=model, options=options, solver_by_method=solver_by_method
    )

    # Interior point solver
    design, response = problem.within_data.design, problem.within_data.response
    solution = solver_by_method[options.method](X=design, Y=response)
    fitted = design @ solution.beta

    return (
        construct_quantreg(
            spec,
            problem,
            coefficients=solution.beta,
            residuals=response.flatten() - fitted,
            fitted=fitted,
            solution=solution,
            demean_cache=demean_cache,
            vcov=vcov,
        ),
    )


def warn_experimental() -> None:
    """Warn that the API of quantile regression can change."""
    warnings.warn(
        """
           The Quantile Regression implementation is experimental and may change in future releases.
           But mostly, we expect the API to remain unchanged.
           """,
        FutureWarning,
        stacklevel=_find_stack_level(),
    )


def quantile_solvers(
    options: QuantregEstimationOptions,
) -> dict[str, Callable[..., QuantregSolution]]:
    """Bind `options` to the solver of each method, or raise if `options.method` has none."""
    bound = {
        "q": options.quantile,
        "tol": options.quantile_tol,
        "maxiter": options.quantile_maxiter,
        "reported_quantile": options.quantile,
    }
    solver_by_method: dict[str, Callable[..., QuantregSolution]] = {
        "fn": partial(fit_qreg_fn, **bound),
        "pfn": partial(fit_qreg_pfn, rng=np.random.default_rng(options.seed), **bound),
    }
    if options.method not in solver_by_method:
        valid = ", ".join(solver_by_method)
        raise ValueError(
            f"`method` must be one of {{{valid}}}; got {options.method!r}."
        )
    return solver_by_method


def name_quantile_model(spec: ModelSpec, *, options: QuantregEstimationOptions) -> str:
    """Name a model by its formula, its sample split, and its quantile."""
    model_name = name_model(spec.formula, sample_split=spec.sample_split)
    return f"{model_name} (q = {options.quantile})"


def describe_quantile_model(
    spec: ModelSpec, model_matrix: ModelMatrix, *, options: QuantregEstimationOptions
) -> ModelDescription:
    """Describe the model at `options.quantile`, or raise if it has fixed effects."""
    if model_matrix.fixed_effects is not None:
        raise NotImplementedError(
            "Fixed effects are not yet supported for Quantile Regression. "
            "Remove the fixed-effects part after '|' from the quantreg() "
            "formula. See https://pyfixest.org/tutorials/quantile-regression.html"
        )
    return describe_model(
        spec,
        model_matrix,
        model_name=name_quantile_model(spec, options=options),
        method=f"quantreg_{options.method}",
        inference_dist=T_DIST,
    )


def check_quantile_vcov_support(
    vcov: VcovSpec, *, model: ModelDescription, options: QuantregEstimationOptions
) -> None:
    """Accept ``"nid"``, which only quantile regression supports, and check the others."""
    if vcov.vcov_type != "nid":
        check_vcov_support(
            vcov,
            model=model,
            options=options,
            capabilities=Quantreg._declared_capabilities,
            model_class=Quantreg,
        )


def state_problem(
    model_matrix: ModelMatrix,
    *,
    model: ModelDescription,
    options: QuantregEstimationOptions,
    solver_by_method: dict[str, Callable[..., QuantregSolution]],
) -> QuantileProblem:
    """Build the arrays to solve on, with the same rank check as OLS."""
    design, collinearity = drop_multicollinear_variables(
        model_matrix.independent.to_numpy(dtype=np.float64),
        model_matrix.independent.columns.tolist(),
        options.collin_tol,
    )
    return QuantileProblem(
        options=options,
        solver_by_method=solver_by_method,
        model=model,
        model_matrix=model_matrix,
        within_data=WithinLinearData(
            response=model_matrix.dependent.to_numpy(dtype=np.float64), design=design
        ),
        collinearity=collinearity,
    )


def construct_quantreg(
    spec: ModelSpec,
    problem: QuantileProblem,
    *,
    coefficients: NDArray[np.float64],
    residuals: NDArray[np.float64],
    fitted: NDArray[np.float64],
    solution: QuantregSolution | None,
    demean_cache: DemeanCache,
    vcov: VcovSpec,
) -> Quantreg:
    """Compute the inference of a solved problem and construct its fitted model."""
    options, model, model_matrix = problem.options, problem.model, problem.model_matrix
    data = estimation_data(spec, model_matrix, copy=options.copy_data)
    observation_weights = collect_observation_weights(model_matrix, options=options)
    sample_info = describe_sample(model_matrix, observation_weights=observation_weights)
    fixef_counts = FixedEffectCounts()

    counts = degrees_of_freedom_counts(
        sample_info=sample_info,
        fixef_counts=fixef_counts,
        n_coefficients=len(coefficients),
    )
    inference = derive_inference(
        coefficients=coefficients,
        variance_covariance=compute_variance_covariance(
            spec=vcov,
            inputs=QuantileVcovInputs(
                design=problem.within_data.design,
                response=problem.within_data.response,
                residuals=residuals,
                coefficients=coefficients,
                quantile=options.quantile,
                n_rows=sample_info.n_rows,
                method=cast(QuantregMethodOptions, model.method),
                fit=problem.solver_by_method[options.method],
            ),
            counts=counts,
            columns=vcov_columns(spec=vcov, data=data),
            ssc_options=options.ssc,
        ),
        counts=counts,
        inference_dist=model.inference_dist,
    )

    components = QuantileComponents(
        model=model,
        options=options,
        capabilities=Quantreg._declared_capabilities,
        data=data,
        demean_cache=demean_cache,
        model_matrix=model_matrix,
        sample_info=sample_info,
        observation_weights=observation_weights,
        fixef_counts=fixef_counts,
        collinearity=problem.collinearity,
        coefficients=coefficients,
        fitted_values=FittedValues(link=fitted, response=fitted),
        fitstat=FitStatistics(),
        within_data=problem.within_data,
        residuals=residuals,
        solver_by_method=problem.solver_by_method,
        solution=solution,
    )
    return Quantreg(components, inference)
