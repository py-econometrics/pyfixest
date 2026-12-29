"""IV (2SLS) as one function from a model spec to its fitted model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.collinear import find_collinear_variables
from pyfixest.core.demean import Preconditioner
from pyfixest.errors import IVIdentificationError
from pyfixest.estimation.estimators.ols import (
    EstimationComponents,
    OlsComponents,
    collect_observation_weights,
    describe_linear_model,
    describe_sample,
    estimate_demeaned_ols,
    estimation_data,
    look_up_demeaned_values,
    name_model,
    single_model_matrix,
)
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.internals.collinearity import drop_multicollinear_variables
from pyfixest.estimation.internals.demean_ import DemeanedColumns, PreconditionerCache
from pyfixest.estimation.internals.fit_ import fit_iv, project_onto_design
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.inference import (
    InferenceUpdate,
    compute_inference,
    linear_vcov_inputs,
    vcov_columns,
)
from pyfixest.estimation.internals.model_state import (
    CollinearityCheck,
    EstimationOptions,
    FirstStage,
    FittedValues,
    SandwichComponents,
    VcovSpec,
    WithinIvData,
    WithinLinearData,
)
from pyfixest.estimation.internals.retention import RetentionPolicy
from pyfixest.estimation.models.feiv_ import (
    Feiv,
    _instrument_positions,
    first_stage_f_test,
)
from pyfixest.estimation.models.feols_ import Feols, _fixed_effect_counts

if TYPE_CHECKING:
    from pyfixest.estimation.plan_ import ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class IvComponents(EstimationComponents):
    """The components of an IV fit; the first stage is part of its inference.

    Attributes
    ----------
    within_data : WithinIvData
        Demeaned data in the units of the data.
    residuals : NDArray[np.float64]
        Second-stage residuals in the units of the dependent variable.
    collinearity_instruments : CollinearityCheck
        The rank check of the instrument matrix.
    """

    within_data: WithinIvData
    residuals: NDArray[np.float64]
    sandwich: SandwichComponents
    collinearity_instruments: CollinearityCheck


def estimate_iv(
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix] | None,
    demeaned: DemeanedColumns | None,
    preconditioner_cache: PreconditionerCache,
    vcov: VcovSpec,
) -> tuple[Feiv, ...]:
    """Fit the IV model of `spec`; see `EstimatorCallable` for the arguments.

    The first stage is an OLS fit of its own, computed last, under the variance
    estimator of the second stage.
    """
    options = spec.options
    model_name = name_model(spec.formula, sample_split=spec.sample_split)

    # Estimation sample
    model_matrix = single_model_matrix(model_matrices, model_name=model_name)
    dependent, design = model_matrix.dependent, model_matrix.independent
    endogenous, instruments = model_matrix.endogenous, model_matrix.instruments
    if endogenous is None or instruments is None:
        raise RuntimeError(
            f"The model matrix of {model_name!r} has no instruments. "
            "Please report this pyfixest bug."
        )
    model, capabilities = describe_linear_model(spec, model_matrix, vcov=vcov)
    data = estimation_data(spec, model_matrix, copy=options.copy_data)
    observation_weights = collect_observation_weights(model_matrix, options=options)
    weights = observation_weights.values
    sample_info = describe_sample(model_matrix, observation_weights=observation_weights)
    fixef_counts = _fixed_effect_counts(model_matrix)
    preconditioner = None if demeaned is None else demeaned.preconditioner

    # Demeaned columns
    demeaned_values_of = partial(
        look_up_demeaned_values, model_matrix=model_matrix, demeaned=demeaned
    )
    response_demeaned = demeaned_values_of(dependent)
    design_demeaned = demeaned_values_of(design)
    endogenous_demeaned = demeaned_values_of(endogenous)
    instruments_demeaned = demeaned_values_of(instruments)

    # Projection of the regressors onto the instruments
    instruments_demeaned, collinearity_instruments = drop_multicollinear_variables(
        instruments_demeaned,
        instruments.columns.tolist(),
        options.collin_tol,
        matrix="instrument",
    )
    sqrt_weights = None if weights is None else np.sqrt(weights)[:, None]
    projected_design = project_onto_design(
        response=design_demeaned,
        design=instruments_demeaned,
        sqrt_weights=sqrt_weights,
        solver=options.solver,
    )
    within_data = WithinIvData(
        response=response_demeaned,
        design=design_demeaned,
        instruments=instruments_demeaned,
        endogenous=endogenous_demeaned,
    )
    check_iv_identification(
        within_data,
        projected_design=projected_design,
        design_names=design.columns,
        endogenous_names=endogenous.columns,
        sqrt_weights=sqrt_weights,
        options=options,
        model_name=model_name,
    )

    # Rank check on the unweighted demeaned regressors
    design_demeaned, collinearity = drop_multicollinear_variables(
        design_demeaned, design.columns.tolist(), options.collin_tol
    )
    within_data = replace(within_data, design=design_demeaned)

    # Two-stage least squares
    fit = fit_iv(
        X=design_demeaned,
        X_hat=collinearity.select(projected_design),
        Y=response_demeaned,
        weights=weights,
        solver=options.solver,
    )
    # The dependent variable minus the residual carries the fixed-effect
    # contribution, which `design @ coefficients` alone would omit.
    fitted = dependent.to_numpy().flatten() - fit.residuals

    # Inference
    inference = compute_inference(
        vcov,
        inputs=linear_vcov_inputs(
            model=model,
            within_data=within_data,
            coefficients=fit.beta,
            residuals=fit.residuals,
            sandwich=fit.sandwich,
            observation_weights=observation_weights,
            leave_cluster_out=None,
        ),
        columns=vcov_columns(spec=vcov, data=data),
        model=model,
        sample_info=sample_info,
        fixef_counts=fixef_counts,
        fixed_effect_codes=lambda: model_matrix.fixed_effects,
        ssc_options=options.ssc,
    )

    # First stage, on the columns of the second stage
    first_stage = fit_first_stage(
        spec,
        model_matrix=model_matrix,
        data=data,
        within_data=within_data,
        collinearity_instruments=collinearity_instruments,
        exogenous_names=collinearity.coefnames,
        preconditioner=preconditioner,
        vcov=vcov,
    )

    components = IvComponents(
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
        collinearity_instruments=collinearity_instruments,
        coefficients=fit.beta,
        fitted_values=FittedValues(link=fitted, response=fitted),
        fitstat=FitStatistics(),
        within_data=within_data,
        residuals=fit.residuals,
        sandwich=fit.sandwich,
    )
    return (Feiv(components, replace(inference, first_stage=first_stage)),)


def check_iv_identification(
    within_data: WithinIvData,
    *,
    projected_design: NDArray[np.float64],
    design_names: pd.Index,
    endogenous_names: pd.Index,
    sqrt_weights: NDArray[np.float64] | None,
    options: EstimationOptions,
    model_name: str,
) -> None:
    """Check each endogenous regressor's first-stage SSRs.

    Runs before structural column selection, which could otherwise drop an
    endogenous regressor. `design_names` names the columns of
    `within_data.design` and of `projected_design`.
    """
    endogenous_positions = design_names.get_indexer(endogenous_names)
    # A missing name would select no columns, which broadcast to zero SSRs.
    if np.any(endogenous_positions < 0):
        raise RuntimeError(
            "Endogenous variables are missing from the second-stage design: "
            f"{list(endogenous_names[endogenous_positions < 0])}. "
            f"The first-stage terms did not match the main equation for "
            f"{model_name!r}. Report this with a minimal formula and data example."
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
            options.collin_tol,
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
            solver=options.solver,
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


def fit_first_stage(
    spec: ModelSpec,
    *,
    model_matrix: ModelMatrix,
    data: pd.DataFrame,
    within_data: WithinIvData,
    collinearity_instruments: CollinearityCheck,
    exogenous_names: Sequence[str],
    preconditioner: Preconditioner | None,
    vcov: VcovSpec,
) -> FirstStage:
    """Regress the endogenous regressor on the instrument matrix.

    All arguments are those of the second stage. The first stage uses its demeaned
    columns and its collinearity check, so both stages have the same instruments.
    `exogenous_names` are the retained regressors of the second stage. The fitted
    model omits what the options of `spec` omit; the arrays of the first stage
    itself are always kept.
    """
    first_stage_spec = replace(
        spec,
        formula=spec.formula.as_first_stage(),
        data=data,
        # Singletons are already dropped. The fit is read in full below, and
        # `with_retention` then removes what the options omit.
        options=replace(
            spec.options,
            drop_singletons=False,
            copy_data=False,
            store_data=True,
            lean=False,
        ),
        sample_split=None,
    )
    first_stage_matrix = model_matrix._as_first_stage()
    description, capabilities = describe_linear_model(
        first_stage_spec, first_stage_matrix, vcov=vcov
    )
    model = estimate_demeaned_ols(
        first_stage_spec,
        model_matrix=first_stage_matrix,
        model=description,
        capabilities=capabilities,
        within_data=WithinLinearData(
            response=within_data.endogenous, design=within_data.instruments
        ),
        collinearity=collinearity_instruments,
        preconditioner=preconditioner,
        vcov=vcov,
    )

    # The excluded instruments are the instrument-matrix columns that are
    # not also second-stage regressors, kept in instrument-matrix order.
    exogenous = set(exogenous_names)
    instruments = tuple(
        name for name in collinearity_instruments.coefnames if name not in exogenous
    )
    return FirstStage(
        coefficients=model._beta_hat,
        # note that model.within_data.design is demeaned
        fitted_values=model.within_data.design @ model._beta_hat,
        residuals=model._u_hat,
        model=with_retention(model, retention=spec.options.retention),
        instruments=instruments,
        diagnostics=first_stage_f_test(
            model=model,
            instrument_positions=_instrument_positions(
                model=model, instruments=instruments
            ),
        ),
    )


def with_retention(fit: Feols, *, retention: RetentionPolicy) -> Feols:
    """Construct a complete OLS fit anew under the storage options `retention`."""
    components = OlsComponents(
        model=fit.model,
        options=replace(
            fit.options, store_data=retention.store_data, lean=retention.lean
        ),
        capabilities=fit.capabilities,
        data=fit._data,
        preconditioner=fit.preconditioner,
        model_matrix=fit.model_matrix,
        sample_info=fit.sample_info,
        observation_weights=fit.observation_weights,
        fixef_counts=fit.fixef_counts,
        collinearity=fit.collinearity,
        coefficients=fit._beta_hat,
        fitted_values=fit.fitted_values,
        fitstat=fit.fitstat,
        within_data=fit.within_data,
        residuals=fit._u_hat,
        sandwich=fit.sandwich,
    )
    inference = InferenceUpdate(
        variance_covariance=fit.variance_covariance,
        coeftable=fit.coeftable,
        wald=fit.wald,
    )
    return Feols(components, inference)
