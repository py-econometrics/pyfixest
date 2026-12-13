from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from pyfixest.core.demean import Preconditioner
from pyfixest.estimation.config import QuantileProcess
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import DemeanedData
from pyfixest.estimation.internals.literals import EstimationMethod
from pyfixest.estimation.internals.model_state import (
    DroppedRowCounts,
    EstimationOptions,
    GlmEstimationOptions,
    QuantregEstimationOptions,
    SampleSplit,
    VcovSpec,
)
from pyfixest.estimation.models.fegaussian_ import Fegaussian
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.felogit_ import Felogit
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.models.feprobit_ import Feprobit
from pyfixest.estimation.protocols import FittedModel, ModelFactory
from pyfixest.estimation.quantreg.quantreg_ import Quantreg
from pyfixest.estimation.quantreg.QuantregMulti import QuantregMulti


@dataclass(frozen=True)
class ModelEntry:
    """How to build the model for one estimation method.

    Attributes
    ----------
    model_cls
        The model class to create, e.g. `Feols`.
    estimator
        The name of the estimator in messages, e.g. "Poisson regression".
    options_cls
        The type of options the model expects, e.g. `GlmEstimationOptions`
        for GLMs.
    iv_model_cls
        The model class to use instead when the formula has an IV part.
    quantile_process_model_cls
        The model class to use instead when the call fits a quantile process.
    accepts_preconditioner
        Whether the model can reuse the runner's shared preconditioner cache.
    """

    model_cls: ModelFactory
    estimator: str
    options_cls: type[EstimationOptions] = EstimationOptions
    iv_model_cls: ModelFactory | None = None
    quantile_process_model_cls: ModelFactory | None = None
    # Quantile regression does not absorb fixed effects, so it neither
    # demeans nor shares the runner's preconditioner cache.
    accepts_preconditioner: bool = True


MODEL_REGISTRY: dict[EstimationMethod, ModelEntry] = {
    "feols": ModelEntry(Feols, estimator="OLS", iv_model_cls=Feiv),
    "fepois": ModelEntry(
        Fepois, estimator="Poisson regression", options_cls=GlmEstimationOptions
    ),
    "feglm-logit": ModelEntry(
        Felogit, estimator="logit regression", options_cls=GlmEstimationOptions
    ),
    "feglm-probit": ModelEntry(
        Feprobit, estimator="probit regression", options_cls=GlmEstimationOptions
    ),
    "feglm-gaussian": ModelEntry(
        Fegaussian,
        estimator="Gaussian GLM regression",
        options_cls=GlmEstimationOptions,
    ),
    "quantreg": ModelEntry(
        Quantreg,
        estimator="quantile regression",
        options_cls=QuantregEstimationOptions,
        quantile_process_model_cls=QuantregMulti,
        accepts_preconditioner=False,
    ),
}


def estimation_method_of(model_cls: type) -> EstimationMethod:
    """Find the method the registry dispatches to `model_cls`.

    Leave-out and resampled refits rerun a fitted model through the
    pipeline, which dispatches by method rather than by model class.
    """
    for method, entry in MODEL_REGISTRY.items():
        if model_cls in (entry.model_cls, entry.iv_model_cls):
            return method
    raise ValueError(f"{model_cls.__name__} is not a registered model class.")


@dataclass(frozen=True)
class ModelSpec:
    """A single model to fit, with everything the runner needs to do it.

    The fields are the constructor inputs that don't change over the
    course of the run; `fit_spec` passes them to `model_cls`. The cache
    dicts (`lookup_demeaned_data` and, for non-quantreg methods,
    `lookup_preconditioner`) are deliberately *not* in here — the runner
    injects them at fit time so that the models of a batch can share them.
    `data` holds the rows of the model's sample split.
    """

    method: EstimationMethod
    model_cls: ModelFactory
    formula: Formula
    data: pd.DataFrame
    options: EstimationOptions
    sample_split: SampleSplit | None
    quantile_process: QuantileProcess | None = None

    @property
    def n_models(self) -> int:
        """The number of models the spec fits: one per quantile of a quantile process."""
        if self.quantile_process is None:
            return 1
        return len(set(self.quantile_process.quantiles))


def _construct(
    spec: ModelSpec,
    *,
    lookup_demeaned_data: dict[frozenset[int], DemeanedData],
    lookup_preconditioner: dict[frozenset[int], Preconditioner],
) -> FittedModel:
    """Construct the model class of one spec, before it has a model matrix."""
    entry = MODEL_REGISTRY[spec.method]
    model_kwargs: dict[str, Any] = {
        "FixestFormula": spec.formula,
        "data": spec.data,
        "options": spec.options,
        "sample_split": spec.sample_split,
        "lookup_demeaned_data": lookup_demeaned_data,
    }
    if entry.accepts_preconditioner:
        model_kwargs["lookup_preconditioner"] = lookup_preconditioner
    if spec.quantile_process is not None:
        model_kwargs["quantile"] = spec.quantile_process.quantiles
        model_kwargs["multi_method"] = spec.quantile_process.multi_method
    return spec.model_cls(**model_kwargs)


def raise_empty_input(spec: ModelSpec) -> None:
    """Raise the error of a model whose sample split has no rows.

    No formula can be evaluated on zero rows, so the model reports them
    before any model matrix is built. It is constructed first, as in
    `fit_spec`, so that it names itself in the error.
    """
    FIT = _construct(spec, lookup_demeaned_data={}, lookup_preconditioner={})
    for model in FIT._iter_models():
        model._raise_empty_sample(dropped=DroppedRowCounts())


def fit_spec(
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix],
    lookup_demeaned_data: dict[frozenset[int], DemeanedData],
    lookup_preconditioner: dict[frozenset[int], Preconditioner],
    vcov: VcovSpec,
) -> FittedModel:
    """Run the full fit pipeline for one model spec.

    Constructs the model class, hands each of its models its model matrix
    from `model_matrices`, then runs fit → fit statistics → inference.
    The model keeps all its state; `run_estimation` applies the storage
    options when its caller asks for it.
    `vcov` was parsed at the API boundary; the model rejects an estimator it
    does not support before fitting.
    The two cache dicts are injected here so that the models of a batch
    share them; their entries are keyed by the rows a batch drops.

    Returns the fitted model.
    """
    FIT = _construct(
        spec,
        lookup_demeaned_data=lookup_demeaned_data,
        lookup_preconditioner=lookup_preconditioner,
    )

    for model, model_matrix in zip(FIT._iter_models(), model_matrices, strict=True):
        model.prepare_model_matrix(model_matrix)
    FIT._validate_response()
    # if X is empty: no inference (empty X only as shorthand for demeaning)
    if not FIT._X_is_empty:
        FIT._check_vcov_support(vcov)
    FIT.get_fit()
    FIT._publish_fit_statistics()
    if not FIT._X_is_empty:
        FIT._vcov_from_spec(vcov)
        FIT._finalize_fit()

    return FIT
