from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Protocol

import pandas as pd

from pyfixest.estimation.config import QuantileProcess
from pyfixest.estimation.formula.model_matrix import ModelMatrix, create_model_matrix
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import DemeanCache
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
from pyfixest.estimation.protocols import ModelFactory
from pyfixest.estimation.quantreg.quantreg_ import Quantreg
from pyfixest.estimation.quantreg.QuantregMulti import QuantregMulti


class EstimatorCallable(Protocol):
    """One estimator as a function from a model spec to its fitted models."""

    def __call__(
        self,
        spec: ModelSpec,
        *,
        model_matrices: Sequence[ModelMatrix] | None,
        demean_cache: DemeanCache,
        vcov: VcovSpec,
    ) -> tuple[Feols, ...]:
        """Fit the models of `spec`: one, or one per quantile of a quantile process.

        `model_matrices` holds one model matrix per model. It is `None` if the
        sample split of `spec` has no rows, because no formula can be evaluated
        on zero rows; the estimator then raises the error that names its model.
        The caller passes the same `demean_cache` for all specs with the same
        `cache_key`, so that they share their demeaned columns and
        preconditioners. `vcov` was parsed at the API boundary; the estimator
        rejects one it does not support before fitting.

        The fitted models keep all their state; `run_estimation` applies
        retention when its caller asks for it.
        """
        ...


def _estimate_in_steps(
    model_cls: ModelFactory,
    spec: ModelSpec,
    *,
    model_matrices: Sequence[ModelMatrix] | None,
    demean_cache: DemeanCache,
    vcov: VcovSpec,
) -> tuple[Feols, ...]:
    """Construct `model_cls` and run its fit step by step.

    With `model_cls` bound, this is the `EstimatorCallable` of every estimator
    that is not yet one function from its inputs to complete state.
    """
    model_kwargs: dict[str, Any] = {
        "FixestFormula": spec.formula,
        "data": spec.data,
        "options": spec.options,
        "sample_split": spec.sample_split,
        "demean_cache": demean_cache,
    }
    if spec.quantile_process is not None:
        model_kwargs["quantile"] = spec.quantile_process.quantiles
        model_kwargs["multi_method"] = spec.quantile_process.multi_method
    FIT = model_cls(**model_kwargs)

    if model_matrices is None:
        # Constructed first, so that the model names itself in the error.
        first_model = next(iter(FIT._iter_models()))
        first_model._raise_empty_sample(dropped=DroppedRowCounts())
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

    return tuple(FIT._iter_models())


@dataclass(frozen=True)
class ModelEntry:
    """How to fit the models of one estimation method.

    Attributes
    ----------
    estimate
        The callable that fits the models of a spec.
    model_classes
        The classes of the fitted models, by which a refit finds the method.
    estimator
        The name of the estimator in messages, e.g. "Poisson regression".
    options_cls
        The type of options the model expects, e.g. `GlmEstimationOptions`
        for GLMs.
    estimate_iv
        The callable to use instead when the formula has an IV part.
    estimate_quantile_process
        The callable to use instead when the call fits a quantile process.
    """

    estimate: EstimatorCallable
    model_classes: tuple[type[Feols], ...]
    estimator: str
    options_cls: type[EstimationOptions] = EstimationOptions
    estimate_iv: EstimatorCallable | None = None
    estimate_quantile_process: EstimatorCallable | None = None


MODEL_REGISTRY: dict[EstimationMethod, ModelEntry] = {
    "feols": ModelEntry(
        estimate=partial(_estimate_in_steps, Feols),
        estimate_iv=partial(_estimate_in_steps, Feiv),
        model_classes=(Feols, Feiv),
        estimator="OLS",
    ),
    "fepois": ModelEntry(
        estimate=partial(_estimate_in_steps, Fepois),
        model_classes=(Fepois,),
        estimator="Poisson regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-logit": ModelEntry(
        estimate=partial(_estimate_in_steps, Felogit),
        model_classes=(Felogit,),
        estimator="logit regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-probit": ModelEntry(
        estimate=partial(_estimate_in_steps, Feprobit),
        model_classes=(Feprobit,),
        estimator="probit regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-gaussian": ModelEntry(
        estimate=partial(_estimate_in_steps, Fegaussian),
        model_classes=(Fegaussian,),
        estimator="Gaussian GLM regression",
        options_cls=GlmEstimationOptions,
    ),
    "quantreg": ModelEntry(
        estimate=partial(_estimate_in_steps, Quantreg),
        estimate_quantile_process=partial(_estimate_in_steps, QuantregMulti),
        model_classes=(Quantreg,),
        estimator="quantile regression",
        options_cls=QuantregEstimationOptions,
    ),
}


def estimation_method_of(model_cls: type) -> EstimationMethod:
    """Find the method whose fitted models have the class `model_cls`.

    Leave-out and resampled refits rerun a fitted model through the
    pipeline, which dispatches by method rather than by model class.
    """
    for method, entry in MODEL_REGISTRY.items():
        if model_cls in entry.model_classes:
            return method
    raise ValueError(f"{model_cls.__name__} is not a registered model class.")


@dataclass(frozen=True)
class ModelSpec:
    """A single model to fit, with everything the runner needs to do it.

    The fields are the inputs that don't change over the course of the run;
    `fit_spec` passes them to `estimate`. The demean cache is deliberately
    *not* in here: the runner passes it at fit time, so that specs sharing the
    same `cache_key` can share it. `data` holds all rows of the call until
    `fit_spec` selects those of `sample_split`.
    """

    method: EstimationMethod
    estimate: EstimatorCallable
    formula: Formula
    fixef_key: str | None
    data: pd.DataFrame
    options: EstimationOptions
    sample_split: SampleSplit | None
    quantile_process: QuantileProcess | None = None

    @property
    def cache_key(self) -> tuple[SampleSplit | None, str | None]:
        """Specs with the same key can share a demean cache."""
        return (self.sample_split, self.fixef_key)

    @property
    def n_models(self) -> int:
        """The number of models the spec fits: one per quantile of a quantile process."""
        if self.quantile_process is None:
            return 1
        return len(set(self.quantile_process.quantiles))


def _sample_of(data: pd.DataFrame, sample_split: SampleSplit | None) -> pd.DataFrame:
    """Return the rows of `data` that belong to `sample_split`."""
    if sample_split is None:
        return data
    if sample_split.value is None:
        return data.loc[data[sample_split.var].notnull()]
    return data.loc[data[sample_split.var] == sample_split.value]


def _model_matrices_of(spec: ModelSpec) -> list[ModelMatrix] | None:
    """Build one model matrix per model of `spec`, or `None` without rows."""
    if len(spec.data) == 0:
        return None
    options = spec.options
    return [
        create_model_matrix(
            formula=spec.formula,
            data=spec.data,
            drop_singletons=options.drop_singletons,
            drop_intercept=options.drop_intercept,
            weights=options.weights,
            offset=options.offset,
            context=options.context,
        )
        for _ in range(spec.n_models)
    ]


def fit_spec(
    spec: ModelSpec,
    *,
    demean_cache: DemeanCache,
    vcov: VcovSpec,
) -> tuple[Feols, ...]:
    """Build the model matrices of one spec, fit its models and return them."""
    sample = _sample_of(spec.data, spec.sample_split).reset_index(drop=True)
    spec = replace(spec, data=sample)
    return spec.estimate(
        spec,
        model_matrices=_model_matrices_of(spec),
        demean_cache=demean_cache,
        vcov=vcov,
    )
