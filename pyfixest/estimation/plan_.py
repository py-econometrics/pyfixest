from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import pandas as pd

from pyfixest.estimation.config import QuantileProcess
from pyfixest.estimation.estimators.glm import estimate_glm
from pyfixest.estimation.estimators.iv import estimate_iv
from pyfixest.estimation.estimators.ols import estimate_ols
from pyfixest.estimation.estimators.quantile import (
    estimate_quantile,
    estimate_quantile_process,
)
from pyfixest.estimation.formula.model_matrix import ModelMatrix
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import DemeanedColumns, PreconditionerCache
from pyfixest.estimation.internals.literals import EstimationMethod
from pyfixest.estimation.internals.model_state import (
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
from pyfixest.estimation.quantreg.quantreg_ import Quantreg


class EstimatorCallable(Protocol):
    """One estimator as a function from a model spec to its fitted models."""

    def __call__(
        self,
        spec: ModelSpec,
        *,
        model_matrices: Sequence[ModelMatrix] | None,
        demeaned: DemeanedColumns | None,
        preconditioner_cache: PreconditionerCache,
        vcov: VcovSpec,
    ) -> tuple[Feols, ...]:
        """Fit the models of `spec`: one, or one per quantile of a quantile process.

        `model_matrices` is `None` if the sample split has no rows; the estimator
        then raises the error that names its model. OLS and IV take their columns
        from `demeaned`, which is `None` without fixed effects and for the other
        estimators. GLMs demean in every iteration and reuse the preconditioners
        in `preconditioner_cache`. The estimator rejects an unsupported `vcov` before
        fitting. The fitted models are constructed without the state that the
        options of `spec` omit.
        """
        ...


@dataclass(frozen=True)
class ModelEntry:
    """How to fit the models of one estimation method.

    `estimate_iv` and `estimate_quantile_process` replace `estimate` for an IV
    formula and for a quantile process. `model_classes` are the classes of the
    fitted models (see `estimation_method_of`). `estimator` is the name used in
    messages. With `demeans_batch`, the columns of all models of a batch are
    demeaned before the first one is fitted.
    """

    estimate: EstimatorCallable
    model_classes: tuple[type[Feols], ...]
    estimator: str
    options_cls: type[EstimationOptions] = EstimationOptions
    estimate_iv: EstimatorCallable | None = None
    estimate_quantile_process: EstimatorCallable | None = None
    demeans_batch: bool = False


MODEL_REGISTRY: dict[EstimationMethod, ModelEntry] = {
    "feols": ModelEntry(
        estimate=estimate_ols,
        estimate_iv=estimate_iv,
        model_classes=(Feols, Feiv),
        estimator="OLS",
        demeans_batch=True,
    ),
    "fepois": ModelEntry(
        estimate=partial(estimate_glm, Fepois),
        model_classes=(Fepois,),
        estimator="Poisson regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-logit": ModelEntry(
        estimate=partial(estimate_glm, Felogit),
        model_classes=(Felogit,),
        estimator="logit regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-probit": ModelEntry(
        estimate=partial(estimate_glm, Feprobit),
        model_classes=(Feprobit,),
        estimator="probit regression",
        options_cls=GlmEstimationOptions,
    ),
    "feglm-gaussian": ModelEntry(
        estimate=partial(estimate_glm, Fegaussian),
        model_classes=(Fegaussian,),
        estimator="Gaussian GLM regression",
        options_cls=GlmEstimationOptions,
    ),
    "quantreg": ModelEntry(
        estimate=estimate_quantile,
        estimate_quantile_process=estimate_quantile_process,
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
    """One formula to fit on one sample, with everything the runner needs.

    `data` holds the rows of `sample_split`.
    """

    method: EstimationMethod
    estimate: EstimatorCallable
    formula: Formula
    data: pd.DataFrame
    options: EstimationOptions
    sample_split: SampleSplit | None
    quantile_process: QuantileProcess | None = None

    @property
    def n_models(self) -> int:
        """One, or one per distinct quantile of a quantile process."""
        if self.quantile_process is None:
            return 1
        return len(set(self.quantile_process.quantiles))
