from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Protocol, TypeAlias

if TYPE_CHECKING:
    from pyfixest.estimation.internals.model_state import VcovSpec
    from pyfixest.estimation.models.feols_ import Feols


class FittedModel(Protocol):
    """Interface expected by the estimation pipeline."""

    _X_is_empty: bool

    def prepare_model_matrix(self) -> object:
        """Build and store the model matrix from the formula and data."""
        ...

    def _validate_response(self) -> None:
        """Check that the dependent variable is valid for this estimator."""
        ...

    def get_fit(self) -> object:
        """Estimate the model parameters."""
        ...

    def _publish_fit_statistics(self) -> None:
        """Compute and store the model's fit statistics."""
        ...

    def _check_vcov_support(self, spec: VcovSpec) -> None:
        """Reject a variance estimator the model cannot compute."""
        ...

    def _vcov_from_spec(self, spec: VcovSpec) -> object:
        """Compute the variance-covariance matrix for `spec`."""
        ...

    def get_inference(self) -> object:
        """Compute standard errors, test statistics, p-values, and confidence intervals."""
        ...

    def _finalize_fit(self) -> None:
        """Run any estimator-specific steps after inference."""
        ...

    def _iter_fitted_models(self) -> Iterable[Feols]:
        """Yield each fitted model produced by this fit."""
        ...


ModelFactory: TypeAlias = Callable[..., FittedModel]
