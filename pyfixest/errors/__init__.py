from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyfixest.estimation.formula.errors import (
        FactorEvaluationError as FactorEvaluationError,
    )
    from pyfixest.estimation.formula.errors import (
        FixedEffectEvaluationError as FixedEffectEvaluationError,
    )

# Loaded on first access: the formula module imports this module, so importing
# it here would be circular.
_FORMULA_MODULE_ERRORS = ("FactorEvaluationError", "FixedEffectEvaluationError")


def __getattr__(name: str) -> Any:
    if name in _FORMULA_MODULE_ERRORS:
        from pyfixest.estimation.formula import errors

        return getattr(errors, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_FORMULA_MODULE_ERRORS})


class FixedEffectInteractionError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class CovariateInteractionError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class DuplicateKeyError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class EndogVarsAsCovarsError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class InstrumentsAsCovarsError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class UnderDeterminedIVError(Exception):
    r"""
    The instrument block has fewer terms on its right-hand side than endogenous regressors.

    The formula parser counts terms on each side of `[endogenous ~ instruments]`
    before reading `data`. Supply at least as many instrument terms as
    endogenous regressors.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Instrumental variables](/tutorials/instrumental-variables.qmd) : IV formulas and identification.
    """

    pass


class IVIdentificationError(Exception):
    r"""
    The instruments do not identify an endogenous regressor.

    Raised when every term in the instrument block duplicates an exogenous
    regressor, when an endogenous regressor is a linear combination of the
    exogenous regressors and instruments, or when the instruments add no
    first-stage explanatory power after accounting for exogenous regressors
    and fixed effects.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Instrumental variables](/tutorials/instrumental-variables.qmd) : IV formulas and identification.
    """

    pass


class UnsupportedMultipleEstimationSyntax(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class VcovTypeNotSupportedError(Exception):
    r"""
    The requested variance estimator is not supported for this model.

    For example, `"HC2"` and `"HC3"` are unavailable with fixed effects or IV,
    `"CRV3"` is limited to select estimators, and `did2s()` rejects
    post-estimation `vcov()` updates. See
    [model support](/reference-guide/model-support.qmd) for allowed
    combinations.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Model support](/reference-guide/model-support.qmd) : Supported operations and variance estimators.
    """

    pass


class NanInClusterVarError(Exception):
    r"""
    A cluster variable contains missing values in the estimation sample.

    Drop or fill missing values in the cluster column before fitting with
    cluster-robust standard errors.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    """

    pass


class DepvarIsNotNumericError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class NonConvergenceError(Exception):
    r"""
    An iterative solver failed to converge.

    In `fepois()` and `feglm()`, check for separation or extreme regressor
    scales and adjust `iwls_maxiter` or `iwls_tol`. In linear models using
    `solver="scipy.sparse.linalg.lsqr"` or `fixef()`, check regressor scaling
    and collinearity, or adjust solver tolerances.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Choosing a demeaner backend](/how-to/demeaner-backends.qmd) : Demeaner tolerances and convergence.
    """

    pass


class MatrixNotFullRankError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class EmptyDesignMatrixError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class FeatureDeprecationError(Exception):
    """A removed method was called; the message names its replacement."""

    pass


class EmptyEstimationSampleError(ValueError):
    r"""
    No observations remain in the estimation sample after filtering.

    Missing or infinite values, zero observation weights, singletons, GLM
    separation, or sample splits can drop every row. The error message lists
    how many rows each stage dropped.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    """


class EmptyVcovError(Exception):
    r"""
    The fitted model has no variance-covariance matrix because it estimated no coefficients.

    Raised when the formula contains only fixed effects (such as `"Y ~ 1 | f1"`)
    or when every regressor is dropped as collinear. Add non-collinear
    regressors to compute standard errors and inference.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    """

    def __init__(
        self,
        message: str = (
            "This model has no variance-covariance matrix because it estimated "
            "no coefficients: its formula only demeans the dependent variable by "
            "fixed effects, such as 'Y ~ 1 | f1'. Add regressors to the formula to get "
            "standard errors and inference."
        ),
    ) -> None:
        super().__init__(message)


class MissingModelDataError(RuntimeError):
    r"""
    Required fitted-model state was dropped by `store_data=False` or `lean=True`.

    Refit with the retention options named in the error message. See
    [data retention](/reference-guide/model-retention.qmd) for which operations
    each option preserves.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    """


class FormulaSyntaxError(Exception):
    r"""
    The model formula cannot be parsed or uses unsupported syntax.

    Raised during formula parsing (bad separators, multiple instrument blocks,
    or unsupported stepwise combinations) and during model-matrix construction
    (unsupported fixed-effect expressions or categorical varying slopes).

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Supported model formulas.
    """

    pass


class PyfixestDeprecationWarning(FutureWarning):
    """A pyfixest feature is deprecated and will be removed in a future release.

    A `FutureWarning` subclass, so Python shows it by default in scripts and
    notebooks, and users can filter pyfixest's deprecations on their own.
    """


__all__ = [
    "CovariateInteractionError",
    "DepvarIsNotNumericError",
    "DuplicateKeyError",
    "EmptyDesignMatrixError",
    "EmptyEstimationSampleError",
    "EmptyVcovError",
    "EndogVarsAsCovarsError",
    "FeatureDeprecationError",
    "FixedEffectInteractionError",
    "FormulaSyntaxError",
    "IVIdentificationError",
    "InstrumentsAsCovarsError",
    "MatrixNotFullRankError",
    "MissingModelDataError",
    "NanInClusterVarError",
    "NonConvergenceError",
    "PyfixestDeprecationWarning",
    "UnderDeterminedIVError",
    "UnsupportedMultipleEstimationSyntax",
    "VcovTypeNotSupportedError",
]
