from __future__ import annotations

from formulaic.errors import FactorEvaluationError


class FixedEffectEvaluationError(FactorEvaluationError):
    r"""
    A fixed-effect factor or encoding cannot be evaluated.

    Check that fixed-effect columns exist, their transformations evaluate, and
    their values support the requested encoding.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Supported model specifications.
    """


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
    The instrument block has fewer instruments than endogenous regressors.

    The formula parser counts the terms on each side of the instrument block
    before any data is read. Add instruments to the block until there are at
    least as many as endogenous regressors.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Instrumental variables](/tutorials/instrumental-variables.qmd) : IV formulas and identification.
    """

    pass


class IVIdentificationError(Exception):
    r"""
    The instruments do not identify an endogenous regressor.

    Check that the instrument block contains instruments, that each
    endogenous regressor is not a duplicate or transformation of an exogenous
    regressor, and that the instruments predict it after accounting for the
    exogenous regressors and fixed effects.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Instrumental variables](/tutorials/instrumental-variables.qmd) : IV formulas and identification.
    """

    pass


class UnsupportedMultipleEstimationSyntax(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class VcovTypeNotSupportedError(Exception):
    r"""
    The requested variance estimator is unavailable for this model.

    Choose a variance estimator supported by the fitted model and estimation
    path; the model-support guide lists the restrictions.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Model support](/reference-guide/model-support.qmd) : Supported operations and variance estimators for each model.
    """

    pass


class NanInClusterVarError(Exception):
    r"""
    A clustering variable contains missing values.

    Remove or resolve missing cluster identifiers in the estimation sample
    before requesting clustered standard errors.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    """

    pass


class DepvarIsNotNumericError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class NonConvergenceError(Exception):
    r"""
    The estimation algorithm failed to converge.

    Inspect the exception message, model identification, scaling, and the
    estimator-specific tolerance and iteration controls before refitting.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    """

    pass


class MatrixNotFullRankError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class EmptyDesignMatrixError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class FeatureDeprecationError(Exception):
    """Not raised by current pyfixest; kept so that existing imports work."""

    pass


class EmptyEstimationSampleError(ValueError):
    r"""
    No observations are available to fit a model.

    Filtering, such as dropping rows with missing values or singletons, can
    remove every input row. The message lists why rows were removed.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Data retention](/reference-guide/model-storage.qmd) : Sample information on fitted models.
    """


class EmptyVcovError(Exception):
    r"""
    The fit has no variance-covariance matrix because it estimated no coefficients.

    A formula that only demeans the dependent variable by fixed effects, such
    as `"Y ~ 1 | f1"`, has no coefficients to make inference on. Add regressors
    to the formula to get standard errors and inference.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    """

    def __init__(
        self,
        message: str = (
            "This model has no variance-covariance matrix because it estimated "
            "no coefficients: its formula only demeans the outcome by fixed "
            "effects, such as 'Y ~ 1 | f1'. Add regressors to the formula to get "
            "standard errors and inference."
        ),
    ) -> None:
        super().__init__(message)


class MissingModelDataError(RuntimeError):
    r"""
    Required fitted-model state was removed by the retention options.

    Refit with the data or intermediate state required by the requested
    operation. See [data retention](/reference-guide/model-storage.qmd) for
    `lean` and `store_data` restrictions.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    """


class FormulaSyntaxError(Exception):
    r"""
    The model formula cannot be parsed.

    Check the formula's separators, fixed effects, instrument block, stepwise
    operators, and dependent variables against the formula tutorial.

    See Also
    --------
    [Errors and troubleshooting](/reference-guide/errors.qmd) : Failure types and remedies.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Supported model specifications.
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
