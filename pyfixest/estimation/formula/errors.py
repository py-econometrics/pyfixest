"""Errors raised when a formula cannot be evaluated on the data."""

from __future__ import annotations


class FactorEvaluationError(ValueError):
    """
    A term of the formula could not be evaluated on the data.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    """

    # Users import the class from `pyfixest.errors`; tracebacks name that path.
    __module__ = "pyfixest.errors"


class FixedEffectEvaluationError(FactorEvaluationError):
    r"""
    A fixed-effect column could not be encoded.

    Check that the column exists in `data` and keeps the same dtype when
    passed to `predict()`.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Supported model formulas.
    """

    __module__ = "pyfixest.errors"
