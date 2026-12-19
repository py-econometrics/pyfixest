"""Errors raised when a formula cannot be evaluated on the data."""

from __future__ import annotations

from formulaic.errors import FactorEvaluationError


class FixedEffectEvaluationError(FactorEvaluationError):
    r"""
    A fixed-effect column could not be encoded.

    Check that the column exists in `data`, does not have an `object` dtype
    (convert to `"string"` or categorical first), and keeps the same dtype
    when passed to `predict()`.

    See Also
    --------
    [Errors and remedies](/reference-guide/errors.qmd) : Common errors and fixes.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Supported model formulas.
    """

    # Users import the class from `pyfixest.errors`; tracebacks name that path.
    __module__ = "pyfixest.errors"
