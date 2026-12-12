from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import pandas as pd

from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.estimation.config import EstimationConfig, QuantileProcess
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.literals import EstimationMethod, VcovTypeOptions
from pyfixest.estimation.internals.model_state import EstimationOptions, VcovSpec
from pyfixest.utils.dev_utils import (
    DataFrameType,
    _find_stack_level,
    _narwhals_to_pandas,
)
from pyfixest.utils.utils import Ssc


class _AllSampleSentinel:
    """Represent the full sample in legacy fitted-model metadata."""

    def __repr__(self) -> str:
        return "all"


_ALL_SAMPLE = _AllSampleSentinel()


def _resolve_ssc(ssc: Ssc | Mapping[str, Any] | None) -> Ssc:
    """Return the small-sample options as an `Ssc`, defaulting to `ssc()`."""
    if ssc is None:
        return Ssc()
    if isinstance(ssc, Ssc):
        return ssc
    if isinstance(ssc, Mapping):
        return Ssc.from_mapping(ssc)
    raise TypeError(f"ssc must be created with pf.ssc(); got {type(ssc).__name__}.")


def _resolve_vcov(
    vcov: str | dict[str, str] | None,
    vcov_kwargs: Mapping[str, str | int] | None,
) -> VcovSpec:
    """Parse the requested variance estimator before any model is fitted."""
    return VcovSpec.from_user_input(
        "iid" if vcov is None else vcov, vcov_kwargs=vcov_kwargs
    )


def _warn_argument_without_effect(*, function: str, argument: str) -> None:
    """Warn that a deprecated argument of an estimation function is ignored."""
    warnings.warn(
        f"The `{argument}` argument of `{function}()` is deprecated, has no "
        "effect, and will be removed in a future release. Remove it from the call.",
        PyfixestDeprecationWarning,
        stacklevel=_find_stack_level(),
    )


def _bare_column_hint(name: str) -> str:
    """Return a hint when a column name carries a formula tilde, such as ``'~f1'``."""
    if name.startswith("~"):
        return f" Pass the bare column name, such as {name.lstrip('~').strip()!r}."
    return ""


def _resolve_drop_singletons(fixef_rm: object) -> bool:
    """Return whether `fixef_rm` asks to drop singleton fixed-effect levels."""
    if not isinstance(fixef_rm, str):
        raise TypeError(f"fixef_rm must be a string; got {fixef_rm!r}.")
    if fixef_rm not in ["none", "singleton"]:
        raise ValueError(
            f"fixef_rm must be either 'none' or 'singleton'; got {fixef_rm!r}."
        )
    return fixef_rm == "singleton"


def _validate_separation_check(separation_check: list[str]) -> None:
    """Check that `separation_check` is a list of `'fe'` or `'ir'` values."""
    if not isinstance(separation_check, list):
        raise TypeError(f"separation_check must be a list; got {separation_check!r}.")
    if not all(x in ["fe", "ir"] for x in separation_check):
        raise ValueError(
            "separation_check must be a list of strings containing 'fe' "
            f"and/or 'ir'; got {separation_check!r}."
        )


def estimation_config(
    method: EstimationMethod,
    fml: str,
    data: DataFrameType,
    vcov: VcovTypeOptions | dict[str, str] | None,
    vcov_kwargs: Mapping[str, str | int] | None,
    options: EstimationOptions,
    split: str | None,
    fsplit: str | None,
    quantile_process: QuantileProcess | None = None,
) -> EstimationConfig:
    """Validate shared inputs and build an `EstimationConfig`.

    Resolves `vcov` and `vcov_kwargs` into a `VcovSpec`, checks `fml`, `split`,
    `fsplit`, the columns named by the variance estimator, and the shared
    fields of `options` (`weights`, `weights_type`, `collin_tol`, `copy_data`,
    `store_data`, `lean`), then parses `fml` into model formulas. Column checks
    convert non-pandas `data` to pandas, while the returned `EstimationConfig`
    keeps `data` as given.

    Callers parse `fixef_rm` into `drop_singletons` and validate
    `separation_check` before building `options`, because `options` stores
    only `drop_singletons`, `feglm()` filters `"ir"` before constructing
    `options`, and `quantreg()` does not store `separation_check` on `options`.

    Parameters
    ----------
    method : EstimationMethod
        Key in `MODEL_REGISTRY` selecting the estimator's model class, such as
        `"feols"` or `"fepois"`.
    fml : str
        Formula passed to the estimation function.
    data : DataFrameType
        Input data table.
    vcov, vcov_kwargs
        Variance estimator and its keyword arguments.
    options : EstimationOptions
        Estimation options built by the caller.
    split, fsplit : str or None
        Column name for a sample split, if any.
    quantile_process : QuantileProcess or None
        Quantiles for a `quantreg()` call with several quantiles.

    Returns
    -------
    EstimationConfig
        Record passed to `run_estimation`.
    """
    vcov_spec = _resolve_vcov(vcov, vcov_kwargs)

    if not isinstance(fml, str):
        raise TypeError(
            f"fml must be a formula string such as 'y ~ x'; got {type(fml).__name__}."
        )
    columns = (
        data if isinstance(data, pd.DataFrame) else _narwhals_to_pandas(data)
    ).columns

    collin_tol = options.collin_tol
    if not isinstance(collin_tol, float):
        raise TypeError(f"collin_tol must be a float; got {collin_tol!r}.")
    if not 0 < collin_tol < 1:
        raise ValueError(
            f"collin_tol must be greater than 0 and less than 1; got {collin_tol!r}."
        )

    weights = options.weights
    if not (isinstance(weights, str) or weights is None):
        raise ValueError(f"weights must be a string or None; got weights={weights!r}.")
    if weights is not None and weights not in columns:
        raise ValueError(
            f"weights must be a column in data; got weights={weights!r}."
            + _bare_column_hint(weights)
        )

    for name, value in (
        ("copy_data", options.copy_data),
        ("store_data", options.store_data),
        ("lean", options.lean),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be True or False; got {value!r}.")

    if options.weights_type not in ["aweights", "fweights"]:
        raise ValueError(
            "weights_type must be 'aweights' (analytic weights) or "
            f"'fweights' (frequency weights); got {options.weights_type!r}."
        )

    if split is not None and not isinstance(split, str):
        raise TypeError(f"split must be a string or None; got {split!r}.")

    if fsplit is not None and not isinstance(fsplit, str):
        raise TypeError(f"fsplit must be a string or None; got {fsplit!r}.")

    if split is not None and fsplit is not None and split != fsplit:
        raise ValueError(
            f"Arguments split and fsplit are both specified, but not identical. "
            f"Got split={split!r} and fsplit={fsplit!r}. Supply one option or "
            "use the same column for both."
        )

    if isinstance(split, str) and split not in columns:
        raise KeyError(
            f"Column '{split}' not found in data. Pass an existing column to split."
            + _bare_column_hint(split)
        )

    if isinstance(fsplit, str) and fsplit not in columns:
        raise KeyError(
            f"Column '{fsplit}' not found in data. Pass an existing column to fsplit."
            + _bare_column_hint(fsplit)
        )

    for column in vcov_spec.clustervar:
        if column not in columns:
            raise ValueError(
                f"The variable {column!r} is not in the data. "
                "Pass an existing cluster variable, for example "
                f"vcov={{{vcov_spec.vcov_type_detail!r}: '<column>'}}."
                + _bare_column_hint(column)
            )
    for option, column in (
        ("time_id", vcov_spec.time_id),
        ("panel_id", vcov_spec.panel_id),
    ):
        if column is not None and column not in columns:
            raise ValueError(
                f"The variable {column!r} is not in the data. "
                f"Pass an existing column to {option} in vcov_kwargs."
                + _bare_column_hint(column)
            )

    return EstimationConfig(
        method=method,
        data=data,
        formulas=tuple(Formula.parse(fml)),
        options=options,
        vcov=vcov_spec,
        split=split,
        fsplit=fsplit,
        quantile_process=quantile_process,
    )
