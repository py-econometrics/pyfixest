"""Reject a model that cannot be estimated, or a variance estimator it does not support."""

from __future__ import annotations

from typing import NoReturn

from pyfixest.demeaners import AnyDemeaner, LsmrDemeaner
from pyfixest.errors import EmptyEstimationSampleError, VcovTypeNotSupportedError
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    DroppedRowCounts,
    EstimationOptions,
    ModelDescription,
    VcovSpec,
)


def check_varying_slopes_support(demeaner: AnyDemeaner) -> None:
    """Reject demeaners that cannot absorb varying slopes."""
    if not isinstance(demeaner, LsmrDemeaner) or demeaner.backend != "within":
        raise ValueError(
            "Varying slopes such as `f1[z]` require "
            "`LsmrDemeaner(backend='within')`, the default demeaner."
        )


def raise_empty_sample(*, model_name: str, dropped: DroppedRowCounts) -> NoReturn:
    """Raise the error of a model without observations, with the reasons."""
    if dropped.total:
        stages = {
            "missing values": dropped.missing,
            "infinite values": dropped.infinite,
            "zero weights": dropped.zero_weight,
            "singleton fixed-effect levels": dropped.singleton,
            "separation": dropped.separation,
        }
        reasons = ", ".join(
            f"{reason}={count}" for reason, count in stages.items() if count
        )
        explanation = f"Filtering removed all {dropped.total} input rows ({reasons})."
        remedy = "Check these inputs before refitting."
    else:
        explanation = "The model received 0 input rows."
        remedy = "Pass data with observations for this model."
    raise EmptyEstimationSampleError(
        f"No observations are available for {model_name!r}. {explanation} {remedy}"
    )


def check_vcov_support(
    spec: VcovSpec,
    *,
    model: ModelDescription,
    options: EstimationOptions,
    capabilities: Capabilities,
    model_class: type,
) -> None:
    """Reject a variance estimator the model cannot compute.

    Reads no estimation results, so estimators run it before fitting.
    `model_class` names the model in the message about multiway clustering.
    """
    if spec.vcov_type_detail in ("HC2", "HC3"):
        if model.has_fixef:
            raise VcovTypeNotSupportedError(
                "The HC2 and HC3 variance estimators are not supported for models with fixed effects. "
                f"Got vcov={spec.vcov_type_detail!r}. Use an available variance estimator "
                "such as HC1 if appropriate."
            )
        if model.is_iv:
            raise VcovTypeNotSupportedError(
                "The HC2 and HC3 variance estimators are not supported for IV models. "
                f"Got vcov={spec.vcov_type_detail!r}. Use an available variance estimator "
                "such as HC1 if appropriate."
            )
    if spec.vcov_type == "CRV":
        if len(spec.clustervar) > 1 and not capabilities.multiway_clustering:
            raise NotImplementedError(
                f"Multiway clustering is not supported for {model_class.__name__} models. "
                f"Got vcov={spec.vcov_type_detail!r} with columns {spec.clustervar!r}."
            )
        if spec.vcov_type_detail == "CRV3" and not capabilities.crv3_inference:
            raise VcovTypeNotSupportedError(
                f"CRV3 inference is not supported for {describe_fits(model)}. "
                "Use CRV1 if it is appropriate for the sampling design."
            )
    if spec.vcov_type == "HAC":
        if not capabilities.hac_inference:
            raise NotImplementedError(
                f"HAC inference is not supported for {describe_fits(model)}. "
                f"Got vcov={spec.vcov_type_detail!r}. "
                "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
            )
        if options.has_weights and options.weights_type == "fweights":
            raise NotImplementedError(
                "HAC inference (NW, DK) is not supported with `weights_type='fweights'`. "
                f"Got vcov={spec.vcov_type_detail!r}."
            )
    if spec.vcov_type == "nid":
        raise NotImplementedError(
            "Only models of type Quantreg support a variance-covariance matrix of type 'nid'. "
            "Choose a covariance type supported by the fitted estimator. "
            "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
        )


def describe_fits(model: ModelDescription) -> str:
    """Name the kind of fit in messages about unsupported features."""
    features = []
    if model.is_iv:
        features.append("instruments")
    if model.parsed_formula.has_varying_slopes:
        features.append("varying slopes")
    estimator = f"'{model.method}' fits"
    return f"{estimator} with {' and '.join(features)}" if features else estimator
