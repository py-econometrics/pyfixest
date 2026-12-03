from typing import Any, Literal, get_args

PredictionType = Literal["response", "link"]
VcovTypeOptions = Literal["iid", "hetero", "HC1", "HC2", "HC3", "NW", "DK", "nid"]
VcovFamilyOptions = Literal["iid", "hetero", "HAC", "CRV", "nid"]
HeteroVcovTypeOptions = Literal["hetero", "HC1", "HC2", "HC3"]
HacVcovTypeOptions = Literal["NW", "DK"]
WeightsTypeOptions = Literal["aweights", "fweights"]
FixedRmOptions = Literal["singleton", "none"]
DropStageOptions = Literal[
    "missing", "infinite", "zero_weight", "singleton", "separation"
]
FamilyOptions = Literal["logit", "probit", "gaussian", "poisson"]
# Internal dispatch key for the model registry, not a user option; kept here so
# config.py and plan_.py can share it without an import cycle.
EstimationMethod = Literal[
    "feols",
    "fepois",
    "feglm-logit",
    "feglm-probit",
    "feglm-gaussian",
    "quantreg",
]
SolverOptions = Literal[
    "np.linalg.lstsq",
    "np.linalg.solve",
    "scipy.linalg.solve",
    "scipy.sparse.linalg.lsqr",
]
PredictionErrorOptions = Literal["prediction"]
QuantregMethodOptions = Literal["fn", "pfn"]
QuantregMultiOptions = Literal["cfm1", "cfm2"]
WaldDistributionOptions = Literal["F", "chi2"]
InferenceType = Literal["regular", "simult", "savi"]


def _validate_literal_argument(arg: Any, literal: Any, *, name: str) -> None:
    """Raise ``ValueError`` if ``arg`` is not one of the values in ``literal``.

    Parameters
    ----------
    arg : Any
        Value to validate.
    literal : Any
        ``Literal[...]`` annotation defining the allowed values.
    name : str
        Public keyword name used in the error message.

    Raises
    ------
    TypeError
        If ``literal`` has no ``Literal`` arguments.
    ValueError
        If ``arg`` is not among the allowed values.
    """
    valid_types = get_args(literal)

    if len(valid_types) < 1:
        raise TypeError(
            f"{literal} must be a Literal[...] type argument with at least one type"
        )

    if arg not in valid_types:
        raise ValueError(f"{name} must be one of {valid_types}; got {arg!r}.")


KFixefOptions = Literal["none", "full", "nonnested"]
GDfOptions = Literal["min", "conventional"]
