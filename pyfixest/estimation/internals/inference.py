"""Compute the small-sample correction of a fitted model's variance estimator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import compress
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.estimation.internals.literals import (
    HacVcovTypeOptions,
    HeteroVcovTypeOptions,
    IidRuleOptions,
)
from pyfixest.estimation.internals.model_state import (
    FixedEffectCounts,
    SandwichComponents,
    VarianceCovariance,
    VcovSpec,
)
from pyfixest.estimation.internals.vcov_ import (
    jackknife_vcov,
    meat_crv1,
    meat_hac,
    meat_hetero,
    vcov_crv3_fast,
    vcov_iid_glm,
    vcov_iid_ols,
)
from pyfixest.estimation.internals.vcov_utils import (
    ClusterPrep,
    VcovTerm,
    combine_terms,
    prepare_cluster_state,
)
from pyfixest.utils.dev_utils import _narwhals_to_pandas
from pyfixest.utils.utils import DegreesOfFreedomCounts, Ssc, get_ssc


@dataclass(frozen=True, slots=True, kw_only=True)
class VcovColumns:
    """The estimation-sample columns a variance estimator names.

    Attributes
    ----------
    clusters : pd.DataFrame or None
        One column per cluster variable; ``None`` unless clustered.
    time : pd.Series or None
        The time variable of HAC inference.
    panel : pd.Series or None
        The panel variable of HAC inference; ``None`` for a single time
        series.
    """

    clusters: pd.DataFrame | None = None
    time: pd.Series | None = None
    panel: pd.Series | None = None


def vcov_columns(*, spec: VcovSpec, data: pd.DataFrame) -> VcovColumns:
    """Read the columns `spec` names from the estimation sample `data`."""
    if spec.vcov_type == "CRV":
        data_pandas = _narwhals_to_pandas(data)
        missing = [
            column for column in spec.clustervar if column not in data_pandas.columns
        ]
        if missing:
            raise ValueError(
                f"Cluster variables {missing!r} are absent from the model's estimation sample. "
                "Pass existing columns to vcov() or refit with those columns included."
            )
        return VcovColumns(clusters=data_pandas[list(spec.clustervar)])
    if spec.vcov_type == "HAC":
        for option, column in (("time_id", spec.time_id), ("panel_id", spec.panel_id)):
            if column is not None and column not in data.columns:
                raise ValueError(
                    f"vcov={spec.vcov_type_detail!r} uses {option}={column!r}, which is absent from "
                    "the model's estimation sample. Pass an existing column or refit with it included."
                )
        return VcovColumns(
            time=data[spec.time_id],
            panel=None if spec.panel_id is None else data[spec.panel_id],
        )
    return VcovColumns()


@dataclass(frozen=True, slots=True, kw_only=True)
class SandwichVcovInputs:
    """What the sandwich variance estimators read from an OLS, IV, or GLM fit.

    Attributes
    ----------
    sandwich : SandwichComponents
        Scores, Hessian, and bread of the fit.
    coefficients : NDArray[np.float64]
        Estimated coefficients, shape (k,).
    design : NDArray[np.float64]
        Demeaned design, shape (N, k), not multiplied by any weights. HC2 and
        HC3 take their leverage from it.
    iid_rule : IidRuleOptions
        The iid estimator: the bread times the residual variance, or the
        bread alone where the Hessian already carries the variance (GLMs).
    residuals : NDArray[np.float64]
        Residuals, read by the residual-variance rule only; empty under the
        bread rule. A Gaussian GLM passes its working residuals, which the
        identity link makes equal to the residuals.
    observation_weights : NDArray[np.float64] or None
        The user's observation weights.
    frequency_weighted : bool
        Whether the observation weights are frequency weights.
    normal_equation_weights : NDArray[np.float64] or None
        Row weights of the normal equations solved with `design`: the
        observation weights for OLS, the final IWLS weights for GLMs.
    response : NDArray[np.float64] or None
        Demeaned dependent variable where CRV3 has a closed form (OLS without
        fixed effects); ``None`` otherwise.
    leave_cluster_out : Callable or None
        Refits the model on the rows of a Boolean mask and returns its
        coefficients, for CRV3 without a closed form; ``None`` where the
        estimator supports no CRV3 inference.
    fixef_names : tuple[str, ...]
        Names of the model's fixed effects.
    fixef_codes : Callable
        Returns their integer codes, one column per fixed effect, or ``None``
        without fixed effects. Only clustered inference calls it: reading the
        codes copies them.
    fixef_counts : FixedEffectCounts
        Their level counts.
    """

    sandwich: SandwichComponents
    coefficients: NDArray[np.float64]
    design: NDArray[np.float64]
    iid_rule: IidRuleOptions
    residuals: NDArray[np.float64]
    observation_weights: NDArray[np.float64] | None
    frequency_weighted: bool
    normal_equation_weights: NDArray[np.float64] | None
    response: NDArray[np.float64] | None
    leave_cluster_out: Callable[[NDArray[np.bool_]], NDArray[np.float64]] | None
    fixef_names: tuple[str, ...]
    fixef_codes: Callable[[], pd.DataFrame | None]
    fixef_counts: FixedEffectCounts


def compute_variance_covariance(
    *,
    spec: VcovSpec,
    inputs: SandwichVcovInputs,
    counts: DegreesOfFreedomCounts,
    columns: VcovColumns,
    ssc_options: Ssc,
) -> VarianceCovariance:
    """Compute the variance-covariance matrix of the variance estimator `spec`.

    Every estimator follows the same three steps: small-sample factors, one
    unadjusted term per cluster combination, and their combination.

    Parameters
    ----------
    spec : VcovSpec
        The variance estimator.
    inputs : SandwichVcovInputs
        The fit's values the estimator reads.
    counts : DegreesOfFreedomCounts
        The model's observation, coefficient, and fixed-effect counts.
    columns : VcovColumns
        The estimation-sample columns `spec` names, from `vcov_columns`.
    ssc_options : Ssc
        The small-sample correction options.
    """
    if spec.vcov_type == "CRV":
        if columns.clusters is None:
            raise ValueError(
                "Clustered inference needs the cluster columns. "
                "Please report this pyfixest bug."
            )
        # Only level intercepts can be nested in clusters; every
        # varying-slope coefficient counts.
        has_intercept = inputs.fixef_counts.has_intercept_by_fe
        fixef_codes = inputs.fixef_codes()
        cluster = prepare_cluster_state(
            cluster_df=columns.clusters,
            ssc=ssc_options,
            fixef=tuple(compress(inputs.fixef_names, has_intercept)),
            fe=None if fixef_codes is None else fixef_codes.loc[:, list(has_intercept)],
            n_levels_by_fe=tuple(
                compress(inputs.fixef_counts.n_levels_by_fe, has_intercept)
            ),
        )
        correction = small_sample_correction(
            spec=spec, counts=counts, ssc_options=ssc_options, cluster=cluster
        )
        terms = [
            cluster_term(
                inputs=inputs,
                clustid=clustid,
                cluster_col=cluster_col,
                vcov_type_detail=spec.vcov_type_detail,
            )
            for clustid, cluster_col in cluster.dimensions()
        ]
    else:
        n_periods: int | None = None
        if spec.vcov_type == "iid":
            term = iid_term(inputs=inputs, N=counts.N)
        elif spec.vcov_type == "hetero":
            term = hetero_term(
                inputs=inputs,
                vcov_type_detail=cast(HeteroVcovTypeOptions, spec.vcov_type_detail),
            )
        elif spec.vcov_type == "HAC":
            if columns.time is None:
                raise ValueError(
                    "HAC inference needs the time column. "
                    "Please report this pyfixest bug."
                )
            term = hac_term(
                inputs=inputs, spec=spec, time=columns.time, panel=columns.panel
            )
            n_periods = np.unique(np.asarray(columns.time)).shape[0]
        else:
            raise ValueError(
                f"The variance estimator family {spec.vcov_type!r} has no "
                "sandwich estimator. Please report this pyfixest bug."
            )
        correction = small_sample_correction(
            spec=spec, counts=counts, ssc_options=ssc_options, n_periods=n_periods
        )
        terms = [term]
    term = combine_terms(terms=terms, ssc=correction.adj)

    return VarianceCovariance(
        vcov=term.vcov,
        meat=term.meat,
        ssc=correction.adj,
        df_k=correction.df_k,
        df_t=correction.df_t,
        spec=spec,
        G=correction.G,
    )


def sandwich_term(*, inputs: SandwichVcovInputs, meat: np.ndarray) -> VcovTerm:
    "Put `meat` between the fit's bread."
    bread = inputs.sandwich.bread
    return VcovTerm(vcov=bread @ meat @ bread, meat=meat)


def iid_term(*, inputs: SandwichVcovInputs, N: int | float) -> VcovTerm:
    "Compute the iid term by the fit's iid rule."
    bread = inputs.sandwich.bread
    if inputs.iid_rule == "bread":
        return VcovTerm(vcov=vcov_iid_glm(bread=bread), meat=None)
    vcov = vcov_iid_ols(
        residuals=inputs.residuals,
        bread=bread,
        N=N,
        weights=inputs.observation_weights,
    )
    return VcovTerm(vcov=vcov, meat=None)


def hetero_term(
    *, inputs: SandwichVcovInputs, vcov_type_detail: HeteroVcovTypeOptions
) -> VcovTerm:
    "Compute the HC1, HC2, or HC3 term."
    observation_weights = inputs.observation_weights
    meat = meat_hetero(
        sandwich=inputs.sandwich,
        X=inputs.design,
        frequency_weights=(
            observation_weights.reshape((-1, 1))
            if observation_weights is not None and inputs.frequency_weighted
            else None
        ),
        normal_equation_weights=inputs.normal_equation_weights,
        vcov_type_detail=vcov_type_detail,
    )
    return sandwich_term(inputs=inputs, meat=meat)


def hac_term(
    *,
    inputs: SandwichVcovInputs,
    spec: VcovSpec,
    time: pd.Series,
    panel: pd.Series | None,
) -> VcovTerm:
    "Compute the Newey-West or Driscoll-Kraay term after checking the time column."
    time_id, panel_id = spec.time_id, spec.panel_id
    detail = cast(HacVcovTypeOptions, spec.vcov_type_detail)
    try:
        sortable = np.issubdtype(time, np.number) or np.issubdtype(time, np.datetime64)
    except (TypeError, ValueError):
        sortable = False
    if not sortable:
        raise ValueError(
            f"vcov={detail!r} needs a numeric or datetime time_id column. "
            f"Column {time_id!r} has dtype {time.dtype}. Convert it to a "
            "chronologically ordered numeric or datetime column."
        )

    time_arr = time.to_numpy()
    panel_arr = panel.to_numpy() if panel is not None else None
    if panel_arr is None and detail == "NW":
        missing_time = int(pd.isna(time_arr).sum())
        if missing_time:
            raise ValueError(
                f"Time-series Newey-West inference found {missing_time} missing "
                f"values in time_id column {time_id!r} on the estimation sample. "
                "Supply a time value for every observation before refitting. "
                "See https://pyfixest.org/reference/estimation.models.feols_.Feols.vcov.html"
            )

    meat = meat_hac(
        scores=inputs.sandwich.scores,
        time_arr=time_arr,
        panel_arr=panel_arr,
        lag=spec.lag,
        vcov_type_detail=detail,
        time_id=time_id,
        panel_id=panel_id,
    )
    return sandwich_term(inputs=inputs, meat=meat)


def cluster_term(
    *,
    inputs: SandwichVcovInputs,
    clustid: np.ndarray,
    cluster_col: np.ndarray,
    vcov_type_detail: str,
) -> VcovTerm:
    "Compute the CRV1 or CRV3 term of one cluster combination."
    if vcov_type_detail == "CRV1":
        meat = meat_crv1(
            scores=inputs.sandwich.scores, clustid=clustid, cluster_col=cluster_col
        )
        return sandwich_term(inputs=inputs, meat=meat)

    if inputs.response is not None:
        vcov = vcov_crv3_fast(
            X=inputs.design,
            Y=inputs.response,
            weights=inputs.observation_weights,
            beta_hat=inputs.coefficients,
            clustid=clustid,
            cluster_col=cluster_col,
        )
        return VcovTerm(vcov=vcov, meat=None)

    if inputs.leave_cluster_out is None:
        raise ValueError(
            "CRV3 inference needs a refit of the model without each cluster. "
            "Please report this pyfixest bug."
        )
    beta_jack = np.zeros((len(clustid), inputs.coefficients.shape[0]))
    for ixg, g in enumerate(clustid):
        beta_jack[ixg, :] = inputs.leave_cluster_out(~np.equal(g, cluster_col))
    vcov = jackknife_vcov(beta_jack=beta_jack, beta_center=inputs.coefficients)
    return VcovTerm(vcov=vcov, meat=None)


@dataclass(frozen=True, slots=True, kw_only=True)
class VcovSmallSampleCorrection:
    """Small-sample correction of one variance-covariance matrix.

    Attributes
    ----------
    adj : NDArray[np.float64]
        Adjustment factor per variance-covariance term: one per cluster
        combination under clustering, negative for even-sized combinations,
        and a single factor otherwise.
    df_k : int
        Parameters counted by the ``k_adj`` adjustment.
    df_t : int or float
        Degrees of freedom of the t reference distribution.
    G : tuple[int, ...]
        Number of clusters per cluster combination; empty unless clustered.
    """

    adj: NDArray[np.float64]
    df_k: int
    df_t: int | float
    G: tuple[int, ...]


def small_sample_correction(
    *,
    spec: VcovSpec,
    counts: DegreesOfFreedomCounts,
    ssc_options: Ssc,
    cluster: ClusterPrep | None = None,
    n_periods: int | None = None,
) -> VcovSmallSampleCorrection:
    """Compute the small-sample correction of the variance estimator `spec`.

    Heteroskedasticity-robust and nid inference count each observation as a
    cluster, HAC inference each time period, and clustered inference corrects
    each cluster combination with its own count.

    Parameters
    ----------
    spec : VcovSpec
        The variance estimator.
    counts : DegreesOfFreedomCounts
        The model's observation, coefficient, and fixed-effect counts. Its
        cluster count and nested fixed-effect counts are set here.
    ssc_options : Ssc
        The small-sample correction options.
    cluster : ClusterPrep, optional
        The cluster state; required for clustered inference.
    n_periods : int, optional
        Number of time periods; required for HAC inference.
    """
    if spec.vcov_type == "CRV":
        if cluster is None:
            raise ValueError(
                "Clustered inference needs the cluster state to compute its "
                "small-sample correction. Please report this pyfixest bug."
            )
        adj = np.zeros(cluster.n_dimensions)
        df_t_by_dimension = np.zeros(cluster.n_dimensions)
        df_k = 0
        for x in range(cluster.n_dimensions):
            correction = get_ssc(
                ssc_options=ssc_options,
                counts=replace(
                    counts,
                    G=cluster.G[x],
                    k_fe_nested=cluster.k_fe_nested,
                    n_fe_fully_nested=cluster.n_fe_fully_nested,
                ),
                vcov_type="CRV",
            )
            adj[x] = correction.adj * cluster.vcov_signs[x]
            df_k = correction.df_k
            df_t_by_dimension[x] = correction.df_t
        return VcovSmallSampleCorrection(
            adj=adj,
            df_k=df_k,
            df_t=int(np.min(df_t_by_dimension)),
            G=tuple(int(g) for g in cluster.G),
        )

    G: int | float
    if spec.vcov_type == "iid":
        vcov_type, G = "iid", 1
    elif spec.vcov_type in ("hetero", "nid"):
        vcov_type, G = "hetero", counts.N
    elif spec.vcov_type == "HAC":
        if n_periods is None:
            raise ValueError(
                "HAC inference needs the number of time periods to compute its "
                "small-sample correction. Please report this pyfixest bug."
            )
        vcov_type, G = "HAC", n_periods
    else:
        raise ValueError(
            f"The variance estimator family {spec.vcov_type!r} has no small-sample "
            "correction. Please report this pyfixest bug."
        )
    correction = get_ssc(
        ssc_options=ssc_options, counts=replace(counts, G=G), vcov_type=vcov_type
    )
    return VcovSmallSampleCorrection(
        adj=np.array([correction.adj]),
        df_k=correction.df_k,
        df_t=correction.df_t,
        G=(),
    )
