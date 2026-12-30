"""Compute a fit's variance-covariance matrix and derive its coefficient table and Wald tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, compress
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.nested_fixed_effects import count_fixef_fully_nested_all
from pyfixest.errors import NanInClusterVarError
from pyfixest.estimation.internals.literals import (
    HacVcovTypeOptions,
    HeteroVcovTypeOptions,
    QuantregMethodOptions,
    VcovFamilyOptions,
    WaldDistributionOptions,
)
from pyfixest.estimation.internals.model_state import (
    CoefficientTable,
    EstimationSample,
    FirstStage,
    FixedEffectCounts,
    GlmWorkingState,
    ModelDescription,
    ObservationWeights,
    SandwichComponents,
    VarianceCovariance,
    VcovSpec,
    WaldTest,
    WithinIvData,
    WithinLinearData,
)
from pyfixest.estimation.internals.vcov_ import (
    jackknife_vcov,
    meat_crv1,
    meat_hac,
    meat_hetero,
    vcov_crv3_fast,
    vcov_iid_ols,
)
from pyfixest.estimation.internals.vcov_quantile_ import (
    vcov_crv1_qreg,
    vcov_hetero_qreg,
    vcov_iid_qreg,
    vcov_nid_qreg,
)
from pyfixest.estimation.internals.wald import wald_test
from pyfixest.utils.dev_utils import _narwhals_to_pandas
from pyfixest.utils.utils import Ssc

if TYPE_CHECKING:
    from pyfixest.estimation.internals.families import GlmFamily, InferenceDist
    from pyfixest.estimation.quantreg.frisch_newton_ip import QuantregSolution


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
class FixedEffectsWithIntercepts:
    """Fixed effects with level-specific intercepts.

    Only the intercepts enter the cluster nesting check. Varying-slope
    coefficients always count toward the degrees of freedom.

    Attributes
    ----------
    names : tuple[str, ...]
        Names of the fixed effects with level intercepts.
    n_levels : tuple[int, ...]
        Their level counts.
    codes : Callable
        Returns their integer codes, one column per fixed effect, or ``None``
        where the fit has none. Only ``ssc(k_fixef="nonnested")`` reads
        the codes because doing so copies them.
    """

    names: tuple[str, ...]
    n_levels: tuple[int, ...]
    codes: Callable[[], pd.DataFrame | None]


def fixed_effects_with_intercepts(
    *,
    names: tuple[str, ...],
    fixef_counts: FixedEffectCounts,
    fixed_effects: Callable[[], pd.DataFrame | None],
) -> FixedEffectsWithIntercepts | None:
    """Describe the fixed effects with level intercepts, which clusters can nest.

    `names` and the columns that `fixed_effects` returns cover every fixed
    effect, in the order of `fixef_counts`.
    """
    has_intercept = fixef_counts.has_intercept_by_fe
    if not any(has_intercept):
        return None

    def codes() -> pd.DataFrame | None:
        all_codes = fixed_effects()
        if all_codes is None:
            return None
        return all_codes.loc[:, list(has_intercept)]

    return FixedEffectsWithIntercepts(
        names=tuple(compress(names, has_intercept)),
        n_levels=tuple(compress(fixef_counts.n_levels_by_fe, has_intercept)),
        codes=codes,
    )


@dataclass(frozen=True, slots=True)
class BreadOnly:
    """Use the bread directly for iid inference."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidualVariance:
    """Scale the bread by the variance estimated from these residuals."""

    residuals: NDArray[np.float64]


LeaveClusterOut = Callable[[NDArray[np.bool_]], NDArray[np.float64]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ClosedFormCRV3:
    """Compute leave-one-cluster-out estimates from the OLS response and design."""

    response: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class RefitCRV3:
    """Refit on the rows selected by a Boolean mask and return the coefficients."""

    leave_cluster_out: LeaveClusterOut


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
        Demeaned design, shape (n_rows, k), not multiplied by any weights. HC2 and
        HC3 take their leverage from it, and closed-form CRV3 its
        leave-one-cluster-out estimates.
    iid : BreadOnly or ResidualVariance
        OLS, IV and Gaussian GLMs estimate a residual variance. Other
        GLMs use the bread directly.
    observation_weights : ObservationWeights
        The user's observation weights and their type.
    normal_equation_weights : NDArray[np.float64] or None
        Row weights of the normal equations solved with `design`: the
        observation weights for OLS, the final IWLS weights for GLMs.
    crv3 : ClosedFormCRV3 or RefitCRV3 or None
        Leave-one-cluster-out method, or ``None`` for unsupported fits.
    """

    sandwich: SandwichComponents
    coefficients: NDArray[np.float64]
    design: NDArray[np.float64]
    iid: BreadOnly | ResidualVariance
    observation_weights: ObservationWeights
    normal_equation_weights: NDArray[np.float64] | None
    crv3: ClosedFormCRV3 | RefitCRV3 | None


def linear_vcov_inputs(
    *,
    model: ModelDescription,
    within_data: WithinLinearData | WithinIvData,
    coefficients: NDArray[np.float64],
    residuals: NDArray[np.float64],
    sandwich: SandwichComponents,
    observation_weights: ObservationWeights,
    leave_cluster_out: LeaveClusterOut | None,
) -> SandwichVcovInputs:
    """State what the variance estimators read from an OLS or IV fit.

    `leave_cluster_out` is `None` for fits that do not support CRV3 inference.
    """
    crv3: ClosedFormCRV3 | RefitCRV3 | None = None
    if leave_cluster_out is not None:
        # Fixed effects would have to be demeaned again without the cluster.
        # The closed form holds for OLS only; IV fits do not support CRV3.
        crv3 = (
            RefitCRV3(leave_cluster_out=leave_cluster_out)
            if model.has_fixef
            else ClosedFormCRV3(response=within_data.response)
        )
    return SandwichVcovInputs(
        sandwich=sandwich,
        coefficients=coefficients,
        design=within_data.design,
        iid=ResidualVariance(residuals=residuals),
        observation_weights=observation_weights,
        normal_equation_weights=observation_weights.values,
        crv3=crv3,
    )


def glm_vcov_inputs(
    *,
    family: GlmFamily,
    working_state: GlmWorkingState,
    coefficients: NDArray[np.float64],
    sandwich: SandwichComponents,
    observation_weights: ObservationWeights,
    leave_cluster_out: LeaveClusterOut | None,
) -> SandwichVcovInputs:
    """State what the variance estimators read from the final IWLS iteration.

    `leave_cluster_out` is `None` for fits that do not support CRV3 inference.
    """
    return SandwichVcovInputs(
        sandwich=sandwich,
        coefficients=coefficients,
        design=working_state.design_within,
        # The identity link puts the working residuals in the units of the
        # dependent variable.
        iid=ResidualVariance(residuals=working_state.working_residuals)
        if family.name == "gaussian"
        else BreadOnly(),
        observation_weights=observation_weights,
        # They already contain the observation weights.
        normal_equation_weights=working_state.working_weights,
        crv3=None
        if leave_cluster_out is None
        else RefitCRV3(leave_cluster_out=leave_cluster_out),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantileVcovInputs:
    """What the quantile variance estimators read from a quantile regression fit.

    Attributes
    ----------
    design : NDArray[np.float64]
        Design matrix, shape (N, k).
    response : NDArray[np.float64]
        Dependent variable, shape (N,).
    residuals : NDArray[np.float64]
        Residuals at the fitted quantile.
    coefficients : NDArray[np.float64]
        Estimated coefficients, shape (k,).
    quantile : float
        The fitted quantile.
    n_rows : int
        Number of rows of the estimation sample.
    method : QuantregMethodOptions
        The solver, which decides how nid refits start.
    fit : Callable
        Solves the quantile regression of `response` on `design` at another
        quantile, for nid inference.
    """

    design: NDArray[np.float64]
    response: NDArray[np.float64]
    residuals: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    quantile: float
    n_rows: int
    method: QuantregMethodOptions
    fit: Callable[..., QuantregSolution]


VcovInputs = SandwichVcovInputs | QuantileVcovInputs


def compute_variance_covariance(
    *,
    spec: VcovSpec,
    inputs: VcovInputs,
    counts: DegreesOfFreedomCounts,
    columns: VcovColumns,
    fixef_with_intercepts: FixedEffectsWithIntercepts | None,
    ssc_options: Ssc,
) -> VarianceCovariance:
    """Compute the variance-covariance matrix of the variance estimator `spec`.

    Every estimator follows the same three steps: small-sample factors, one
    unadjusted term per cluster combination, and their combination.

    Parameters
    ----------
    spec : VcovSpec
        The variance estimator.
    inputs : SandwichVcovInputs or QuantileVcovInputs
        The fit's values the estimator reads; their type selects the
        estimator family.
    counts : DegreesOfFreedomCounts
        The model's observation, coefficient, and fixed-effect counts. The
        cluster and time-period counts are set here.
    columns : VcovColumns
        The estimation-sample columns `spec` names, from `vcov_columns`.
    fixef_with_intercepts : FixedEffectsWithIntercepts or None
        Fixed effects with level-specific intercepts, if any.
    ssc_options : Ssc
        The small-sample correction options.
    """
    G: tuple[int, ...] = ()
    if spec.vcov_type == "CRV":
        if columns.clusters is None:
            raise ValueError(
                "Clustered inference needs the cluster columns. "
                "Please report this pyfixest bug."
            )
        cluster = prepare_cluster_state(
            cluster_df=columns.clusters,
            ssc=ssc_options,
            fixef=fixef_with_intercepts,
        )
        G = tuple(int(g) for g in cluster.G)
        correction = get_ssc(
            ssc_options=ssc_options,
            counts=replace(
                counts,
                G=G,
                k_fe_nested=cluster.k_fe_nested,
                n_fe_fully_nested=cluster.n_fe_fully_nested,
            ),
            vcov_type=spec.vcov_type,
        )
        adj_factors = correction.adj * np.array(cluster.vcov_signs)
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
        time_periods: tuple[int, ...] = ()
        if isinstance(inputs, QuantileVcovInputs):
            term = quantile_term(inputs=inputs, vcov_type=spec.vcov_type)
        elif spec.vcov_type == "iid":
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
            time_periods = (np.unique(np.asarray(columns.time)).shape[0],)
            if time_periods[0] < 2:
                # One period leaves the Driscoll-Kraay score sum at zero and
                # df_t = 0 for every HAC estimator, whatever the ssc settings.
                raise ValueError(
                    f"vcov={spec.vcov_type_detail!r} requires at least two time "
                    "periods on the estimation sample; time_id column "
                    f"{spec.time_id!r} has {time_periods[0]}."
                )
        else:
            raise ValueError(
                f"The variance estimator family {spec.vcov_type!r} has no "
                "sandwich estimator. Please report this pyfixest bug."
            )
        correction = get_ssc(
            ssc_options=ssc_options,
            counts=replace(counts, G=time_periods),
            vcov_type=spec.vcov_type,
        )
        adj_factors = correction.adj
        terms = [term]
    term = combine_terms(terms=terms, ssc=adj_factors)

    return VarianceCovariance(
        vcov=term.vcov,
        meat=term.meat,
        ssc=adj_factors,
        df_k=correction.df_k,
        df_t=correction.df_t,
        spec=spec,
        G=G,
    )


def sandwich_term(*, inputs: SandwichVcovInputs, meat: np.ndarray) -> VcovTerm:
    "Put `meat` between the fit's bread."
    bread = inputs.sandwich.bread
    return VcovTerm(vcov=bread @ meat @ bread, meat=meat)


def iid_term(*, inputs: SandwichVcovInputs, N: int | float) -> VcovTerm:
    "Compute the iid term from the residual variance, or from the bread alone."
    bread = inputs.sandwich.bread
    if isinstance(inputs.iid, BreadOnly):
        return VcovTerm(vcov=bread, meat=None)
    vcov = vcov_iid_ols(
        residuals=inputs.iid.residuals,
        bread=bread,
        N=N,
        weights=inputs.observation_weights.values,
    )
    return VcovTerm(vcov=vcov, meat=None)


def hetero_term(
    *, inputs: SandwichVcovInputs, vcov_type_detail: HeteroVcovTypeOptions
) -> VcovTerm:
    "Compute the HC1, HC2, or HC3 term."
    observation_weights = inputs.observation_weights.values
    meat = meat_hetero(
        sandwich=inputs.sandwich,
        X=inputs.design,
        frequency_weights=(
            observation_weights.reshape((-1, 1))
            if observation_weights is not None
            and inputs.observation_weights.weights_type == "fweights"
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


def quantile_term(
    *, inputs: QuantileVcovInputs, vcov_type: VcovFamilyOptions
) -> VcovTerm:
    "Compute the iid, heteroskedasticity-robust, or nid quantile term."
    if vcov_type == "iid":
        vcov = vcov_iid_qreg(
            X=inputs.design,
            Y=inputs.response,
            u_hat=inputs.residuals,
            q=inputs.quantile,
            N=inputs.n_rows,
        )
    elif vcov_type == "hetero":
        vcov = vcov_hetero_qreg(
            X=inputs.design,
            Y=inputs.response,
            u_hat=inputs.residuals,
            q=inputs.quantile,
            N=inputs.n_rows,
        )
    elif vcov_type == "nid":
        vcov = vcov_nid_qreg(
            X=inputs.design,
            Y=inputs.response,
            beta_hat=inputs.coefficients,
            q=inputs.quantile,
            N=inputs.n_rows,
            method=inputs.method,
            fit=inputs.fit,
        )
    else:
        raise ValueError(
            f"The variance estimator family {vcov_type!r} has no quantile "
            "estimator. Please report this pyfixest bug."
        )
    return VcovTerm(vcov=vcov, meat=None)


def cluster_term(
    *,
    inputs: VcovInputs,
    clustid: np.ndarray,
    cluster_col: np.ndarray,
    vcov_type_detail: str,
) -> VcovTerm:
    "Compute the CRV1 or CRV3 term of one cluster combination."
    if isinstance(inputs, QuantileVcovInputs):
        if vcov_type_detail != "CRV1":
            raise ValueError(
                f"The variance estimator {vcov_type_detail!r} has no quantile "
                "estimator. Please report this pyfixest bug."
            )
        vcov = vcov_crv1_qreg(
            X=inputs.design,
            u_hat=inputs.residuals,
            q=inputs.quantile,
            clustid=clustid,
            cluster_col=cluster_col,
        )
        return VcovTerm(vcov=vcov, meat=None)

    if vcov_type_detail == "CRV1":
        meat = meat_crv1(
            scores=inputs.sandwich.scores, clustid=clustid, cluster_col=cluster_col
        )
        return sandwich_term(inputs=inputs, meat=meat)

    if isinstance(inputs.crv3, ClosedFormCRV3):
        vcov = vcov_crv3_fast(
            X=inputs.design,
            Y=inputs.crv3.response,
            weights=inputs.observation_weights.values,
            beta_hat=inputs.coefficients,
            clustid=clustid,
            cluster_col=cluster_col,
        )
        return VcovTerm(vcov=vcov, meat=None)

    if inputs.crv3 is None:
        raise ValueError(
            "CRV3 inference needs a leave-one-cluster-out method. "
            "Please report this pyfixest bug."
        )
    beta_jack = np.zeros((len(clustid), inputs.coefficients.shape[0]))
    for ixg, g in enumerate(clustid):
        beta_jack[ixg, :] = inputs.crv3.leave_cluster_out(cluster_col != g)
    vcov = jackknife_vcov(beta_jack=beta_jack, beta_center=inputs.coefficients)
    return VcovTerm(vcov=vcov, meat=None)


@dataclass(frozen=True, slots=True, kw_only=True)
class VcovTerm:
    """One unadjusted variance-covariance contribution and, for sandwich estimators, its meat.

    Attributes
    ----------
    vcov : np.ndarray
        Unadjusted variance-covariance contribution, shape (k, k). Equals ``bread @ meat @ bread``
        when ``meat`` is present.
    meat : np.ndarray or None
        Unadjusted meat, shape (k, k); ``None`` for estimators without a
        sandwich form (iid, jackknife CRV3, quantile regression).
    """

    vcov: np.ndarray
    meat: np.ndarray | None


def combine_terms(terms: Sequence[VcovTerm], ssc: np.ndarray) -> VcovTerm:
    """Sum the small-sample-adjusted terms, ``Σ ssc_x * term_x``.

    The meat is combined the same way when every term carries one, so the
    adjusted ``vcov`` stays ``bread @ meat @ bread``.
    """
    k = terms[0].vcov.shape[0]
    vcov = np.zeros((k, k))
    meat: np.ndarray | None = (
        None if any(term.meat is None for term in terms) else np.zeros((k, k))
    )
    for factor, term in zip(ssc, terms, strict=True):
        vcov += factor * term.vcov
        if meat is not None and term.meat is not None:
            meat += factor * term.meat
    return VcovTerm(vcov=vcov, meat=meat)


@dataclass
class ClusterPrep:
    "Precomputed cluster state shared across the CRV per-cluster loop."

    cluster_df: pd.DataFrame
    cluster_arr_int: np.ndarray
    G: list[int]
    vcov_signs: list[int]
    k_fe_nested: int
    n_fe_fully_nested: int

    @property
    def n_dimensions(self) -> int:
        "Number of nonempty cluster combinations: 2**n_clusters - 1."
        return self.cluster_df.shape[1]

    def dimensions(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        "Yield ``(clustid, cluster_col)`` for each cluster dimension."
        for x in range(self.n_dimensions):
            cluster_col = self.cluster_arr_int[:, x]
            yield np.unique(cluster_col), cluster_col


def prepare_cluster_state(
    *,
    cluster_df: pd.DataFrame,
    ssc: Ssc,
    fixef: FixedEffectsWithIntercepts | None,
) -> ClusterPrep:
    """Build the integer cluster codes, the cluster counts, and the nested fixed-effect counts.

    `cluster_df` holds one column per cluster variable.
    """
    check_cluster_df(cluster_df=cluster_df)
    check_cluster_counts(cluster_df=cluster_df)

    cluster_df, vcov_signs = prepare_multiway_clustering(cluster_df=cluster_df)

    G = count_clusters(cluster_df=cluster_df, G_df=ssc.G_df)

    cluster_arr_int = np.column_stack(
        [pd.factorize(cluster_df[col])[0] for col in cluster_df.columns]
    )

    k_fe_nested = 0
    n_fe_fully_nested = 0
    if fixef is not None and ssc.k_fixef == "nonnested":
        codes = fixef.codes()
        if codes is None:
            raise ValueError(
                "ssc(k_fixef='nonnested') needs the fixed-effect values for "
                f"{list(fixef.names)!r} to find which fixed effects are nested in the "
                "clusters, but this fit did not keep them. "
                "Use ssc(k_fixef='full') or refit the model."
            )
        k_fe_nested_flag, n_fe_fully_nested = count_fixef_fully_nested_all(
            all_fixef_array=np.array(fixef.names, dtype=str),
            cluster_colnames=np.array(cluster_df.columns, dtype=str),
            cluster_data=cluster_arr_int.astype(np.uintp),
            fe_data=codes.to_numpy().astype(np.uintp),
        )
        if n_fe_fully_nested > 0:
            k_fe_nested = int(np.sum(np.asarray(fixef.n_levels)[k_fe_nested_flag]))

    return ClusterPrep(
        cluster_df=cluster_df,
        cluster_arr_int=cluster_arr_int,
        G=G,
        vcov_signs=vcov_signs,
        k_fe_nested=k_fe_nested,
        n_fe_fully_nested=n_fe_fully_nested,
    )


def check_cluster_df(cluster_df: pd.DataFrame):
    "Raise when a cluster column has missing values."
    missing = cluster_df.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        columns = ", ".join(
            f"{column!r} ({count})" for column, count in missing.items()
        )
        raise NanInClusterVarError(
            f"Cluster-robust inference found missing values on the estimation sample "
            f"in {columns}. Check the cluster identifiers and refit with valid values."
        )


def check_cluster_counts(cluster_df: pd.DataFrame):
    """Raise when a cluster column has fewer than two clusters.

    With one cluster the score sum is zero by construction, so the
    cluster-robust variance is degenerate whatever the `ssc` settings.
    """
    for column in cluster_df.columns:
        n_clusters = cluster_df[column].nunique()
        if n_clusters < 2:
            raise ValueError(
                "Cluster-robust inference requires at least two clusters on the "
                f"estimation sample; cluster column {column!r} has {n_clusters}. "
                "Cluster by a variable with more levels or use vcov='hetero'."
            )


def count_clusters(cluster_df: pd.DataFrame, G_df: str) -> list[int]:
    "Count the clusters of each column; `G_df='min'` gives every column the smallest count."
    G = []
    for col in cluster_df.columns:
        G.append(cluster_df[col].nunique())

    if G_df == "min":
        G = [min(G)] * len(G)

    return G


def prepare_multiway_clustering(
    *, cluster_df: pd.DataFrame
) -> tuple[pd.DataFrame, list[int]]:
    """Build intersections for Cameron, Gelbach and Miller (2011).

    https://doi.org/10.1198/jbes.2010.07136
    Odd-sized subsets enter positively and even-sized subsets negatively.
    Factorize tuples so labels containing separators cannot collide.
    """
    cluster_df = cluster_df.copy()
    clustervar = list(cluster_df.columns)
    vcov_signs = [1] * len(clustervar)
    for size in range(2, len(clustervar) + 1):
        for columns in combinations(clustervar, size):
            cluster_df["+".join(columns)] = pd.factorize(
                pd.MultiIndex.from_frame(cluster_df[list(columns)])
            )[0]
            vcov_signs.append((-1) ** (size + 1))
    return cluster_df, vcov_signs


@dataclass(frozen=True, slots=True, kw_only=True)
class DegreesOfFreedomCounts:
    """Model counts that enter the small-sample correction.

    Attributes
    ----------
    N : int or float
        Number of observations (the frequency-weight sum under fweights).
    k : int
        Number of estimated coefficients, excluding fixed effects.
    k_fe : int
        Number of levels across the fixed effects with intercepts.
    n_fe : int
        Number of fixed effects with intercepts; ``Y ~ X | f1 + f2`` has two.
    k_fe_nested : int
        Fixed-effect levels nested within the cluster variables.
    n_fe_fully_nested : int
        Fixed effects fully nested within the cluster variables.
    k_slopes : int
        Number of varying-slope coefficients. They count under every
        ``k_fixef`` option, including ``"none"``.
    G : tuple[int, ...]
        Number of clusters per cluster combination under clustering, and
        ``(number of time periods,)`` for HAC. Empty for the other variance
        estimators, which do not use it.
    """

    N: int | float
    k: int
    k_fe: int
    n_fe: int
    k_fe_nested: int = 0
    n_fe_fully_nested: int = 0
    k_slopes: int = 0
    G: tuple[int, ...] = ()


def degrees_of_freedom_counts(
    *,
    sample_info: EstimationSample,
    fixef_counts: FixedEffectCounts,
    n_coefficients: int,
) -> DegreesOfFreedomCounts:
    """Bundle the model counts that enter get_ssc().

    The group counts and the nested fixed-effect counts depend on the
    variance estimator; `compute_variance_covariance` sets them.
    """
    return DegreesOfFreedomCounts(
        N=sample_info.n_obs,
        k=n_coefficients,
        k_fe=fixef_counts.n_levels,
        n_fe=fixef_counts.n_fixef,
        k_slopes=fixef_counts.n_slope_coefficients,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SmallSampleCorrection:
    """Result of `get_ssc()`.

    Attributes
    ----------
    adj : NDArray[np.float64]
        Adjustment factors that multiply the variance-covariance matrix: one
        per entry of the cluster counts `G` under clustering, and a single
        factor otherwise.
    df_k : int
        Parameters counted by the ``k_adj`` adjustment.
    df_t : int or float
        Degrees of freedom of the t reference distribution.
    """

    adj: NDArray[np.float64]
    df_k: int
    df_t: int | float


def get_ssc(
    ssc_options: Ssc,
    counts: DegreesOfFreedomCounts,
    *,
    vcov_type: VcovFamilyOptions,
) -> SmallSampleCorrection:
    """Compute the adjustment factors and the degrees of freedom.

    Parameters
    ----------
    ssc_options : Ssc
        The options created via the `ssc()` function.
    counts : DegreesOfFreedomCounts
        Observation, coefficient, fixed-effect, and cluster counts.
    vcov_type : VcovFamilyOptions
        Variance estimator kind: `iid`, `hetero`, `nid`, `HAC`, or `CRV`.
        `nid` is corrected like `hetero`. The t distribution uses
        `df_t = N - df_k` for `iid`, `hetero`, and `nid`, and
        `df_t = min(G) - 1` for `CRV` (G clusters) and `HAC` (G time periods).

    Returns
    -------
    SmallSampleCorrection
        Under multiway clustering the factors carry no sign: subtracting the
        even-sized cluster combinations is left to the caller.
    """
    N, k, k_fe, n_fe = counts.N, counts.k, counts.k_fe, counts.n_fe
    k_fe_nested, n_fe_fully_nested = counts.k_fe_nested, counts.n_fe_fully_nested
    G = np.asarray(counts.G)

    G_adj_value = np.ones(max(G.size, 1))
    adj_value = 1.0

    # see here for why:
    # https://github.com/lrberge/fixest/issues/554

    # subtract one for each fixed effect, except for the first
    k_fe_adj = k_fe - (n_fe - 1) if n_fe > 1 else k_fe

    if ssc_options.k_fixef == "none":
        df_k = k
    elif ssc_options.k_fixef == "nonnested":
        if n_fe == 0:
            df_k = k
        elif k_fe_nested == 0:
            df_k = k + k_fe_adj
        else:
            df_k = k + k_fe_adj - k_fe_nested + n_fe_fully_nested
    else:
        df_k = k + k_fe_adj if n_fe > 0 else k
    df_k += counts.k_slopes

    # hetero and nid count each observation as its own cluster, so G = N and
    # (N - 1) / (N - df_k) * N / (N - 1) = N / (N - df_k). Only k_adj turns this
    # factor off; G_adj has no effect on it.
    if ssc_options.k_adj:
        adj_value = (
            N / (N - df_k) if vcov_type in ["hetero", "nid"] else (N - 1) / (N - df_k)
        )

    if vcov_type in ["CRV", "HAC"] and ssc_options.G_adj:
        if np.any(G < 2):
            unit = "clusters" if vcov_type == "CRV" else "time periods"
            raise ValueError(
                f"The {vcov_type} small-sample correction requires at least two "
                f"{unit}; got {G[G < 2][0]}. Check the identifiers on the "
                "estimation sample."
            )
        G_adj_value = G / (G - 1)

    df_t = N - df_k if vcov_type in ["iid", "hetero", "nid"] else int(G.min()) - 1
    return SmallSampleCorrection(adj=adj_value * G_adj_value, df_k=df_k, df_t=df_t)


def coefficient_table(
    *,
    coefficients: NDArray[np.float64],
    variance_covariance: VarianceCovariance,
    inference_dist: InferenceDist,
    alpha: float,
) -> CoefficientTable:
    """Build the coefficient table under `variance_covariance`.

    Parameters
    ----------
    coefficients : NDArray[np.float64]
        Estimated coefficients, shape (k,).
    variance_covariance : VarianceCovariance
        Their variance-covariance matrix and the degrees of freedom of the
        t distribution.
    inference_dist : InferenceDist
        Reference distribution of the estimator's t statistics.
    alpha : float
        Significance level of the confidence intervals.
    """
    se = np.sqrt(np.diagonal(variance_covariance.vcov))
    tstat = coefficients / se
    pvalue = inference_dist.pvalue(tstat, variance_covariance.df_t)
    z_se = inference_dist.crit_val(alpha, variance_covariance.df_t) * se
    return CoefficientTable(
        estimate=coefficients,
        se=se,
        tstat=tstat,
        pvalue=pvalue,
        conf_int=np.array([coefficients - z_se, coefficients + z_se]),
        alpha=alpha,
    )


def wald_test_from_covariance(
    *,
    coefficients: NDArray[np.float64],
    variance_covariance: VarianceCovariance,
    counts: DegreesOfFreedomCounts,
    R: NDArray[np.float64],
    q: float | NDArray[np.float64] | None,
    distribution: WaldDistributionOptions,
) -> WaldTest:
    """Test `R @ coefficients = q` under `variance_covariance`.

    The denominator degrees of freedom of the F distribution are the number of
    clusters minus one under clustered inference, otherwise the observations
    minus the coefficients and fixed-effect levels.
    """
    if variance_covariance.spec.is_clustered:
        df2: int | float = min(variance_covariance.G) - 1
    else:
        df2 = counts.N - counts.k - counts.k_fe - counts.k_slopes
    return wald_test(
        beta_hat=coefficients,
        vcov=variance_covariance.vcov,
        R=R,
        q=q,
        df2=df2,
        distribution=distribution,
        vcov_type=variance_covariance.spec.vcov_type_detail,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class InferenceUpdate:
    """The inference components `vcov()` replaces on a fit.

    All of them are computed before any is assigned, so an update that fails
    leaves the fit unchanged.

    Attributes
    ----------
    variance_covariance : VarianceCovariance
        The variance-covariance matrix the other components are derived from.
    coeftable : CoefficientTable
        Coefficient table at the significance level 0.05.
    wald : WaldTest
        Joint test that every coefficient is zero.
    first_stage : FirstStage or None
        An IV fit's first stage under the same variance estimator; ``None``
        for other fits.
    """

    variance_covariance: VarianceCovariance
    coeftable: CoefficientTable
    wald: WaldTest
    first_stage: FirstStage | None = None


def compute_inference(
    spec: VcovSpec,
    *,
    inputs: VcovInputs,
    columns: VcovColumns,
    model: ModelDescription,
    sample_info: EstimationSample,
    fixef_counts: FixedEffectCounts,
    fixed_effect_codes: Callable[[], pd.DataFrame | None],
    ssc_options: Ssc,
) -> InferenceUpdate:
    """Compute the inference components of a model with coefficients under `spec`.

    Estimation and `vcov()` both call it. `columns` holds the columns that
    `spec` names, from `vcov_columns`. `fixed_effect_codes` returns the level
    of each row for every fixed effect; only clustered inference can read them,
    so fits without stored data can pass it too.
    """
    counts = degrees_of_freedom_counts(
        sample_info=sample_info,
        fixef_counts=fixef_counts,
        n_coefficients=len(inputs.coefficients),
    )
    return derive_inference(
        coefficients=inputs.coefficients,
        variance_covariance=compute_variance_covariance(
            spec=spec,
            inputs=inputs,
            counts=counts,
            columns=columns,
            fixef_with_intercepts=fixed_effects_with_intercepts(
                names=model.fixed_effects,
                fixef_counts=fixef_counts,
                fixed_effects=fixed_effect_codes,
            ),
            ssc_options=ssc_options,
        ),
        counts=counts,
        inference_dist=model.inference_dist,
    )


def derive_inference(
    *,
    coefficients: NDArray[np.float64],
    variance_covariance: VarianceCovariance,
    counts: DegreesOfFreedomCounts,
    inference_dist: InferenceDist,
) -> InferenceUpdate:
    """Derive the components that depend on `variance_covariance`.

    Parameters
    ----------
    coefficients : NDArray[np.float64]
        Estimated coefficients, shape (k,).
    variance_covariance : VarianceCovariance
        Their variance-covariance matrix, from `compute_variance_covariance`.
    counts : DegreesOfFreedomCounts
        The model's observation, coefficient, and fixed-effect counts.
    inference_dist : InferenceDist
        Reference distribution of the estimator's t statistics.
    """
    wald = wald_test_from_covariance(
        coefficients=coefficients,
        variance_covariance=variance_covariance,
        counts=counts,
        R=np.eye(coefficients.shape[0]),
        q=None,
        distribution="F",
    )
    return InferenceUpdate(
        variance_covariance=variance_covariance,
        coeftable=coefficient_table(
            coefficients=coefficients,
            variance_covariance=variance_covariance,
            inference_dist=inference_dist,
            alpha=0.05,
        ),
        wald=wald,
    )


def empty_inference(spec: VcovSpec) -> InferenceUpdate:
    """Return the inference of a fit without coefficients.

    Nothing is computed: the components record `spec` and are otherwise empty,
    and their degrees of freedom are NaN.
    """
    empty = np.empty(0)
    return InferenceUpdate(
        variance_covariance=VarianceCovariance(
            vcov=np.empty((0, 0)),
            meat=None,
            ssc=empty,
            df_k=0,
            df_t=np.nan,
            spec=spec,
            G=(),
        ),
        coeftable=CoefficientTable(
            estimate=empty,
            se=empty,
            tstat=empty,
            pvalue=empty,
            conf_int=np.empty((2, 0)),
            alpha=0.05,
        ),
        wald=WaldTest(
            stat=np.nan,
            pvalue=np.nan,
            df1=0,
            df2=np.nan,
            distribution="F",
            vcov_type=spec.vcov_type_detail,
            wald_statistic=np.nan,
            f_statistic=np.nan,
        ),
    )
