"""Compute the small-sample correction of a fitted model's variance estimator."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyfixest.core.nested_fixed_effects import count_fixef_fully_nested_all
from pyfixest.errors import NanInClusterVarError
from pyfixest.estimation.internals.model_state import VcovSpec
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
    fixef: tuple[str, ...],
    fe: pd.DataFrame | np.ndarray | None,
    n_levels_by_fe: tuple[int, ...],
) -> ClusterPrep:
    """Build the integer cluster codes, the cluster counts, and the nested fixed-effect counts.

    `cluster_df` holds one column per cluster variable.
    """
    check_cluster_df(cluster_df=cluster_df)

    cluster_df, vcov_signs = prepare_multiway_clustering(cluster_df=cluster_df)

    G = count_clusters(cluster_df=cluster_df, G_df=ssc.G_df)

    cluster_arr_int = np.column_stack(
        [pd.factorize(cluster_df[col])[0] for col in cluster_df.columns]
    )

    k_fe_nested = 0
    n_fe_fully_nested = 0
    if fixef and ssc.k_fixef == "nonnested":
        if fe is None:
            raise ValueError(
                "ssc(k_fixef='nonnested') needs the fixed-effect values for "
                f"{list(fixef)!r} to find which fixed effects are nested in the "
                "clusters, but this fit did not keep them. "
                "Use ssc(k_fixef='full') or refit the model."
            )
        k_fe_nested_flag, n_fe_fully_nested = count_fixef_fully_nested_all(
            all_fixef_array=np.array(fixef, dtype=str),
            cluster_colnames=np.array(cluster_df.columns, dtype=str),
            cluster_data=cluster_arr_int.astype(np.uintp),
            fe_data=fe.to_numpy().astype(np.uintp)
            if isinstance(fe, pd.DataFrame)
            else fe.astype(np.uintp),
        )
        if n_fe_fully_nested > 0:
            k_fe_nested = int(np.sum(np.asarray(n_levels_by_fe)[k_fe_nested_flag]))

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
