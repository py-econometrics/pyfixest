"""Compute the small-sample correction of a fitted model's variance estimator."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from pyfixest.estimation.internals.model_state import VcovSpec
from pyfixest.estimation.internals.vcov_utils import ClusterPrep
from pyfixest.utils.utils import DegreesOfFreedomCounts, Ssc, get_ssc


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
