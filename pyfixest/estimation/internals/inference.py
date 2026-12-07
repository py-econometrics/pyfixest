"""Compute the small-sample correction of a fitted model's variance estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyfixest.estimation.internals.literals import VcovFamilyOptions
from pyfixest.utils.utils import Ssc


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
