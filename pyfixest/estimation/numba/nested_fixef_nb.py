import numba as nb
import numpy as np


@nb.njit(parallel=True)
def _count_fixef_fully_nested_all(
    all_fixef_array: np.ndarray,
    cluster_colnames: np.ndarray,
    cluster_data: np.ndarray,
    fe_data: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Identify fixed effects fully nested within any cluster variable.

    Parameters
    ----------
    all_fixef_array : numpy.ndarray
        1D array of fixed-effect names.
    cluster_colnames : numpy.ndarray
        1D array of cluster variable names.
    cluster_data : numpy.ndarray
        2D array of cluster variable values, one column per cluster variable.
    fe_data : numpy.ndarray
        2D array of fixed-effect level codes, one column per fixed effect.

    Returns
    -------
    k_fe_nested : numpy.ndarray
        Boolean array of shape `(all_fixef_array.size,)`, `True` for fixed
        effects fully nested within at least one cluster variable.
    n_fe_fully_nested : int
        Count of fixed effects fully nested within at least one cluster variable.
    """
    k_fe_nested_flag = np.zeros(all_fixef_array.size, dtype=np.bool_)
    n_fe_fully_nested = 0

    for fi in nb.prange(all_fixef_array.size):  # ty: ignore[not-iterable]
        this_fe_name = all_fixef_array[fi]

        found_in_cluster = False
        for col_i in range(cluster_colnames.size):
            if this_fe_name == cluster_colnames[col_i]:
                found_in_cluster = True
                k_fe_nested_flag[fi] = True
                n_fe_fully_nested += 1
                break

        if not found_in_cluster:
            for col_j in range(cluster_colnames.size):
                clusters_col = cluster_data[:, col_j]
                fe_col = fe_data[:, fi]
                is_fully_nested = _count_fixef_fully_nested(clusters_col, fe_col)
                if is_fully_nested:
                    k_fe_nested_flag[fi] = True
                    n_fe_fully_nested += 1
                    break

    return k_fe_nested_flag, n_fe_fully_nested


@nb.njit
def _count_fixef_fully_nested(clusters: np.ndarray, f: np.ndarray) -> bool:
    """Return whether a single fixed effect is fully nested within a cluster variable.

    Parameters
    ----------
    clusters : numpy.ndarray
        1D array of cluster assignments.
    f : numpy.ndarray
        1D array of fixed-effect level codes.

    Returns
    -------
    bool
        `True` if every level of `f` maps to a single cluster in `clusters`.
    """
    unique_vals = np.unique(f)
    n_unique_vals = len(unique_vals)
    counts = 0
    for val in unique_vals:
        mask = f == val
        distinct_clusters = np.unique(clusters[mask])
        if len(distinct_clusters) == 1:
            counts += 1
    is_fe_nested = counts == n_unique_vals

    return is_fe_nested
