import numpy as np
from numpy.typing import NDArray

from pyfixest.core._core_impl import _detect_singletons_rs


def detect_singletons(ids: NDArray[np.integer]) -> NDArray[np.bool_]:
    r"""
    Detect singletons in a dataset.

    This function iterates over the columns of a 2D numpy array representing
    fixed effects to identify singletons.
    An observation is considered a singleton if it is the only one in its group
    (fixed effect identifier).

    Parameters
    ----------
    ids : np.ndarray
        A 2D numpy array representing fixed effects, with a shape of `(n_samples,
        n_features)`.
        Elements should be non-negative integers representing fixed effect identifiers.

    Returns
    -------
    numpy.ndarray
        A boolean array of shape `(n_samples,)`, indicating which observations have
        a singleton.

    Notes
    -----
    The algorithm iterates over columns to identify fixed effects. After each
    column is processed, it updates the record of non-singleton rows. This approach
    accounts for the possibility that removing an observation in one column can
    lead to the emergence of new singletons in subsequent columns.

    Groups are counted in physical rows, also under frequency weights: a row
    whose weight exceeds one is still a singleton if it is alone in its group.

    The wrapper converts integer inputs to a column-major uint32 working
    array internally. Callers do not need to choose an input memory layout.
    Use nonnegative identifiers representable as uint32.

    Examples
    --------
    Each row is an observation, each column a fixed effect. Only the last
    observation is alone in both of its groups.

    ```{python}
    import numpy as np
    from pyfixest.core.detect_singletons import detect_singletons

    ids = np.array([[0, 0], [0, 0], [1, 1], [1, 1], [2, 2]])
    detect_singletons(ids)
    ```

    Dropping a singleton can create new singletons, so detection cascades across
    columns. Here all observations are singletons.

    ```{python}
    detect_singletons(np.array([[0, 0], [0, 1], [1, 2], [2, 2]]))
    ```

    See Also
    --------
    [feols()](/reference/estimation.api.feols.feols.qmd) : Control singleton removal with `fixef_rm`.
    [ModelMatrix](/reference/estimation.state.ModelMatrix.qmd) : Inspect retained rows and dropped-row counts.
    """
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(
            f"detect_singletons() requires integer fixed-effect level codes; got {ids.dtype}. "
            "Encode each fixed-effect column before calling it."
        )

    # Convert to uint32 F-contiguous array for optimal performance
    # (matches numba implementation behavior)
    # Using empty((m,n)).T gives F-order (n,m) layout
    n, m = ids.shape
    out: NDArray[np.uint32] = np.empty((m, n), dtype=np.uint32).T
    out[:] = ids
    return _detect_singletons_rs(out)
