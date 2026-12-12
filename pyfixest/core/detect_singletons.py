import numpy as np
from numpy.typing import NDArray

from pyfixest.core._core_impl import _detect_singletons_rs


def detect_singletons(ids: NDArray[np.integer]) -> NDArray[np.bool_]:
    r"""
    Detect singleton rows in fixed-effect level codes.

    A row is a singleton if its level in any fixed effect occurs only once
    among the remaining rows. Detection cascades across columns until no
    singletons remain.

    Parameters
    ----------
    ids : numpy.ndarray
        2D integer array of shape `(n_samples, n_fixed_effects)` with
        nonnegative fixed-effect level codes representable as `uint32`.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape `(n_samples,)`, `True` for singleton rows.

    Notes
    -----
    Levels are counted in physical rows even under frequency weights: a row
    with weight greater than one is still a singleton if it is alone in its
    level.

    Inputs are copied into a column-major `uint32` array internally, so
    callers do not need to match a specific memory layout.

    Examples
    --------
    Each row is an observation, each column a fixed effect. Only the last
    observation is alone in both of its levels.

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
