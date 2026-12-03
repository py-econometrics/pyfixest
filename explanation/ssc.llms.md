# Small-sample corrections

How fixest and PyFixest adjust standard errors and degrees of freedom in finite samples.

This page documents how small-sample corrections work in `fixest` and how `pyfixest` implements them. The `fixest` R package provides various options for small-sample corrections, which its [vignette](https://cran.r-project.org/web/packages/fixest/vignettes/standard_errors.html) describes in detail.

In both `fixest` and `pyfixest`, small-sample corrections are controlled by the `ssc` function. In `pyfixest`, `ssc` accepts four arguments: `k_adj`, `G_adj`, `k_fixef` and `G_df`. The defaults are `pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True, G_df="min")`.

Based on these inputs, the adjusted variance-covariance matrix is computed as:

    vcov_adjusted = k_adj_val * G_adj_val * vcov

with

    k_adj_val = (N - 1) / (N - df_k)   if k_adj is True (N / (N - df_k) for heteroskedastic errors)
              = 1                      otherwise

    G_adj_val = G / (G - 1)            if G_adj is True and the errors are clustered or HAC
              = 1                      otherwise

Where:

- **`k_adj`**: Enables or disables the first scalar adjustment, `k_adj_val`.
- **`G_adj`**: Enables or disables the second scalar adjustment, `G_adj_val`. This argument only has an effect for clustered and HAC errors. It has no effect for IID or heteroskedastic errors.
- **`vcov`**: The unadjusted variance-covariance matrix.
- **`df_k`**: The number of estimated parameters considered in the first adjustment. Impacts `k_adj_val`.
- **`k_fixef`**: Determines how `df_k` is computed (how fixed effects are counted).
- **`G_df`**: Determines which `G` is used in `G_adj_val` (only relevant for multi-way clustering).
- **`G`**: The number of unique clusters. For HAC errors, `G` is the number of time periods. `G` is not used for IID or heteroskedastic errors.

Outside of this formula, we have **`df_t`**, which is the degrees of freedom used for p-values and confidence intervals:

- `df_t = N - df_k` for IID or heteroskedastic errors.
- `df_t = G - 1` for clustered errors.

------------------------------------------------------------------------

# Small-sample corrections

## `k_adj = True`

If `k_adj = True`, the adjustment factor is:

`k_adj_val = (N - 1) / (N - df_k)`

If `k_adj = False`, no adjustment is applied.

Note that for `k_adj = True` and heteroskedastic errors, the applied correction is `N / (N - df_k)`.

------------------------------------------------------------------------

## `k_fixef`

The `k_fixef` argument controls how fixed effects contribute to `df_k`, and thus to `k_adj_val`. It supports three options:

- **`"none"`**
- **`"full"`**
- **`"nonnested"`**

### `k_fixef = "none"`

Fixed effects are ignored when counting parameters:

- **Example**:
  - `Y ~ X1 | f1` → `k = 1`
  - `Y ~ X1 + X2 | f1` → `k = 2`

### `k_fixef = "full"`

Fixed effects are fully counted. For `n_fe` total fixed effects and each fixed effect `f_i`, we set `df_k = k + k_fe`,

- If there is **more than one** fixed effect, we drop one level from each fixed effects except the first (to avoid multicollinearity) `k_fe = sum_{i=1}^{n_fe} levels(f_i) - (n_fe - 1)`

- If there is **only one** fixed effect: `k_fe = sum_{i=1}^{n_fe} levels(f_i) = levels(f_1)`

### `k_fixef = "nonnested"`

Fixed effects may be **nested** within cluster variables (e.g., district fixed effects nested in state clusters). If `k_fixef = "nonnested"`, nested fixed effects do not count toward `k_fe`:

`k_fe = sum_{i=1}^{n_fe} levels(f_i) - k_fe_nested - (n_fe - 1)`

where `k_fe_nested` is the count of nested fixed effects. For cluster fixed effects, `k_fe_nested = G`, the number of clusters.

> ⚠️ *Note:* If you already subtracted a level from a nested fixed effect, you may need to add it back.

------------------------------------------------------------------------

## `G_adj`

This argument only has an effect for clustered and HAC errors.

If `G_adj = True`, we apply a second correction:

`G_adj_val = G / (G - 1)`

Where `G` is the number of clusters for clustered errors, or the number of time periods for HAC errors.

> *Tip:* If `G_adj = True` for IID errors, `G_df_val` defaults to `1`. For *heteroskedastic errors*, despite its name, `G_adj=True` will apply an adjustment of (N-1) / N, as there are \\G = N\\ singleton clusters. *Tip:* For IID and heteroskedastic errors, `G_adj` has no effect, so `G_adj_val = 1` whether `G_adj` is `True` or `False`. For heteroskedastic errors, only `k_adj` matters: `k_adj = True` applies `N / (N - df_k)`. For IID errors, `k_adj = True` applies `(N - 1) / (N - df_k)`.

------------------------------------------------------------------------

## `G_df`

Relevant only for **multi-way clustering**. Two-way clustering, for example, can be written as:

`vcov = ssc_A * vcov_A + ssc_B * vcov_B - ssc_AB * vcov_AB`

where `A` and `B` are clustering dimensions, with `G_AB > G_A > G_B`.

- If `G_df = "min"`, then G is set to the minimum value of `G_A`, `G_B`, and `G_AB`.
- If `G_df = "conventional"`, each clustering dimension uses its own cluster count (`G_A`, `G_B`, etc.) for its respective adjustment.

------------------------------------------------------------------------

# More on Inference

For computing critical values:

- **OLS and IV**: use t-statistics with `df_t = N - df_k` (non-clustered) or `df_t = G - 1` (clustered).
- **GLMs**: use z-statistics (normal approximation).

For multi-way clustering:

- **Two-way**: `df_t = min(G_1 - 1, G_2 - 1)`
- **Three-way**: `df_t = min(G_1 - 1, G_2 - 1, G_3 - 1)` *(not currently supported)*

See [this implementation](https://github.com/py-econometrics/pyfixest/blob/master/pyfixest/estimation/internals/vcov_utils.py) for details.

# In Code

All of the above logic is implemented in [`get_ssc()`](../reference/utils.utils.get_ssc.llms.md).
