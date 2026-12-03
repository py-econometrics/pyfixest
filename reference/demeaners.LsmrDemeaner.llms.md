# LsmrDemeaner

Access as `pf.LsmrDemeaner` after `import pyfixest as pf`.

``` python
LsmrDemeaner(
    fixef_maxiter=1000,
    backend='within',
    precision='float64',
    device='auto',
    fixef_atol=1e-08,
    fixef_btol=1e-08,
    warn_on_cpu_fallback=True,
    preconditioner='auto',
    local_size=None,
)
```

Configure sparse LSMR demeaning of fixed effects.

Pass an instance via `demeaner=` to an estimation function. The default `"within"` demeaner backend solves a sparse least-squares system with modified LSMR and adaptive preconditioning. A single fixed effect without varying slopes uses MAP instead.

## Quick example

``` python
import pyfixest as pf

data = pf.get_data(seed=1234)
fit = pf.feols("Y ~ X1 | f1 + f2", data, demeaner=pf.LsmrDemeaner())
fit.tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%   | 97.5%    |
|-------------|-----------|------------|------------|-------------|--------|----------|
| Coefficient |           |            |            |             |        |          |
| X1          | -0.919255 | 0.059997   | -15.321564 | 0.0         | -1.037 | -0.80151 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| fixef_maxiter | int | Positive maximum number of iterations. Defaults to `1_000`. | `1000` |
| backend | ('within', 'torch') | Demeaner backend. Defaults to `"within"`. `"torch"` requires `pip install pyfixest[torch]`. Varying slopes such as `f1[z]` and `f1[[z]]` require `"within"`. | `"within"` |
| precision | ('float32', 'float64') | Floating-point precision for `"torch"` (default `"float64"`). Ignored by `"within"`, which always uses `float64`. An explicit `"mps"` device requires `"float32"`. | `"float32"` |
| device | ('auto', 'cpu', 'mps', 'cuda') | Device for `"torch"` (default `"auto"`, preferring CUDA, then MPS when `precision="float32"`, otherwise CPU). Ignored by `"within"`, which runs on CPU. | `"auto"` |
| fixef_atol | float | Absolute tolerance, strictly between 0 and 1 (default `1e-8`). See Notes. | `1e-08` |
| fixef_btol | float | Relative tolerance, strictly between 0 and 1 (default `1e-8`). See Notes. | `1e-08` |
| warn_on_cpu_fallback | bool | Validated and stored for backwards compatibility, but currently ignored by the `"torch"` demeaner backend: setting this to `False` does not suppress CPU-fallback warnings. Defaults to `True`. | `True` |
| preconditioner | ('auto', 'adaptive', 'off', 'additive', 'diagonal') | Preconditioner for the LSMR solve (default `"auto"`, which chooses `"adaptive"` for `"within"` and `"diagonal"` for `"torch"`). See Notes for the supported options and prebuilt [Preconditioner](../reference/core.demean.Preconditioner.llms.md) reuse. | `"auto"` |
| local_size | int or None | Reorthogonalization window for `"within"` (default `None` uses the solver default). A positive integer can help on ill-conditioned designs at the cost of extra memory. Ignored by `"torch"`. | `None` |

## Notes

Both demeaner backends receive `max(fixef_atol, fixef_btol)` as a single stopping tolerance. It controls solver convergence rather than the error in each demeaned value or derived statistic.

Preconditioner choices:

- `"auto"`: `"adaptive"` on `"within"`, `"diagonal"` on `"torch"`.
- `"adaptive"` (`"within"` only): starts with `"diagonal"` and escalates to `"additive"` (additive Schwarz) if convergence stalls.
- `"additive"` / `"off"` (`"within"` only): additive Schwarz or no preconditioning.
- `"diagonal"` (`"within"` and `"torch"`): Jacobi diagonal scaling.
- `Preconditioner` (`"within"` only): reuse `fit.preconditioner` from a previous fit with the same fixed-effect design and observation weights (raises `ValueError` on `"torch"`).

An incompatible preconditioner string warns at solve time and falls back to the backend default. Single fixed-effect fits use MAP and build no preconditioner. In `fepois()` and `feglm()`, IWLS reuses the initial preconditioner across iterations with updated working weights (and reuses the additive replacement if `"adaptive"` escalates).

## Examples

Inspect the preconditioner built for this two-way fixed-effect fit:

``` python
preconditioner = fit.preconditioner
preconditioner.config, preconditioner.nrows, preconditioner.ncols
```

    (<within._within.PreconditionerConfig.Adaptive at 0x7a0b77f87d00>, 60, 60)

## See Also

[MapDemeaner](../reference/demeaners.MapDemeaner.llms.md) : Alternating projections alternative. [Preconditioner](../reference/core.demean.Preconditioner.llms.md) : Inspect and reuse a built preconditioner. [Choosing a demeaner backend](../how-to/demeaner-backends.llms.md) : Demeaner backend performance, convergence, and reuse.
