# pf.get_worker_panel()

Access as `pf.get_worker_panel(...)` after `import pyfixest as pf`.

``` python
pf.get_worker_panel(N_workers=500, N_firms=50, N_years=11, seed=42)
```

Generate a worker-firm panel dataset with two-way fixed effects.

Inspired by Abowd, Kramarz & Margolis (1999). Workers switch firms with ~20 % probability each year. Both worker and firm fixed effects contribute to wages.

## Quick example

``` python
import pyfixest as pf

data = pf.get_worker_panel(N_workers=80, N_firms=15, N_years=6, seed=42)

# two-way worker and firm fixed effects, as in AKM
fit = pf.feols("log_wage ~ experience + tenure | worker_id + firm_id", data)
fit.summary()
```

    ###

    Estimation:  OLS
    Dep. var.: log_wage, Fixed effects: worker_id+firm_id
    sample: None = all
    Inference:  iid
    Observations:  480

    | Coefficient   |   Estimate |   Std. Error |   t value |   Pr(>|t|) |   2.5% |   97.5% |
    |:--------------|-----------:|-------------:|----------:|-----------:|-------:|--------:|
    | experience    |      0.017 |        0.005 |     3.155 |      0.002 |  0.006 |   0.027 |
    | tenure        |      0.003 |        0.009 |     0.356 |      0.722 | -0.014 |   0.021 |
    ---
    RMSE: 0.183 R2: 0.853 R2 Within: 0.04 

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| N_workers | int | Number of workers. Default is 500. | `500` |
| N_firms | int | Number of firms. Default is 50. | `50` |
| N_years | int | Number of years in the panel (starting from 2000). Default is 11. | `11` |
| seed | int | Random seed for reproducibility. Default is 42. | `42` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | A `DataFrame` with `N_workers * N_years` rows containing panel identifiers (`worker_id`, `firm_id`, `year`), dependent variable `log_wage`, regressors (`experience`, `tenure`, `female`), and true simulated fixed effects (`worker_fe`, `firm_fe`) for comparison with recovered estimates after normalization. |

## Examples

The true effects are returned as the columns `worker_fe` and `firm_fe`, so estimates can be compared against them.

## See Also

[Example data](../reference-guide/example-data.llms.md) : Dataset chooser and key variables. [feols()](../reference/estimation.api.feols.feols.llms.md) : Estimate fixed-effect models. [OLS and fixed effects tutorial](../tutorials/ols-fixed-effects.llms.md) : Estimation and interpretation.
