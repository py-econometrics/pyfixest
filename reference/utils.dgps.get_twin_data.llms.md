# pf.get_twin_data()

Access as `pf.get_twin_data(...)` after `import pyfixest as pf`.

``` python
pf.get_twin_data(N_pairs=500, seed=42)
```

Generate twin study data for returns to education.

Inspired by Ashenfelter & Krueger (1994). Each twin pair shares an unobserved `ability` component. The true return to education is 0.08 log-points per year; naive OLS is biased upward because ability is correlated with both education and wages.

## Quick example

``` python
import pyfixest as pf

data = pf.get_twin_data()

# OLS is biased upward by ability; twin-pair fixed effects absorb shared ability.
# The third model adds experience as a regressor (true effect: 0.08).
pf.etable(
    [
        pf.feols("log_wage ~ educ", data),
        pf.feols("log_wage ~ educ | twin_pair_id", data),
        pf.feols("log_wage ~ educ + experience | twin_pair_id", data),
    ]
)
```

[TABLE]

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| N_pairs | int | Number of twin pairs. Total observations = 2 \* `N_pairs`. Default is 500. | `500` |
| seed | int | Random seed for reproducibility. Default is 42. | `42` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | 2 \* `N_pairs` rows: `twin_pair_id` groups each pair; `twin_id` is 1 or 2. `log_wage` is the outcome, `educ` the regressor of interest, and `experience` and `age` are additional regressors. `ability` is shared within pairs and included for inspecting the simulation; its omission confounds OLS. |

## See Also

[Example data](../reference-guide/example-data.llms.md) : Dataset chooser and key variables. [feols()](../reference/estimation.api.feols.feols.llms.md) : Estimate fixed-effect models. [OLS and fixed effects tutorial](../tutorials/ols-fixed-effects.llms.md) : Estimation and interpretation.
