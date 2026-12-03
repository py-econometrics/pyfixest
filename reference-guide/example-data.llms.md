# Choose an example dataset

Simulated datasets for fixed effects, instrumental variables, panels, and event studies.

These helpers generate simulated datasets modeled on classic empirical settings. Pass `seed=` for reproducible draws, and see each generator’s reference page for its columns and data-generating process.

| Setting | Generator | Key variables and next step |
|----|----|----|
| OLS, fixed effects, IV, and Poisson | [`pf.get_data()`](../reference/utils.utils.get_data.llms.md) | `Y`, regressors `X1` and `X2`, fixed effects `f1` and `f2`, instruments, and observation weights; `model="Fepois"` generates a count dependent variable. Start with [OLS with fixed effects](../tutorials/ols-fixed-effects.llms.md). |
| IVF instrument and motherhood penalty | [`pf.get_ivf_data()`](../reference/utils.dgps.get_ivf_data.llms.md) | `earnings`, endogenous `num_children`, and instrument `ivf_success`; see the [IV tutorial](../tutorials/instrumental-variables.llms.md). |
| Bartik / shift-share IV | [`pf.get_bartik_data()`](../reference/utils.dgps.get_bartik_data.llms.md) | Stylized shift-share instrument, local outcomes, and regressors for IV examples. |
| Encouragement design and take-up | [`pf.get_encouragement_data()`](../reference/utils.dgps.get_encouragement_data.llms.md) | Treatment assignment, received treatment, outcome, and regressors. |
| Twin fixed effects and schooling | [`pf.get_twin_data()`](../reference/utils.dgps.get_twin_data.llms.md) | Twin-pair identifiers, schooling, experience, and earnings. |
| Worker–firm panel (AKM) | [`pf.get_worker_panel()`](../reference/utils.dgps.get_worker_panel.llms.md) | Worker, firm, and year identifiers with regressors and true simulated fixed effects. |
| Motherhood event study | [`pf.get_motherhood_event_study_data()`](../reference/utils.dgps.get_motherhood_event_study_data.llms.md) | Unit, period, cohort (`g=0` for never-treated), and event time (`rel_year=-999` for never-treated); see [difference-in-differences](../tutorials/difference-in-differences.llms.md). |

``` python
import pyfixest as pf

data = pf.get_data(N=100, seed=1234)
data.head()
```

|  | Y | Y2 | X1 | X2 | f1 | f2 | f3 | group_id | Z1 | Z2 | weights |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | NaN | 2.531185 | 1.0 | 0.457858 | 4.0 | 0.0 | 3.0 | 2.0 | 0.932380 | 2.753111 | 0.465047 |
| 1 | -5.068103 | 0.147681 | NaN | -4.998406 | 6.0 | 0.0 | 2.0 | 10.0 | NaN | -5.713190 | 0.356911 |
| 2 | 0.065818 | -7.992495 | 2.0 | 1.558480 | NaN | 2.0 | 3.0 | 9.0 | 2.849618 | 0.170273 | 0.368737 |
| 3 | 3.517276 | -3.558647 | 2.0 | 1.560402 | 2.0 | 3.0 | 4.0 | 18.0 | 1.204762 | 0.989260 | 0.967832 |
| 4 | -2.077909 | 7.086812 | 1.0 | -3.472232 | 6.0 | 0.0 | 0.0 | 16.0 | 1.508841 | -3.521845 | 0.991902 |

Missing values and singletons can drop rows from the estimation sample; inspect `fit.sample_info` to see how many rows were kept and why others were dropped.

See also [working with fitted models](../reference-guide/fitted-models.llms.md) and the [function reference](../reference/index.llms.md).
