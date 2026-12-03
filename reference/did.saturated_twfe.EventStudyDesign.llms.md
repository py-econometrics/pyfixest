# EventStudyDesign

Import with `from pyfixest.did.saturated_twfe import EventStudyDesign`.

``` python
EventStudyDesign(*, yname, idname, tname, gname, att, cohort_event_times)
```

Event-study design a fitted event study was estimated on.

Published as `fit.event_study_design` by [event_study()](../reference/did.estimation.event_study.llms.md) with `estimator="saturated"`. It is the only record of the design the fitted model retains; the generic fitted-model classes carry no DiD state.

## Quick example

``` python
import pyfixest as pf

fit = pf.event_study(
    pf.get_motherhood_event_study_data(n_per_country=8, seed=2026),
    yname="log_earnings",
    idname="unit",
    tname="year",
    gname="g",
    estimator="saturated",
)
design = fit.event_study_design
design.gname, sorted(design.cohort_event_times)
```

    ('g',
     ['2005',
      '2006',
      '2007',
      '2008',
      '2009',
      '2010',
      '2011',
      '2012',
      '2013',
      '2014'])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| yname | str | Name of the outcome variable. | *required* |
| idname | str | Name of the unit identifier variable. | *required* |
| tname | str | Name of the calendar-period variable. | *required* |
| gname | str | Name of the variable holding the unit-specific period of initial treatment. | *required* |
| att | bool | The `att` argument passed to `event_study()`. | *required* |
| cohort_event_times | Mapping\[str, Mapping\[str, Any\]\] | Cohort-specific event-study curves, keyed by treatment cohort. Each value holds the tidy coefficient table of that cohort (`"est"`) and its event times (`"time"`). | *required* |

## See Also

[event_study()](../reference/did.estimation.event_study.llms.md) : Creates `fit.event_study_design` for saturated fits. [Saturated event-study results](../reference/did.saturated_twfe.SaturatedEventStudy.llms.md) : Aggregation and plotting operations.
