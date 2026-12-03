# pf.get_motherhood_event_study_data()

Access as `pf.get_motherhood_event_study_data(...)` after `import pyfixest as pf`.

``` python
pf.get_motherhood_event_study_data(
    n_per_country=280,
    start_year=2000,
    end_year=2020,
    seed=2026,
)
```

Generate a fertility-timing panel for motherhood-penalty event studies.

The DGP encodes: - stronger post-birth penalties in DACH than in Scandinavia - endogenous fertility timing: slower career trajectories lead to earlier births - nontrivial share of never-treated units

## Quick example

``` python
import pyfixest as pf

data = pf.get_motherhood_event_study_data()
data.head()
```

|     | unit | country | region | year | g    | treat | rel_year | log_earnings |
|-----|------|---------|--------|------|------|-------|----------|--------------|
| 0   | 1    | DE      | DACH   | 2000 | 2006 | 0     | -6       | 9.871932     |
| 1   | 1    | DE      | DACH   | 2001 | 2006 | 0     | -5       | 9.799586     |
| 2   | 1    | DE      | DACH   | 2002 | 2006 | 0     | -4       | 9.826801     |
| 3   | 1    | DE      | DACH   | 2003 | 2006 | 0     | -3       | 9.897912     |
| 4   | 1    | DE      | DACH   | 2004 | 2006 | 0     | -2       | 9.837200     |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| n_per_country | int | Number of units per country. Default is 280. | `280` |
| start_year | int | First year in the panel. Default is 2000. | `2000` |
| end_year | int | Last year in the panel (inclusive). Default is 2020. | `2020` |
| seed | int | Random seed for reproducibility. Default is 2026. | `2026` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pd.DataFrame | A `DataFrame` with `6 * n_per_country * (end_year - start_year + 1)` rows containing panel unit (`unit`), `country`, `region` (`"DACH"` or `"Scandinavia"`), calendar `year`, first-birth cohort `g` (`0` for never-treated units), post-birth indicator `treat`, event time `rel_year` (`year - g`, or `-999` if never treated), and outcome `log_earnings`. Because fertility timing depends on each unit’s earnings trend, this dataset intentionally violates parallel trends. |

## Examples

`g` is the year of first birth and `rel_year` the event time. Never-treated units (no birth in the panel) are coded `g = 0` and `rel_year = -999`.

## See Also

[Example data](../reference-guide/example-data.llms.md) : Dataset chooser and key variables. [panelview()](../reference/did.visualize.panelview.llms.md) : Inspect the panel and treatment timing. [Difference-in-differences tutorial](../tutorials/difference-in-differences.llms.md) : Estimate and compare event-study models.
