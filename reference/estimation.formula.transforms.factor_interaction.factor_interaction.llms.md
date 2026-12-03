# i()

Use `i(...)` inside a model formula.

``` python
i(data, var2=None, *, ref=None, ref2=None, bin=None, bin2=None)
```

Encode categorical regressors and interactions with `i()` in a model formula.

Write `i(...)` inside a formula passed to `pf.feols()` or another estimation function rather than calling `factor_interaction()` directly.

## Quick example

Create level indicators with an explicit reference level (see the [formula syntax tutorial](../tutorials/formula-syntax.llms.md) for event-study patterns):

``` python
import pyfixest as pf

data = pf.get_data(seed=1234)

fit = pf.feols("Y ~ i(f1, ref=0)", data)
fit.tidy().head()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|)  | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|--------------|-----------|-----------|
| Coefficient |           |            |           |              |           |           |
| Intercept   | -0.486859 | 0.319489   | -1.523869 | 1.278682e-01 | -1.113830 | 0.140112  |
| f1::1.0     | 2.544288  | 0.430799   | 5.905979  | 4.848718e-09 | 1.698881  | 3.389695  |
| f1::2.0     | -1.634681 | 0.451825   | -3.617948 | 3.123025e-04 | -2.521351 | -0.748011 |
| f1::3.0     | -0.463981 | 0.465731   | -0.996241 | 3.193818e-01 | -1.377939 | 0.449978  |
| f1::4.0     | -1.762712 | 0.455041   | -3.873741 | 1.143851e-04 | -2.655693 | -0.869731 |

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| data | array - like | Categorical variable to encode. | *required* |
| var2 | array - like | Optional second variable to interact with. A numeric or Boolean `var2` gives continuous slopes; any other `var2` is encoded categorically. Wrap a numeric or Boolean `var2` in `C()`, as in `i(f, C(k))`, to encode it categorically. | `None` |
| ref | Hashable | Reference level to drop from the first variable after any binning. Without an explicit reference, contrast coding depends on the intercept and whether an interaction is present. | `None` |
| ref2 | Hashable | Reference level to drop from a categorical `var2`, after any binning. Raises `ValueError` for a continuous `var2`. | `None` |
| bin | dict | Mapping `{new_level: [old_levels]}` combining levels in the first variable. Unlisted values stay unchanged; `ref` refers to the binned labels. | `None` |
| bin2 | dict | Same binning rule for a categorical `var2`. Raises `ValueError` for a continuous `var2`. | `None` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | FactorValues | Encoded categorical values for Formulaic model-matrix construction. |

## Examples

Interacting with a continuous variable gives level-specific slopes:

``` python
pf.feols("Y ~ i(f1, X2, ref=0)", data).tidy().head()
```

|             | Estimate  | Std. Error | t value   | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|-----------|-------------|-----------|-----------|
| Coefficient |           |            |           |             |           |           |
| Intercept   | -0.163916 | 0.071887   | -2.280195 | 0.022813    | -0.304987 | -0.022844 |
| f1::1.0:X2  | -0.118795 | 0.096590   | -1.229891 | 0.219037    | -0.308346 | 0.070755  |
| f1::2.0:X2  | -0.193556 | 0.106548   | -1.816610 | 0.069586    | -0.402647 | 0.015535  |
| f1::3.0:X2  | -0.173543 | 0.114664   | -1.513488 | 0.130482    | -0.398562 | 0.051476  |
| f1::4.0:X2  | -0.055993 | 0.108040   | -0.518260 | 0.604395    | -0.268012 | 0.156027  |

Categorical interactions can specify reference levels on both variables:

``` python
# C() marks the numeric column as categorical.
data["group"] = data["f2"] % 2
pf.feols("Y ~ i(X1, C(group), ref=0, ref2=0)", data).tidy()
```

|  | Estimate | Std. Error | t value | Pr(\>\|t\|) | 2.5% | 97.5% |
|----|----|----|----|----|----|----|
| Coefficient |  |  |  |  |  |  |
| Intercept | 0.278954 | 0.086022 | 3.242828 | 0.001223 | 0.110149 | 0.447759 |
| X1::1.0:group::1.0 | -0.586833 | 0.191887 | -3.058227 | 0.002286 | -0.963381 | -0.210284 |
| X1::2.0:group::1.0 | -1.781340 | 0.189193 | -9.415446 | 0.000000 | -2.152604 | -1.410076 |

Bin the first variable before constructing indicators:

``` python
pf.feols("Y ~ i(X1, ref='low', bin={'low': [0, 1]})", data).tidy()
```

|             | Estimate  | Std. Error | t value    | Pr(\>\|t\|) | 2.5%      | 97.5%     |
|-------------|-----------|------------|------------|-------------|-----------|-----------|
| Coefficient |           |            |            |             |           |           |
| Intercept   | 0.416467  | 0.085667   | 4.861487   | 0.000001    | 0.248360  | 0.584575  |
| X1::2.0     | -1.554722 | 0.145073   | -10.716801 | 0.000000    | -1.839406 | -1.270037 |

## Notes

Generated column names follow the pattern:

    i(f1)            -> f1::<level>
    i(f1, X2)        -> f1::<level>:X2
    i(f1, C(f2))     -> f1::<level>:f2::<level>

Passing `ref` or `ref2` drops those reference levels before estimation; otherwise, the intercept and collinearity checks determine which level or interaction is omitted.

## See Also

[pf.iplot()](../reference/report.iplot.llms.md) : Plot coefficients created by `i()`. [Formula syntax](../tutorials/formula-syntax.llms.md) : Indicator references, interactions, and event studies. [create_model_matrix()](../reference/estimation.formula.model_matrix.create_model_matrix.llms.md) : Inspect materialized coefficient columns.
