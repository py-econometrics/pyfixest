# ObservationWeights

Import with `from pyfixest.estimation.state import ObservationWeights`.

``` python
ObservationWeights(*, values, weights_type)
```

Canonical observation weights retained by a fitted model.

Access as `fit.observation_weights`.

`values` are always user-scale weights; `None` means no weights. Observation counts, including the frequency-weight sum, live in `EstimationSample`.

## Quick example

``` python
import pyfixest as pf

fit = pf.feols("Y ~ X1", pf.get_data(), weights="weights")
fit.observation_weights.values[:3]
```

    array([0.99092854, 0.0211227 , 0.79081451])

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| values | NDArray\[np.float64\] or None | Flat, user-scale observation weights. `None` for an unweighted fit. | *required* |
| weights_type | str or None | `"aweights"` (analytic), `"fweights"` (frequency), or `None` for an unweighted fit. | *required* |

## Attributes

| Name | Description |
|----|----|
| [fit.observation_weights.is_weighted](#pyfixest.estimation.state.ObservationWeights.is_weighted) | Whether this state contains user-supplied observation weights. |

### fit.observation_weights.is_weighted

Access as `fit.observation_weights.is_weighted`.

`is_weighted`

Whether this state contains user-supplied observation weights.

## Methods

| Method | Purpose |
|----|----|
| [ObservationWeights.from_values()](#pyfixest.estimation.state.ObservationWeights.from_values) | Construct canonical weighted state from user-scale weights. |
| [ObservationWeights.unweighted()](#pyfixest.estimation.state.ObservationWeights.unweighted) | Construct the representation of an unweighted fit. |

### ObservationWeights.from_values()

Access as `ObservationWeights.from_values(...)`.

``` python
ObservationWeights.from_values(weights, *, weights_type)
```

Construct canonical weighted state from user-scale weights.

### ObservationWeights.unweighted()

Access as `ObservationWeights.unweighted(...)`.

``` python
ObservationWeights.unweighted()
```

Construct the representation of an unweighted fit.
