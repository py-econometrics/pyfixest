from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    DroppedRowCounts,
)
from tests._capability_fits import capability_fit


@pytest.mark.parametrize(
    ("weights_type", "expected_n_obs"),
    [
        (None, 3),
        ("aweights", 3),
        ("fweights", 6.0),
    ],
    ids=["unweighted", "aweights", "fweights"],
)
def test_estimation_sample_counts_frequency_weights(
    weights_type, expected_n_obs
) -> None:
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 4.0],
            "x": [1.0, np.nan, 2.0, np.nan, 3.0],
            "weight": [1.0, 10.0, 2.0, 10.0, 3.0],
        }
    )
    fit = pf.feols(
        "y ~ x",
        data,
        weights="weight" if weights_type else None,
        weights_type=weights_type or "aweights",
    )
    sample_info = fit.sample_info

    assert sample_info.n_rows == 3
    assert sample_info.n_obs == expected_n_obs
    assert type(sample_info.n_obs) is type(expected_n_obs)
    assert sample_info.dropped_row_index == frozenset({1, 3})
    assert sample_info.dropped_by_stage == DroppedRowCounts(missing=2)
    with pytest.raises(FrozenInstanceError):
        sample_info.n_rows = 0  # type: ignore[misc]


_ALL_CAPABILITIES = frozenset(field.name for field in fields(Capabilities))


@pytest.mark.parametrize(
    "model,enabled",
    [
        ("feols", _ALL_CAPABILITIES),
        ("feols-iv", {"covariance_update", "hac_inference", "multiway_clustering"}),
        (
            "fepois",
            {
                "covariance_update",
                "crv3_inference",
                "hac_inference",
                "multiway_clustering",
                "prediction",
                "fixed_effect_recovery",
                "randomization_inference",
            },
        ),
        (
            "feglm-logit",
            {
                "covariance_update",
                "hac_inference",
                "multiway_clustering",
                "prediction",
                "fixed_effect_recovery",
            },
        ),
        ("quantreg", {"covariance_update", "prediction"}),
        ("did2s", set()),
        (
            "twfe",
            _ALL_CAPABILITIES
            - {
                "randomization_inference",
                "sherman_morrison_update",
                "anytime_valid_inference",
            },
        ),
        (
            "saturated",
            _ALL_CAPABILITIES
            - {
                "randomization_inference",
                "sherman_morrison_update",
                "anytime_valid_inference",
            },
        ),
    ],
)
def test_capabilities_by_model_class(model: str, enabled: set[str]) -> None:
    """Each model class declares exactly the listed capabilities."""
    expected = Capabilities(**{name: name in enabled for name in _ALL_CAPABILITIES})
    assert capability_fit(model).capabilities == expected
