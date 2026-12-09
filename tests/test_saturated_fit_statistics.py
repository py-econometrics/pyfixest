"""Saturated OLS fits have no residual degrees of freedom.

The coefficients are still identified, so the fit is preserved and the
adjusted R-squared measures -- which divide by the residual degrees of
freedom -- are undefined (NaN), matching base R ``lm``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf


@pytest.mark.parametrize("weights", [None, "w"])
def test_saturated_ols_adj_r2_is_nan(weights: str | None) -> None:
    data = pd.DataFrame({"y": [1.0, 3.0], "x": [0.0, 1.0], "w": [1.0, 2.0]})
    fit = pf.feols("y ~ x", data, weights=weights, ssc=pf.ssc(k_adj=False))
    np.testing.assert_allclose(fit.coef().to_numpy(), [1.0, 2.0])
    assert fit.fitstat.r2 == pytest.approx(1.0)
    assert np.isnan(fit.fitstat.adj_r2)


@pytest.mark.parametrize("weights", [None, "w"])
def test_saturated_fixed_effects_adj_r2_is_nan(weights: str | None) -> None:
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 4.0, 7.0],
            "x": [0.0, 1.0, 0.0, 1.0],
            "z": [0.0, 1.0, 1.0, 0.0],
            "g": [0, 0, 1, 1],
            "w": [1.0, 2.0, 1.0, 2.0],
        }
    )
    fit = pf.feols("y ~ x + z | g", data, weights=weights, ssc=pf.ssc(k_adj=False))
    np.testing.assert_allclose(fit.coef().to_numpy(), [2.0, -1.0])
    assert fit.fitstat.r2_within == pytest.approx(1.0)
    assert np.isnan(fit.fitstat.adj_r2)
    assert np.isnan(fit.fitstat.adj_r2_within)
