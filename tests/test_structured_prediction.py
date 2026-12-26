"""Predictions with XtX equal those from the dense design."""

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation.formula import structured_design

pytest.importorskip("XtX")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({"x": rng.normal(size=n), "k": rng.integers(0, 4, n)})
    df["g"] = rng.choice(list("abcd"), n)
    df["h"] = pd.Categorical(rng.choice(list("uvw"), n))
    df["dup"] = 2 * df["x"]
    df["w"] = rng.uniform(1, 2, n)
    df["y"] = df["x"] + (df["g"] == "a") + rng.normal(size=n)
    df["count"] = rng.poisson(np.exp(0.2 * df["x"]))
    return df


@pytest.fixture(scope="module")
def newdata(data):
    new = data.drop(columns=["y", "count"]).head(60).copy()
    new["h"] = new["h"].astype(object)
    new.index = new.index[::-1]
    new.iloc[1, new.columns.get_loc("x")] = np.nan
    new.iloc[2, new.columns.get_loc("g")] = "unseen"
    new.iloc[3, new.columns.get_loc("h")] = None
    return new


@pytest.mark.parametrize("se_fit", [False, True])
@pytest.mark.parametrize(
    "rhs", ["g", "x * g + h", "x + dup + g:h", "C(k) + np.exp(x)", "0 + C(k):x + g"]
)
def test_ols(data, newdata, rhs, se_fit, monkeypatch):
    fit = pf.feols(f"y ~ {rhs}", data)
    check(fit, newdata, monkeypatch, se_fit=se_fit)


def test_weights_and_poisson(data, newdata, monkeypatch):
    check(pf.feols("y ~ x * g", data, weights="w"), newdata, monkeypatch)
    check(pf.fepois("count ~ x * g", data), newdata, monkeypatch, type="response")


@pytest.mark.parametrize("rhs", ["x", "x + i(k)", "g + i(k, x)"])
def test_designs_left_dense(data, newdata, rhs, monkeypatch):
    check(pf.feols(f"y ~ {rhs}", data), newdata, monkeypatch, structured=False)


def check(fit, newdata, monkeypatch, *, structured=True, **kwargs):
    used = []
    original = structured_design.predict_structured

    def spy(*args, **kw):
        result = original(*args, **kw)
        used.append(result is not None)
        return result

    module = "pyfixest.estimation.models.feols_.predict_structured"
    with monkeypatch.context() as patch:
        patch.setattr(module, spy)
        actual = fit.predict(newdata=newdata, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(structured_design, "XtX", None)
        expected = fit.predict(newdata=newdata, **kwargs)
    assert used == [structured]
    assert np.isnan(expected).any()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
