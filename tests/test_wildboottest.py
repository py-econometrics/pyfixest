from __future__ import annotations

import numpy as np
import pytest

import pyfixest as pf
from pyfixest.utils.utils import get_data, ssc


@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "group_id"}])
@pytest.mark.parametrize("fml", ["Y ~ X1 + X2", "Y ~ sw(X1, X2)"])
def test_missing_param_is_rejected(vcov, fml):
    fit = pf.feols(fml, data=get_data(N=100, seed=9), vcov=vcov)
    with pytest.raises(ValueError, match=r"param.*coefficient"):
        fit.wildboottest(reps=9, seed=1)


@pytest.fixture
def data():
    data = get_data(N=2_000, seed=9)
    # collinear with the f1 fixed effects; the fit drops it
    data["Xc"] = data.groupby("f1")["X2"].transform("mean")
    return data


# note - tests currently fail because of ssc adjustments
@pytest.mark.parametrize("fml", ["Y~X1", "Y~X1|f1", "Y~X1|f1+f2"])
def test_hc_equivalence(data, fml):
    ssc = pf.ssc(k_adj=False, G_adj=False)
    # note: cannot turn of ssc for wildboottest HC
    fixest = pf.feols(fml=fml, data=data, ssc=ssc, vcov="hetero")
    tstat = fixest.tstat().xs("X1")
    boot = fixest.wildboottest(param="X1", reps=999)
    boot_tstat = boot["t value"]
    ssc = boot["ssc"]

    # cannot test for for equality because of ssc adjustments
    np.testing.assert_allclose(tstat / boot_tstat, np.sqrt(ssc))


@pytest.mark.parametrize("fml", ["Y~X1", "Y~X1|f1", "Y~X1|f1+f2", "Y~X1+Xc|f1"])
def test_crv1_equivalence(data, fml):
    fixest = pf.feols(
        fml, data=data, vcov={"CRV1": "group_id"}, ssc=ssc(k_adj=False, G_adj=False)
    )
    tstat = fixest.tstat().xs("X1")
    boot_tstat = fixest.wildboottest(param="X1", reps=999, k_adj=False, G_adj=False)[
        "t value"
    ]

    np.testing.assert_allclose(tstat, boot_tstat)


@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "group_id"}])
@pytest.mark.parametrize("fml", ["sw(Y, Y2) ~ X1", "Y ~ X1 + csw0(X2, f1)"])
def test_multiple_estimation_returns_one_row_per_model(data, vcov, fml):
    fits = pf.feols(fml, data=data, vcov=vcov)
    res = fits.wildboottest(param="X1", reps=99, seed=1)

    assert list(res.index) == list(fits.all_fitted_models)
    assert res.index.name == "fml"
    for key, fit in fits.all_fitted_models.items():
        expected = fit.wildboottest(param="X1", reps=99, seed=1)
        assert list(res.columns) == list(expected.index)
        row = res.loc[key]
        assert row["t value"] == pytest.approx(float(expected["t value"]))
        assert row["Pr(>|t|)"] == pytest.approx(float(expected["Pr(>|t|)"]))
        for column in ["param", "bootstrap_type", "inference", "impose_null", "ssc"]:
            assert row[column] == expected[column]
    assert res["t value"].dtype == np.float64
    assert res["Pr(>|t|)"].dtype == np.float64
