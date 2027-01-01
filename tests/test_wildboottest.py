from __future__ import annotations

import numpy as np
import pandas as pd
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
    data["f1_group"] = data["f1"] // 5
    data["unused_category"] = pd.Categorical(
        data["f1"], categories=[-1, *sorted(data["f1"].dropna().unique())]
    )
    return data


# note - tests currently fail because of ssc adjustments
@pytest.mark.parametrize("fml", ["Y~X1", "Y~X1|f1", "Y~X1|f1+f2", "Y~X1|f1:f2"])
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


@pytest.mark.parametrize(
    "fml",
    [
        "Y~X1",
        "Y~X1|f1",
        "Y~X1|f1+f2",
        "Y~X1+Xc|f1",
        "Y~X1|f1:f2",
        "Y~X1|f1:f2+f3",
        "Y~X1+C(f1)|f1",
        "Y~X1|unused_category",
        "Y~X1|f1+f1_group",
        "Y~X1|f1+f1:f2",
        "Y~X1*X2|f1:f2+f1:f3",
    ],
)
def test_crv1_equivalence(data, fml):
    fixest = pf.feols(
        fml, data=data, vcov={"CRV1": "group_id"}, ssc=ssc(k_adj=False, G_adj=False)
    )
    tstat = fixest.tstat().xs("X1")
    boot_tstat = fixest.wildboottest(param="X1", reps=999, k_adj=False, G_adj=False)[
        "t value"
    ]

    np.testing.assert_allclose(tstat, boot_tstat)
