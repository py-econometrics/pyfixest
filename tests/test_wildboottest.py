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


@pytest.fixture
def clustered_data():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"X1": rng.normal(size=120), "g": np.repeat(np.arange(30), 4)})
    data["Y"] = 0.13 * data["X1"] + rng.normal(size=120)
    return data


def _adjusted_pvalues(multcomp, models, reps=999):
    return multcomp(models, "X1", reps=reps, seed=1).iloc[-1].to_numpy(dtype=float)


@pytest.mark.parametrize("multcomp", [pf.rwolf, pf.wyoung])
@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "g"}])
def test_multcomp_shares_weights_when_samples_differ(clustered_data, multcomp, vcov):
    """Bootstrap weights follow the row or cluster, not its order in the sample.

    The second outcome repeats the first, except that its first cluster is
    missing. The reference gives that cluster zero influence instead of
    dropping it: the fits then have the same rows, so the draws align
    without any matching.
    """
    data = clustered_data
    data.loc[data["g"] == 0, ["Y", "X1"]] = 0.0
    data["Y2"] = data["Y"].where(data["g"] != 0)
    full = pf.feols("Y ~ X1 - 1", data, vcov=vcov)
    missing = pf.feols("Y2 ~ X1 - 1", data, vcov=vcov)

    # Zero rows change the t statistics only through a constant scale that
    # is common to the bootstrapped and the original statistic.
    single = _adjusted_pvalues(multcomp, [full])
    np.testing.assert_allclose(
        _adjusted_pvalues(multcomp, [full, missing]),
        np.repeat(single, 2),
        atol=0.02,
        err_msg="adjusted p-values",
    )


@pytest.mark.parametrize("vcov", ["hetero", {"CRV1": "g"}])
def test_multcomp_shares_weights_from_a_generator(clustered_data, vcov):
    """A generator as seed gives all models the draws of its integer seed."""
    fit = pf.feols("Y ~ X1", clustered_data, vcov=vcov)
    adjusted = pf.rwolf([fit, fit], "X1", reps=999, seed=np.random.default_rng(1))
    np.testing.assert_array_equal(
        adjusted.iloc[-1], np.repeat(_adjusted_pvalues(pf.rwolf, [fit]), 2)
    )


@pytest.mark.parametrize("multcomp", [pf.rwolf, pf.wyoung])
def test_multcomp_enumerates_union_of_clusters(clustered_data, multcomp):
    """Models with 5 and 4 clusters enumerate the 2**5 joint sign vectors."""
    data = clustered_data
    data["g"] = data["g"] % 5
    data["Y2"] = data["Y"].where(data["g"] != 0)
    models = pf.feols("sw(Y, Y2) ~ X1", data, vcov={"CRV1": "g"}).to_list()

    with pytest.warns(UserWarning, match=r"full_enumeration to True and reps = 32\."):
        joint = _adjusted_pvalues(multcomp, models)
    with pytest.warns(UserWarning, match="full_enumeration"):
        reverse = _adjusted_pvalues(multcomp, models[::-1])

    assert np.all((joint > 0) & (joint <= 1))
    np.testing.assert_array_equal(joint, reverse[::-1])
