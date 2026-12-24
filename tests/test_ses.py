import numpy as np
import pandas as pd
import pytest

from pyfixest.estimation import feols, fepois
from pyfixest.utils.utils import get_data, ssc


@pytest.mark.parametrize("seed", [3212, 3213, 3214])
@pytest.mark.parametrize("N", [100, 400])
@pytest.mark.parametrize("beta_type", ["1", "2", "3"])
@pytest.mark.parametrize("error_type", ["1", "2", "3"])
@pytest.mark.parametrize("weights", [None, "weights"])
def test_HC1_vs_CRV1(N, seed, beta_type, error_type, weights):
    data = get_data(N=N, seed=seed, beta_type=beta_type, error_type=error_type).dropna()
    data["id"] = list(range(data.shape[0]))

    fit1 = feols(
        fml="Y~X1",
        data=data,
        vcov="HC1",
        ssc=ssc(k_adj=False, G_adj=False),
        weights=weights,
    )
    res_hc1 = fit1.tidy()

    fit2 = feols(
        fml="Y~X1",
        data=data,
        vcov={"CRV1": "id"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights=weights,
    )
    res_crv1 = fit2.tidy()

    _N = fit1.sample_info.n_obs
    _k = fit1._k

    k_adj = False
    G_adj = False

    adj1 = _N / (_N - 1)
    adj2 = (_N - 1) / (_N - _k)
    adj3 = _N / (_N - _k)
    if k_adj and G_adj:
        adj_factor = adj3
    elif k_adj and not G_adj:
        adj_factor = adj2
    elif not k_adj and G_adj:
        adj_factor = adj1
    elif not k_adj and not G_adj:
        adj_factor = 1

    if not np.allclose(res_hc1["t value"] * np.sqrt(adj_factor), res_crv1["t value"]):
        raise ValueError("HC1 and CRV1 t values are not the same.")

    if not np.allclose(
        fit1.variance_covariance.vcov / adj_factor, fit2.variance_covariance.vcov
    ):
        raise ValueError("HC1 and CRV1 vcov are not the same.")


@pytest.mark.parametrize("seed", [3212, 3213, 3214])
@pytest.mark.parametrize("N", [100, 400])
@pytest.mark.parametrize("beta_type", ["1", "2", "3"])
@pytest.mark.parametrize("error_type", ["1", "2", "3"])
@pytest.mark.parametrize("weights", [None, "weights"])
def test_HC3_vs_CRV3(N, seed, beta_type, error_type, weights):
    data = get_data(N=N, seed=seed, beta_type=beta_type, error_type=error_type).dropna()
    data["id"] = list(range(data.shape[0]))

    fit1 = feols(
        fml="Y~X1",
        data=data,
        vcov="HC3",
        ssc=ssc(k_adj=False, G_adj=False),
        weights=weights,
    )
    res_hc3 = fit1.tidy()

    fit2 = feols(
        fml="Y~X1",
        data=data,
        vcov={"CRV3": "id"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights=weights,
    )

    res_crv3 = fit1.tidy()

    _N = fit1.sample_info.n_obs
    _k = fit1._k

    k_adj = False
    G_adj = False

    adj1 = _N / (_N - 1)
    adj2 = (_N - 1) / (_N - _k)
    adj3 = _N / (_N - _k)
    if k_adj and G_adj:
        adj_factor = adj3
    elif k_adj and not G_adj:
        adj_factor = adj2
    elif not k_adj and G_adj:
        adj_factor = adj1
    elif not k_adj and not G_adj:
        adj_factor = 1

    if not np.allclose(res_hc3["t value"] * np.sqrt(adj_factor), res_crv3["t value"]):
        raise ValueError("HC3 and CRV3 t values are not the same.")

    if not np.allclose(
        fit1.variance_covariance.vcov / adj_factor, fit2.variance_covariance.vcov
    ):
        raise ValueError("HC1 and CRV1 vcov are not the same.")


@pytest.mark.extended
@pytest.mark.parametrize("seed", [3212])
@pytest.mark.parametrize("N", [100, 400])
@pytest.mark.parametrize("beta_type", ["1", "2", "3"])
@pytest.mark.parametrize("error_type", ["1", "2", "3"])
def test_CRV3_fixef(N, seed, beta_type, error_type):
    data = get_data(N=N, seed=seed, beta_type=beta_type, error_type=error_type).dropna()

    fit1 = feols(
        fml="Y~X1 + C(f2)",
        data=data,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
    )
    res_crv3a = fit1.tidy().reset_index().set_index("Coefficient").xs("X1")

    fit2 = feols(
        fml="Y~X1 | f2",
        data=data,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
    )
    res_crv3b = fit2.tidy()

    if not np.allclose(res_crv3a["Std. Error"], res_crv3b["Std. Error"]):
        raise ValueError("HC3 and CRV3 ses are not the same.")
    if not np.allclose(res_crv3a["t value"], res_crv3b["t value"]):
        raise ValueError("HC3 and CRV3 t values are not the same.")

    # with weights:
    fit3 = feols(
        fml="Y~X1 + C(f2)",
        data=data,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights="weights",
        weights_type="aweights",
    )

    fit4 = feols(
        fml="Y~X1 |f2",
        data=data,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights="weights",
        weights_type="aweights",
    )

    res_crv3c = fit3.tidy().reset_index().set_index("Coefficient").xs("X1")
    res_crv3d = fit4.tidy()

    if not np.allclose(res_crv3c["Std. Error"], res_crv3d["Std. Error"]):
        raise ValueError("HC3 and CRV3 ses with aweights and weights are not the same.")
    if not np.allclose(res_crv3c["t value"], res_crv3d["t value"]):
        raise ValueError(
            "HC3 and CRV3 t values with aweights and weights are not the same."
        )

    # fweights
    data2_w = (
        data[["Y", "X1", "f1"]]
        .groupby(["Y", "X1", "f1"])
        .size()
        .reset_index()
        .rename(columns={0: "count"})
    )
    fit5 = feols(
        fml="Y~X1 + C(f1)",
        data=data2_w,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights="count",
        weights_type="fweights",
    )
    fit6 = feols(
        fml="Y~X1 |f1",
        data=data2_w,
        vcov={"CRV3": "f1"},
        ssc=ssc(k_adj=False, G_adj=False),
        weights="count",
        weights_type="fweights",
    )

    res_crv3e = fit5.tidy().reset_index().set_index("Coefficient").xs("X1")
    res_crv3f = fit6.tidy()

    if not np.allclose(res_crv3e["Std. Error"], res_crv3f["Std. Error"]):
        raise ValueError("HC3 and CRV3 ses with fweights are not the same.")
    if not np.allclose(res_crv3e["t value"], res_crv3f["t value"]):
        raise ValueError("HC3 and CRV3 t values with fweights are not the same.")


@pytest.mark.parametrize("weights", [None, "weights"])
def test_crv3_poisson_fixef(weights):
    """CRV3 for `fepois` agrees between dummy-coded and absorbed fixed effects."""
    data = get_data(
        N=1000, seed=1234, beta_type="1", error_type="1", model="Fepois"
    ).dropna()
    # Keep f2 levels observed in more than one f1 cluster, so every
    # leave-one-cluster-out refit estimates the same dummy coefficients.
    clusters_per_level = data.groupby("f2")["f1"].nunique()
    data = data[data["f2"].isin(clusters_per_level[clusters_per_level > 1].index)]
    fit_kwargs = {
        "data": data,
        "vcov": {"CRV3": "f1"},
        "ssc": ssc(k_adj=False, G_adj=False),
        "weights": weights,
    }

    dummies = fepois("Y ~ X1 + C(f2)", **fit_kwargs).tidy().loc["X1"]
    absorbed = fepois("Y ~ X1 | f2", **fit_kwargs).tidy().loc["X1"]

    np.testing.assert_allclose(
        dummies[["Estimate", "Std. Error", "t value"]].to_numpy(dtype=float),
        absorbed[["Estimate", "Std. Error", "t value"]].to_numpy(dtype=float),
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    ("estimator", "fml"),
    [
        # one coefficient is left, which NumPy could broadcast to both
        (feols, "y ~ x + C(z) | f"),
        (feols, "y ~ C(z) + x + x2 | f"),
        (fepois, "y ~ x + C(z)"),
    ],
)
@pytest.mark.parametrize("vcov", [{"CRV3": "g"}, {"CRV3": "h + g"}])
def test_crv3_rejects_coefficients_a_refit_drops(estimator, fml, vcov):
    """CRV3 names a coefficient that only one cluster identifies and the cluster."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"g": np.repeat(list("abcdefghij"), 20)})
    data["h"] = np.tile(np.arange(4), 50)
    data["f"] = np.tile(np.arange(5), 40)
    data["x"] = rng.normal(size=200)
    data["x2"] = rng.normal(size=200)
    data["z"] = ((data["g"] == "d") & (data.index % 2 == 0)).astype(int)
    data["y"] = rng.poisson(np.exp(0.3 * data["x"] + data["z"]))
    fit = estimator(fml, data=data)
    se_iid = fit.se()

    match = r"refit without g=d does not identify 'C\(z\)\[T.1\]'\."
    with pytest.raises(ValueError, match=match):
        fit.vcov(vcov)
    # the failed update leaves the inference of the fit unchanged
    pd.testing.assert_series_equal(fit.se(), se_iid)


@pytest.mark.parametrize("change", ["added", "replaced", "reordered"])
def test_crv3_refit_coefficient_names(monkeypatch, change):
    """Reject extra names, including equal-length replacements, but allow reordering."""
    rng = np.random.default_rng(6)
    data = pd.DataFrame(
        {"g": np.repeat(np.arange(10), 20), "f": np.tile(np.arange(5), 40)}
    )
    data["wage"], data["other"] = rng.normal(1000, 300, size=(2, 200))
    data["y"] = 0.003 * data["wage"] + rng.normal(size=200)
    fit = feols("y ~ wage + other | f", data=data)
    se_iid = fit.se()
    original_refit = fit._leave_cluster_out_coefficients

    # Collinearity decisions near the tolerance can vary across platforms.
    # Simulate the inconsistent refit names directly, using real refit values.
    def refit(keep):
        coef = original_refit(keep)
        if change == "reordered":
            return coef.iloc[::-1]
        if not keep[0]:
            if change == "replaced":
                coef = coef.drop("other")
            coef = pd.concat([coef, pd.Series({"total": 0.1})])
        return coef

    if change == "reordered":
        expected = feols("y ~ wage + other | f", data=data, vcov={"CRV3": "g"})
        monkeypatch.setattr(fit, "_leave_cluster_out_coefficients", refit)
        fit.vcov({"CRV3": "g"})
        np.testing.assert_allclose(fit.se(), expected.se())
    else:
        monkeypatch.setattr(fit, "_leave_cluster_out_coefficients", refit)
        match = (
            r"refit without g=0 retains coefficients absent from the full fit: 'total'"
        )
        if change == "replaced":
            match = (
                r"refit without g=0 does not identify 'other'\. It also retains "
                r"coefficients absent from the full fit: 'total'"
            )
        with pytest.raises(ValueError, match=match):
            fit.vcov({"CRV3": "g"})
        pd.testing.assert_series_equal(fit.se(), se_iid)


def test_crv3_poisson_cluster_exclusive_dummy():
    """CRV3 for `fepois` rejects a dummy level confined to one cluster."""
    data = get_data(
        N=1000, seed=1234, beta_type="1", error_type="1", model="Fepois"
    ).dropna()
    clusters_per_level = data.groupby("f2")["f1"].nunique()
    assert (clusters_per_level == 1).any()

    with pytest.raises(ValueError, match=r"does not identify 'C\(f2\)\[T.30.0\]'"):
        fepois("Y ~ X1 + C(f2)", data=data, vcov={"CRV3": "f1"})
    # the absorbed level has no coefficient, and X1 stays identified
    absorbed = fepois("Y ~ X1 | f2", data=data, vcov={"CRV3": "f1"})
    assert np.isfinite(absorbed.se()["X1"])


@pytest.mark.parametrize("vcov", ["NW", "DK"])
def test_hac_rejects_fweights(vcov):
    """HAC does not support frequency weights."""
    data = get_data().dropna().reset_index(drop=True)
    data["t"] = np.arange(len(data))
    data["unit"] = np.repeat(np.arange(len(data) // 10 + 1), 10)[: len(data)]
    kwargs = {"time_id": "t", "lag": 2}
    if vcov == "DK":
        kwargs["panel_id"] = "unit"

    with pytest.raises(NotImplementedError, match="fweights"):
        feols(
            "Y ~ X1",
            data=data,
            vcov=vcov,
            vcov_kwargs=kwargs,
            weights="weights",
            weights_type="fweights",
        )

    # aweights remain supported
    feols(
        "Y ~ X1",
        data=data,
        vcov=vcov,
        vcov_kwargs=kwargs,
        weights="weights",
        weights_type="aweights",
    )
