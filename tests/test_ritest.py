from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.post_estimation.ritest import _assignment_units

matplotlib.use("Agg")  # Use a non-interactive backend


@pytest.mark.parametrize("algorithm", ["auto", "fast", "slow"])
@pytest.mark.parametrize(
    "fml",
    [
        "y ~ D*x",
        "y ~ D + {D*x}",
        "y ~ D + I(D**2) + x",
        "y ~ D*x | g",
        "I(y-D) ~ D + x",
    ],
)
def test_ritest_rebuilds_treatment_dependencies(fml, algorithm):
    """Every draw must evaluate treatment-dependent terms on its new assignment."""
    rng = np.random.default_rng(4321)
    n = 240
    data = pd.DataFrame(
        {
            "D": rng.normal(size=n),
            "x": rng.normal(size=n),
            "g": np.repeat(np.arange(12), 20),
        }
    )
    if "D**2" not in fml:
        data["D"] = (data.D > 0).astype(float)
    data["y"] = 0.4 * data.D + data.D * data.x + rng.normal(size=n)
    fit = pf.feols(fml, data=data)
    original = fit._data.copy(deep=True)
    reps = 7
    expected = []
    rng = np.random.default_rng(31)
    # Direct formula fits rebuild every column without ritest's algorithm selection.
    for _ in range(reps):
        draw = data.assign(D=rng.permutation(data.D.to_numpy()))
        expected.append(pf.feols(fml, data=draw).coef().loc["D"])

    fit.ritest(
        "D",
        reps=reps,
        choose_algorithm=algorithm,
        rng=np.random.default_rng(31),
        store_ritest_statistics=True,
    )
    np.testing.assert_allclose(
        fit.ritest_statistics.statistics,
        expected,
        rtol=0,
        atol=1e-9,
        err_msg="RI coefficients differ from direct feols formula refits",
    )
    pd.testing.assert_frame_equal(fit._data, original)


def test_fast_ritest_requires_numba(monkeypatch):
    """Fast ritest must surface a clear ImportError when numba is missing."""
    import pyfixest.estimation.post_estimation.ritest as ritest

    monkeypatch.setattr(ritest, "nb", None)

    fit = pf.feols("Y ~ X1", data=pf.get_data(N=50))

    with pytest.raises(ImportError, match=r"pyfixest\[numba\]"):
        fit.ritest("X1", reps=10, choose_algorithm="fast")


def test_assignment_units():
    """Keep each unit's treatment and map observations to their assignment unit."""
    D = np.repeat([1.0, 0.0], [10, 90])
    cluster = np.repeat(np.arange(20), 5)
    D_cluster = np.repeat(np.repeat([1.0, 0.0], [3, 17]), 5)

    assignment, unit_codes = _assignment_units(resampvar_arr=D)
    np.testing.assert_array_equal(assignment, D)
    np.testing.assert_array_equal(unit_codes, np.arange(len(D)))

    assignment, unit_codes = _assignment_units(
        resampvar_arr=D_cluster, clustervar_arr=cluster
    )
    np.testing.assert_array_equal(assignment, np.repeat([1.0, 0.0], [3, 17]))
    np.testing.assert_array_equal(unit_codes, cluster)
    np.testing.assert_array_equal(assignment[unit_codes], D_cluster)


@pytest.mark.extended
@pytest.mark.parametrize(
    "fml", ["Y~X1+D_cluster", "Y~X1+D_cluster|f1", "Y~X1+D_cluster|f1+f2"]
)
@pytest.mark.parametrize(
    "resampvar, cluster",
    [("X1", None), ("D_cluster", None), ("D_cluster", "group_id")],
)
@pytest.mark.parametrize("reps", [111, 212])
def test_algos_internally(data, fml, resampvar, reps, cluster):
    fit = pf.feols(fml, data=data)

    rng1 = np.random.default_rng(1234)
    rng2 = np.random.default_rng(1234)

    kwargs = {
        "resampvar": resampvar,
        "reps": reps,
        "type": "randomization-c",
        "store_ritest_statistics": True,
        "cluster": cluster,
    }

    kwargs1 = kwargs.copy()
    kwargs2 = kwargs.copy()

    kwargs1["choose_algorithm"] = "slow"
    kwargs1["rng"] = rng1
    kwargs2["choose_algorithm"] = "fast"
    kwargs2["rng"] = rng2

    res1 = fit.ritest(**kwargs1)
    ritest_stats1 = fit.ritest_statistics.statistics.copy()

    res2 = fit.ritest(**kwargs2)
    ritest_stats2 = fit.ritest_statistics.statistics.copy()

    assert np.allclose(res1.Estimate, res2.Estimate, atol=1e-8, rtol=1e-8)
    assert np.allclose(res1["Pr(>|t|)"], res2["Pr(>|t|)"], atol=1e-8, rtol=1e-8)
    assert np.allclose(ritest_stats1, ritest_stats2, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    "fml", ["Y~X1+D_cluster", "Y~X1+D_cluster|f1", "Y~X1+D_cluster|f1+f2"]
)
@pytest.mark.parametrize(
    "resampvar, cluster", [("X1", None), ("D_cluster", "group_id")]
)
def test_wls_algos_internally(data, fml, resampvar, cluster):
    # The slow algorithm refits a weighted feols for every draw, so the fast
    # algorithm must return the same WLS coefficients.
    fit = pf.feols(fml, data=data, weights="weights")

    results = {}
    for algorithm in ["slow", "fast"]:
        res = fit.ritest(
            resampvar=resampvar,
            cluster=cluster,
            reps=30,
            type="randomization-c",
            rng=np.random.default_rng(1234),
            choose_algorithm=algorithm,
            store_ritest_statistics=True,
        )
        results[algorithm] = (res, fit.ritest_statistics.statistics.copy())

    (res1, ritest_stats1), (res2, ritest_stats2) = results["slow"], results["fast"]
    np.testing.assert_allclose(
        res1["Pr(>|t|)"],
        res2["Pr(>|t|)"],
        rtol=0,
        atol=1e-12,
        err_msg="Fast and slow WLS randomization p-values disagree",
    )
    # 2-FE MAP demeaning (tol=1e-8) and LSMR refits can differ at ~1e-8.
    np.testing.assert_allclose(
        ritest_stats1,
        ritest_stats2,
        rtol=1e-8,
        atol=1e-7,
        err_msg="Fast and slow WLS permutation statistics disagree",
    )


@pytest.mark.extended
@pytest.mark.parametrize("fml", ["Y~X1+f3", "Y~X1+f3|f1"])
@pytest.mark.parametrize("resampvar", ["X1"])
@pytest.mark.parametrize("cluster", [None, "group_id"])
def test_randomization_t_vs_c(fml, resampvar, cluster):
    data = pf.get_data(N=300)
    if cluster is not None:
        # cluster random assignment needs a cluster-level treatment
        data["X1"] = data.groupby("group_id").X1.transform("first")

    fit1 = pf.feols(fml, data=data)
    fit2 = pf.feols(fml, data=data)

    rng1 = np.random.default_rng(12354)
    rng2 = np.random.default_rng(12354)

    fit1.ritest(
        resampvar="X1",
        type="randomization-c",
        rng=rng1,
        cluster=cluster,
        store_ritest_statistics=True,
        reps=100,
    )
    fit2.ritest(
        resampvar="X1",
        type="randomization-t",
        rng=rng2,
        cluster=cluster,
        store_ritest_statistics=True,
        reps=100,
    )

    # just weak test that both are somewhat close
    assert (
        np.abs(fit1.ritest_statistics.pvalue - fit2.ritest_statistics.pvalue) < 0.03
        if cluster is None
        else 0.06
    ), (
        f"P-values are too different for randomization-c and randomization-t tests for {fml} and {resampvar} and {cluster}."
    )


@pytest.fixture
def ritest_results():
    # Load the CSV file into a pandas DataFrame
    file_path = "tests/data/ritest_results.csv"
    return pd.read_csv(file_path).set_index(["formula", "resampvar", "cluster"])


@pytest.fixture
def data():
    data = pf.get_data(N=1000, seed=2999)
    # unbalanced treatments, as in tests/r_test_comparisons.R
    data["D_unit"] = (np.arange(len(data)) % 5 == 0).astype(float)
    data["D_cluster"] = (data.group_id % 4 == 0).astype(float)
    return data


_FIXEF = ["", "|f1", "|f1+f2"]
_R_CASES = (
    [
        (f"Y~X1+f3{fe}", resampvar, None)
        for resampvar in ["X1", "f3", "X1=-0.75", "f3>0.05"]
        for fe in _FIXEF
    ]
    + [
        (f"Y~D_unit+f3{fe}", resampvar, None)
        for resampvar in ["D_unit", "D_unit=0.2"]
        for fe in _FIXEF
    ]
    + [
        (f"Y~D_cluster+f3{fe}", resampvar, "group_id")
        for resampvar in ["D_cluster", "D_cluster=0.2"]
        for fe in _FIXEF
    ]
)


@pytest.mark.extended
@pytest.mark.parametrize("fml, resampvar, cluster", _R_CASES)
def test_vs_r(data, fml, resampvar, cluster, ritest_results):
    fit = pf.feols(fml, data=data)
    reps = 10_000

    rng1 = np.random.default_rng(1234)

    kwargs = {
        "resampvar": resampvar,
        "reps": reps,
        "type": "randomization-c",
        "cluster": cluster,
    }

    kwargs1 = kwargs.copy()

    kwargs1["choose_algorithm"] = "fast"
    kwargs1["rng"] = rng1

    res1 = fit.ritest(**kwargs1)

    expected = ritest_results.loc[(fml, resampvar, cluster or "none")]
    pval = expected["pval"]
    # four Monte Carlo standard errors of the difference of two estimates,
    # each from 10,000 draws
    atol = 4 * np.sqrt(pval * (1 - pval) * 2 / reps) + 1e-3

    assert np.isclose(res1["Pr(>|t|)"], pval, rtol=0, atol=atol)
    assert np.isclose(res1["Std. Error (Pr(>|t|))"], expected["se"], rtol=0, atol=atol)
    assert np.isclose(res1["2.5% (Pr(>|t|))"], expected["ci_lower"], rtol=0, atol=atol)


@pytest.mark.extended
def test_fepois_ritest():
    data = pf.get_data(model="Fepois")
    fit = pf.fepois("Y ~ X1*f3", data=data)
    fit.ritest(resampvar="f3", reps=2000, store_ritest_statistics=True)

    assert fit.ritest_statistics.statistics is not None
    assert np.allclose(
        fit.pvalue().xs("f3"), fit.ritest_statistics.pvalue, rtol=0.01, atol=0.01
    )


@pytest.fixture
def data_r_vs_t():
    return pf.get_data(N=5000, seed=2999)


@pytest.mark.parametrize("statistic", ["randomization-c", "randomization-t"])
@pytest.mark.parametrize("estimator", [pf.feols, pf.fepois])
def test_ritest_preserves_treatment_names(estimator, statistic, monkeypatch):
    """No-intercept RI retains controls whose names contain the treatment name."""
    data = pf.get_data(N=300, model="Fepois").dropna()
    data["D"] = (data.X1 > 0).astype(float)
    data["D_control"] = data.X2
    # Neither a pre-existing resampled column nor a substring in a control
    # should be overwritten or substituted in the formula.
    data["D_resampled"] = data.X1
    fml = "Y ~ D + D_control + {D * D_control} - 1"
    fit = estimator(fml, data=data)
    original = fit._data.copy(deep=True)
    reps = 5
    rng = np.random.default_rng(31)
    expected = []
    for _ in range(reps):
        resampled = original.copy(deep=False)
        resampled["D"] = rng.permutation(original.D.to_numpy())
        reference = estimator(
            fml,
            data=resampled,
            vcov="iid",
        )
        values = (
            reference.coef() if statistic == "randomization-c" else reference.tstat()
        )
        expected.append(values["D"])

    monkeypatch.setattr(
        Formula, "render", lambda self: "descriptive text, not a formula"
    )
    assert fit.model.formula == fit._fml == "descriptive text, not a formula"
    monkeypatch.setattr(Formula, "parse", _fail_on_reparse)
    fit.ritest(
        "D",
        reps=reps,
        type=statistic,
        choose_algorithm="slow",
        rng=np.random.default_rng(31),
        store_ritest_statistics=True,
    )
    np.testing.assert_allclose(fit.ritest_statistics.statistics, expected, rtol=1e-10)
    pd.testing.assert_frame_equal(fit._data, original)


def _fail_on_reparse(*args, **kwargs):
    raise AssertionError("Randomization inference must reuse the parsed formula.")


@pytest.mark.parametrize("h0", [-0.25, 0.25])
@pytest.mark.parametrize(
    "statistic,algorithm",
    [
        ("randomization-t", "slow"),
        ("randomization-c", "slow"),
        ("randomization-c", "fast"),
    ],
)
def test_ritest_nonzero_null_scale(h0, statistic, algorithm):
    """Explicit centering and direct refits bypass ritest's statistic handling."""
    rng = np.random.default_rng(8)
    data = pd.DataFrame({"D": rng.integers(0, 2, 120).astype(float)})
    data["y"] = 0.3 * data.D + rng.normal(size=len(data)) * (1 + data.D)
    fit = pf.feols("y ~ D", data=data, vcov="iid")
    expected_sample = fit.coef().loc["D"] - h0
    if statistic == "randomization-t":
        expected_sample /= fit.se().loc["D"]
    result = fit.ritest(
        f"D={h0}",
        type=statistic,
        choose_algorithm=algorithm,
        reps=7,
        rng=np.random.default_rng(1),
        store_ritest_statistics=True,
    )
    draw_rng = np.random.default_rng(1)
    expected_draws = []
    for _ in range(7):
        draw = pf.feols(
            "y ~ D",
            data=data.assign(D=draw_rng.permutation(data.D.to_numpy())),
            vcov="iid",
        )
        values = draw.tstat() if statistic == "randomization-t" else draw.coef()
        expected_draws.append(values.loc["D"])
    # Fast and direct solvers differ by less than 1e-10 on this two-column design.
    np.testing.assert_allclose(
        fit.ritest_statistics.statistics,
        expected_draws,
        rtol=1e-9,
        atol=1e-10,
        err_msg="Permutation statistics changed with the null hypothesis",
    )
    np.testing.assert_allclose(
        fit.ritest_statistics.sample_stat,
        expected_sample,
        rtol=1e-9,
        atol=1e-10,
        err_msg="The null was subtracted on the wrong statistic scale",
    )
    expected_pvalue = np.mean(np.abs(expected_draws[1:]) >= abs(expected_sample))
    assert result["Pr(>|t|)"] == expected_pvalue


@pytest.mark.parametrize("h0", [0.0, 0.25])
@pytest.mark.parametrize(
    "initial_vcov", ["iid", {"CRV1": "g1"}, {"CRV1": "g2"}, {"CRV3": "g2"}]
)
@pytest.mark.parametrize("statistic", ["randomization-c", "randomization-t"])
def test_ritest_cluster_override_preserves_fit(initial_vcov, statistic, h0):
    """Direct CRV1 fits bypass the override and leave its numerical contract explicit."""
    rng = np.random.default_rng(9)
    assignments = rng.integers(0, 2, 12).astype(float)
    data = pd.DataFrame(
        {
            "D": np.repeat(assignments, 10),
            "x": rng.normal(size=120),
            "g1": np.repeat(np.arange(12), 10),
            "g2": np.tile(np.arange(10), 12),
        }
    )
    data["y"] = 0.4 * data.D + data.x + rng.normal(size=12)[data.g1]
    data["y"] += rng.normal(size=len(data))
    correction = pf.ssc(k_adj=False, G_adj=False)
    fit = pf.feols("y ~ D + x", data=data, vcov=initial_vcov, ssc=correction)
    covariance = fit.variance_covariance
    original = fit.tidy().copy(deep=True)

    def reference(draw_data, *, null=0.0):
        draw_fit = pf.feols(
            "y ~ D + x", data=draw_data, vcov={"CRV1": "g1"}, ssc=correction
        )
        value = draw_fit.coef().loc["D"] - null
        if statistic == "randomization-t":
            value /= draw_fit.se().loc["D"]
        return value

    draw_rng = np.random.default_rng(1)
    expected = [
        reference(data.assign(D=np.repeat(draw_rng.permutation(assignments), 10)))
        for _ in range(5)
    ]
    fit.ritest(
        f"D={h0}",
        cluster="g1",
        type=statistic,
        choose_algorithm="slow",
        reps=5,
        rng=np.random.default_rng(1),
        store_ritest_statistics=True,
    )
    assert fit.variance_covariance is covariance
    pd.testing.assert_frame_equal(fit.tidy(), original)
    # The same estimator and rows differ only by cluster-score accumulation rounding.
    np.testing.assert_allclose(
        fit.ritest_statistics.statistics,
        expected,
        rtol=0,
        atol=1e-10,
        err_msg="Cluster override permutation statistics differ from direct CRV1 fits",
    )
    np.testing.assert_allclose(
        fit.ritest_statistics.sample_stat,
        reference(data, null=h0),
        rtol=0,
        atol=1e-10,
        err_msg="Cluster override observed statistic differs from the direct CRV1 fit",
    )


@pytest.mark.parametrize(
    "fml, cluster, vcov, h0, statistic, algorithm",
    [
        ("Y ~ D + x", None, "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ 0 + D", None, "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ D | f1", None, "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ D + x | f1", None, "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ D + x | f1 + f2", None, "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ D + x | f1", "g", "iid", 0.0, "randomization-c", "fast"),
        ("Y ~ D * x", None, "iid", 0.0, "randomization-c", "auto"),
        ("Y ~ D + x | f1", None, "hetero", 0.25, "randomization-t", "slow"),
        ("Y ~ D + x | f1", "g", "iid", 0.25, "randomization-t", "slow"),
    ],
)
def test_wls_ritest_matches_direct_feols_oracle(
    fml, cluster, vcov, h0, statistic, algorithm
):
    """Direct WLS feols refits bypass ritest across FE, cluster, and t/c paths."""
    rng = np.random.default_rng(2026)
    n_clusters = 15
    cluster_size = 10
    n = n_clusters * cluster_size
    g = np.repeat(np.arange(n_clusters), cluster_size)
    if cluster is None:
        D = rng.integers(0, 2, size=n).astype(float)
        assignments = D
    else:
        cluster_D = rng.integers(0, 2, size=n_clusters).astype(float)
        D = np.repeat(cluster_D, cluster_size)
        assignments = cluster_D

    x = rng.normal(size=n)
    f1 = np.tile(np.arange(10), n_clusters)
    f2 = rng.integers(0, 6, size=n)
    w = rng.uniform(0.25, 4.0, size=n)
    Y = 1.5 + 0.4 * D + 0.7 * x + 0.3 * f1 - 0.2 * f2 + rng.normal(size=n)
    data = pd.DataFrame({"Y": Y, "D": D, "x": x, "f1": f1, "f2": f2, "g": g, "w": w})

    correction = pf.ssc(k_adj=False, G_adj=False)
    fit = pf.feols(fml, data=data, weights="w", vcov=vcov, ssc=correction)
    oracle_vcov = {"CRV1": cluster} if cluster is not None else vcov

    def oracle_stat(df: pd.DataFrame, *, null: float = 0.0) -> float:
        ref_fit = pf.feols(fml, data=df, weights="w", vcov=oracle_vcov, ssc=correction)
        val = float(ref_fit.coef().loc["D"]) - null
        if statistic == "randomization-t":
            val /= float(ref_fit.se().loc["D"])
        return val

    reps = 6
    draw_rng = np.random.default_rng(77)
    expected_draws = []
    for _ in range(reps):
        perm = draw_rng.permutation(assignments)
        permuted_D = perm if cluster is None else np.repeat(perm, cluster_size)
        expected_draws.append(oracle_stat(data.assign(D=permuted_D)))
    expected_sample = oracle_stat(data, null=h0)

    res = fit.ritest(
        f"D={h0}",
        cluster=cluster,
        type=statistic,
        choose_algorithm=algorithm,
        reps=reps,
        rng=np.random.default_rng(77),
        store_ritest_statistics=True,
    )

    # 2-FE MAP demeaning (tol=1e-8) and LSMR refits can differ at ~1e-8.
    tol = 1e-7 if "f2" in fml else 1e-10
    np.testing.assert_allclose(
        fit.ritest_statistics.statistics,
        expected_draws,
        rtol=tol,
        atol=tol,
        err_msg=f"WLS RI draws differ from direct feols oracle for {fml}",
    )
    np.testing.assert_allclose(
        fit.ritest_statistics.sample_stat,
        expected_sample,
        rtol=0,
        atol=1e-10,
        err_msg=f"WLS RI sample statistic differs from direct feols oracle for {fml}",
    )
    expected_pval = np.mean(np.abs(expected_draws[1:]) >= abs(expected_sample))
    assert res["Pr(>|t|)"] == pytest.approx(expected_pval, abs=1e-12)


@pytest.mark.parametrize(
    "statistic,algorithm",
    [
        ("randomization-c", "fast"),
        ("randomization-c", "slow"),
        ("randomization-t", "slow"),
    ],
)
def test_wls_ritest_aligns_after_dropped_na_zero_weights_and_singletons(
    statistic, algorithm
):
    """Dropped NaNs, zero weights, and FE singletons keep weights aligned with sample."""
    rng = np.random.default_rng(99)
    n = 120
    data = pd.DataFrame(
        {
            "Y": rng.normal(size=n),
            "D": rng.integers(0, 2, size=n).astype(float),
            "x": rng.normal(size=n),
            "f1": np.repeat(np.arange(12), 10),
            "w": rng.uniform(0.5, 3.0, size=n),
        }
    )
    # Introduce NaNs in outcome, regressor, FE, and weights, zero weights, and a singleton FE.
    data.loc[0, "Y"] = np.nan
    data.loc[1, "x"] = np.nan
    data.loc[2, "f1"] = np.nan
    data.loc[3, "w"] = np.nan
    data.loc[[4, 5], "w"] = 0.0
    data.loc[6, "f1"] = 999.0  # singleton fixed-effect level

    fml = "Y ~ D + x | f1"
    fit = pf.feols(fml, data=data, weights="w", vcov="hetero")
    assert fit.sample_info.n_obs < n
    surviving = fit._data.copy(deep=True)

    reps = 5
    res = fit.ritest(
        "D",
        type=statistic,
        choose_algorithm=algorithm,
        reps=reps,
        rng=np.random.default_rng(11),
        store_ritest_statistics=True,
    )

    draw_rng = np.random.default_rng(11)
    expected = []
    for _ in range(reps):
        perm = draw_rng.permutation(surviving["D"].to_numpy())
        ref = pf.feols(fml, data=surviving.assign(D=perm), weights="w", vcov="hetero")
        expected.append(
            float(
                ref.tstat().loc["D"]
                if statistic == "randomization-t"
                else ref.coef().loc["D"]
            )
        )

    np.testing.assert_allclose(
        fit.ritest_statistics.statistics,
        expected,
        rtol=1e-10,
        atol=1e-10,
        err_msg="WLS RI draws misaligned after dropping NaNs, zero weights, or singletons",
    )
    pd.testing.assert_frame_equal(fit._data, surviving)
    assert 0.0 <= res["Pr(>|t|)"] <= 1.0
