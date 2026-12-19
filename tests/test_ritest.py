from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.post_estimation.ritest import _assignment_units
from pyfixest.estimation.state import RitestStatistics
from pyfixest.report.visualize import _HAS_LETS_PLOT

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

    _, ritest_statistics = fit.ritest(
        "D",
        reps=reps,
        choose_algorithm=algorithm,
        rng=np.random.default_rng(31),
        return_ritest_statistics=True,
    )
    np.testing.assert_allclose(
        ritest_statistics.statistics,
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
        "return_ritest_statistics": True,
        "cluster": cluster,
    }

    kwargs1 = kwargs.copy()
    kwargs2 = kwargs.copy()

    kwargs1["choose_algorithm"] = "slow"
    kwargs1["rng"] = rng1
    kwargs2["choose_algorithm"] = "fast"
    kwargs2["rng"] = rng2

    res1, ritest_statistics1 = fit.ritest(**kwargs1)
    res2, ritest_statistics2 = fit.ritest(**kwargs2)

    assert np.allclose(res1.Estimate, res2.Estimate, atol=1e-8, rtol=1e-8)
    assert np.allclose(res1["Pr(>|t|)"], res2["Pr(>|t|)"], atol=1e-8, rtol=1e-8)
    assert np.allclose(
        ritest_statistics1.statistics,
        ritest_statistics2.statistics,
        atol=1e-8,
        rtol=1e-8,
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

    _, ritest_statistics1 = fit1.ritest(
        resampvar="X1",
        type="randomization-c",
        rng=rng1,
        cluster=cluster,
        return_ritest_statistics=True,
        reps=100,
    )
    _, ritest_statistics2 = fit2.ritest(
        resampvar="X1",
        type="randomization-t",
        rng=rng2,
        cluster=cluster,
        return_ritest_statistics=True,
        reps=100,
    )

    # just weak test that both are somewhat close
    assert (
        np.abs(ritest_statistics1.pvalue - ritest_statistics2.pvalue) < 0.03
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
    _, ritest_statistics = fit.ritest(
        resampvar="f3", reps=2000, return_ritest_statistics=True
    )

    assert ritest_statistics.statistics is not None
    assert np.allclose(
        fit.pvalue().xs("f3"), ritest_statistics.pvalue, rtol=0.01, atol=0.01
    )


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
    _, ritest_statistics = fit.ritest(
        "D",
        reps=reps,
        type=statistic,
        choose_algorithm="slow",
        rng=np.random.default_rng(31),
        return_ritest_statistics=True,
    )
    np.testing.assert_allclose(ritest_statistics.statistics, expected, rtol=1e-10)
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
    result, ritest_statistics = fit.ritest(
        f"D={h0}",
        type=statistic,
        choose_algorithm=algorithm,
        reps=7,
        rng=np.random.default_rng(1),
        return_ritest_statistics=True,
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
        ritest_statistics.statistics,
        expected_draws,
        rtol=1e-9,
        atol=1e-10,
        err_msg="Permutation statistics changed with the null hypothesis",
    )
    np.testing.assert_allclose(
        ritest_statistics.sample_stat,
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
    _, ritest_statistics = fit.ritest(
        f"D={h0}",
        cluster="g1",
        type=statistic,
        choose_algorithm="slow",
        reps=5,
        rng=np.random.default_rng(1),
        return_ritest_statistics=True,
    )
    assert fit.variance_covariance is covariance
    pd.testing.assert_frame_equal(fit.tidy(), original)
    # The same estimator and rows differ only by cluster-score accumulation rounding.
    np.testing.assert_allclose(
        ritest_statistics.statistics,
        expected,
        rtol=0,
        atol=1e-10,
        err_msg="Cluster override permutation statistics differ from direct CRV1 fits",
    )
    np.testing.assert_allclose(
        ritest_statistics.sample_stat,
        reference(data, null=h0),
        rtol=0,
        atol=1e-10,
        err_msg="Cluster override observed statistic differs from the direct CRV1 fit",
    )


@pytest.mark.parametrize("statistic", ["randomization-c", "randomization-t"])
def test_ritest_return_statistics_leaves_fit_unchanged(statistic):
    """Returning RI statistics leaves the fitted model untouched."""
    fit = pf.feols("Y ~ X1 + X2", data=pf.get_data(N=100, seed=7))
    before = dict(vars(fit))

    with warnings.catch_warnings():
        warnings.simplefilter("error", PyfixestDeprecationWarning)
        res_default = fit.ritest(
            "X1", reps=15, type=statistic, rng=np.random.default_rng(7)
        )
        assert isinstance(res_default, pd.Series)
        assert set(vars(fit)) == set(before)
        assert all(vars(fit)[k] is before[k] for k in before)

        res_with_stats, ritest_statistics = fit.ritest(
            "X1",
            reps=15,
            type=statistic,
            rng=np.random.default_rng(7),
            return_ritest_statistics=True,
        )

    assert set(vars(fit)) == set(before)
    assert all(vars(fit)[k] is before[k] for k in before)
    assert not hasattr(fit, "ritest_statistics")
    assert isinstance(ritest_statistics, RitestStatistics)
    assert ritest_statistics.statistics.shape == (15,)
    pd.testing.assert_series_equal(res_with_stats, res_default)
    assert ritest_statistics.pvalue == res_with_stats["Pr(>|t|)"]


def test_ritest_store_statistics_deprecated(monkeypatch):
    """store_ritest_statistics=True warns, stores on the fit, and feeds plot_ritest()."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    fit = pf.feols("Y ~ X1 + X2", data=pf.get_data(N=100, seed=1))
    expected_res, expected_ritest_statistics = fit.ritest(
        "X1", reps=15, rng=np.random.default_rng(5), return_ritest_statistics=True
    )

    rng = np.random.default_rng(5)
    rng_state = rng.bit_generator.state
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyfixestDeprecationWarning)
        with pytest.raises(
            PyfixestDeprecationWarning, match="return_ritest_statistics=True"
        ):
            fit.ritest("X1", reps=15, rng=rng, store_ritest_statistics=True)
    assert rng.bit_generator.state == rng_state
    assert not hasattr(fit, "ritest_statistics")

    with pytest.warns(
        PyfixestDeprecationWarning, match="return_ritest_statistics=True"
    ) as record:
        res = fit.ritest("X1", reps=15, rng=rng, store_ritest_statistics=True)

    assert record[0].filename == __file__
    pd.testing.assert_series_equal(res, expected_res)
    assert isinstance(fit.ritest_statistics, RitestStatistics)
    np.testing.assert_array_equal(
        fit.ritest_statistics.statistics, expected_ritest_statistics.statistics
    )
    assert fit.ritest_statistics.sample_stat == expected_ritest_statistics.sample_stat
    assert fit.ritest_statistics.pvalue == expected_ritest_statistics.pvalue

    # Positional plot_backend still works with the stored fallback.
    fit.plot_ritest("matplotlib")


@pytest.mark.parametrize("plot_backend", ["lets_plot", "matplotlib"])
def test_plot_ritest_with_passed_statistics(plot_backend, monkeypatch):
    """plot_ritest() accepts returned RitestStatistics without a stored attribute."""
    if plot_backend == "lets_plot" and not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)

    fit = pf.feols("Y ~ X1 + X2", data=pf.get_data(N=100, seed=2))
    _, ritest_statistics = fit.ritest(
        "X1", reps=15, rng=np.random.default_rng(3), return_ritest_statistics=True
    )
    before = dict(vars(fit))
    assert not hasattr(fit, "ritest_statistics")

    fit.plot_ritest(plot_backend, ritest_statistics=ritest_statistics)

    assert set(vars(fit)) == set(before)
    assert all(vars(fit)[k] is before[k] for k in before)


@pytest.mark.parametrize(
    ("multcomp", "pval_row"),
    [(pf.rwolf, "RW Pr(>|t|)"), (pf.wyoung, "WY Pr(>|t|)")],
)
def test_multcomp_ri_leaves_fits_unchanged(multcomp, pval_row):
    """rwolf() and wyoung() with sampling_method='ri' do not mutate fits or warn."""
    data = pf.get_data(N=120, seed=11).dropna()
    fit1 = pf.feols("Y ~ X1", data=data)
    fit2 = pf.feols("Y ~ X1 + X2", data=data)
    fit3 = pf.feols("Y ~ X1 + f1", data=data)
    with pytest.warns(PyfixestDeprecationWarning):
        fit3.ritest(
            "X1", reps=10, rng=np.random.default_rng(42), store_ritest_statistics=True
        )
    prior_stats = fit3.ritest_statistics

    before = [dict(vars(fit)) for fit in (fit1, fit2, fit3)]

    with warnings.catch_warnings():
        warnings.simplefilter("error", PyfixestDeprecationWarning)
        res = multcomp([fit1, fit2, fit3], "X1", reps=20, seed=7, sampling_method="ri")

    for fit, snap in zip([fit1, fit2, fit3], before, strict=True):
        assert set(vars(fit)) == set(snap)
        assert all(vars(fit)[k] is snap[k] for k in snap)
    assert not hasattr(fit1, "ritest_statistics")
    assert not hasattr(fit2, "ritest_statistics")
    assert fit3.ritest_statistics is prior_stats
    pvals = res.loc[pval_row].to_numpy(dtype=float)
    assert pvals.shape == (3,)
    assert np.all((pvals >= 0) & (pvals <= 1))
