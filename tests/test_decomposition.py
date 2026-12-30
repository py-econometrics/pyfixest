import re

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.utils.dgps import gelbach_data

# Set matplotlib backend for headless testing
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@pytest.fixture
def gelbach_decomposition():
    """Fixture providing a standard Gelbach decomposition for testing."""
    data = gelbach_data(nobs=200)
    fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)
    gb = fit.decompose(param="x1", seed=98765, reps=25)
    return gb


@pytest.fixture
def stata_results():
    # Define the data
    data = {
        "Coefficient": [
            2.432692,
            1.006828,
            3.43952,
            2.432692,
            1.006828,
            3.43952,
            1.919585,
            1.519934,
            3.43952,
            1.919585,
            1.519934,
            3.43952,
        ],
        "CI Lower": [
            2.190102,
            0.860606,
            3.142896,
            2.248167,
            0.833734,
            3.236171,
            1.7081,
            1.338977,
            3.142896,
            1.771888,
            1.356208,
            3.236171,
        ],
        "CI Upper": [
            2.675282,
            1.153049,
            3.736144,
            2.617217,
            1.179921,
            3.642868,
            2.13107,
            1.700891,
            3.736144,
            2.067283,
            1.68366,
            3.642868,
        ],
        "model": [
            "model 1",
            "model 1",
            "model 1",
            "model 1",
            "model 1",
            "model 1",
            "model 2",
            "model 2",
            "model 2",
            "model 2",
            "model 2",
            "model 2",
        ],
        "se": [
            "hetero",
            "hetero",
            "hetero",
            "cluster",
            "cluster",
            "cluster",
            "hetero",
            "hetero",
            "hetero",
            "cluster",
            "cluster",
            "cluster",
        ],
    }

    # Define the index
    coef_names = [
        "g1",
        "g2",
        "explained_effect",
        "g1",
        "g2",
        "explained_effect",
        "g1",
        "g2",
        "explained_effect",
        "g1",
        "g2",
        "explained_effect",
    ]

    # Create the DataFrame
    df = pd.DataFrame(data, index=coef_names)

    return df


@pytest.mark.parametrize(
    "combine_covariates",
    [{"g1": ["x21", "x22"], "g2": ["x23"]}, {"g1": ["x21"], "g2": ["x22", "x23"]}],
)
@pytest.mark.parametrize("se", ["hetero", "cluster"])
@pytest.mark.parametrize("agg_first", [True, False])
def test_against_stata(stata_results, combine_covariates, se, agg_first):
    data = pd.read_stata("tests/data/gelbach.dta")
    fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

    def decompose_and_compare(
        fit,
        stata_results,
        param,
        combine_covariates,
        seed,
        reps,
        model,
        se,
        cluster=None,
        agg_first=True,
    ):
        fit.decompose(
            param=param,
            combine_covariates=combine_covariates,
            seed=seed,
            reps=reps,
            cluster=cluster,
            agg_first=agg_first,
        )

        results = fit.GelbachDecompositionResults.tidy()
        results = results.query("panels == 'Levels (units)'")
        coefficients = results.coefficients
        ci_lower = results.ci_lower
        ci_upper = results.ci_upper

        filtered_df = stata_results.query(f"model == '{model}' and se == '{se}'")

        for g in ["g1", "g2", "explained_effect"]:
            coef_diff = filtered_df.xs(g).Coefficient - coefficients.xs(g)
            lower_diff = filtered_df.xs(g)["CI Lower"] - ci_lower.xs(g)
            upper_diff = filtered_df.xs(g)["CI Upper"] - ci_upper.xs(g)

            assert np.all(np.abs(coef_diff) < 1e-6), (
                f"Failed for {g} with values from Stata of {filtered_df.xs(g).Coefficient} and Python of {coefficients.xs(g)}"
            )
            if False:
                assert np.all(np.abs(lower_diff) < 1e-4), (
                    f"Failed for {g} with values {filtered_df.xs(g)['CI Lower']} and {ci_lower.xs(g)}"
                )
                assert np.all(np.abs(upper_diff) < 1e-4), (
                    f"Failed for {g} with values {filtered_df.xs(g)['CI Upper']} and {ci_upper.xs(g)}"
                )

    decompose_and_compare(
        fit=fit,
        stata_results=stata_results,
        param="x1",
        combine_covariates=combine_covariates,
        seed=3,
        reps=100,
        model="model 1"
        if combine_covariates == {"g1": ["x21", "x22"], "g2": ["x23"]}
        else "model 2",
        se=se,
        cluster="cluster" if se == "cluster" else None,
        agg_first=agg_first,
    )


def test_collinear_covariate_is_dropped():
    "Covariates the fit dropped as collinear are not decomposed."
    data = pf.get_data().dropna().reset_index(drop=True)
    data["Xc"] = data.groupby("f1")["X2"].transform("mean")
    fit = pf.feols("Y ~ X1 + X2 + Xc | f1", data=data)
    ref = pf.feols("Y ~ X1 + X2 | f1", data=data)

    fit.decompose(param="X1", only_coef=True)
    ref.decompose(param="X1", only_coef=True)

    absolute = fit.GelbachDecompositionResults.results.absolute
    absolute_ref = ref.GelbachDecompositionResults.results.absolute
    assert absolute.keys() == absolute_ref.keys()
    for key, value in absolute_ref.items():
        np.testing.assert_allclose(absolute[key], value)


@pytest.fixture
def interacted_data():
    data = pf.get_data(N=300, seed=1).dropna().reset_index(drop=True)
    data["f1"] = "firm" + (data["f1"] % 4).astype(int).astype(str)
    data["f2"] = (data["f2"] % 3).astype(int)
    data["f1_f2"] = data.groupby(["f1", "f2"]).ngroup()
    data["count"] = data["f3"].astype(int) % 3
    return data


@pytest.mark.parametrize(
    "fml, equivalent_fml, kwargs",
    [
        ("Y ~ X1 + X2 | f1:f2", "Y ~ X1 + X2 | f1_f2", {}),
        ("Y ~ X1*X2 | f3 + f1:f2", "Y ~ X1*X2 | f3 + f1_f2", {}),
        (
            "Y ~ X1 + X2 | f1:f2",
            "Y ~ X1 + X2 | f1_f2",
            {"weights": "count", "weights_type": "fweights"},
        ),
        # the fit drops C(f1), which has the names of the f1 dummies
        ("Y ~ X1 + C(f1) | f1", "Y ~ X1 | f1", {}),
        ("Y ~ X1 + i(f2) | f1", "Y ~ X1 + C(f2) | f1", {}),
    ],
)
def test_fixed_effects_in_equivalent_model(
    interacted_data, fml, equivalent_fml, kwargs
):
    "Equivalent models have the same decomposition, regressor by regressor."
    tables = [
        pf.feols(formula, data=interacted_data, **kwargs)
        .decompose(decomp_var="X1", reps=5, seed=1, nthreads=1, only_coef=bool(kwargs))
        .tidy()
        .select_dtypes("number")
        for formula in (fml, equivalent_fml)
    ]
    np.testing.assert_allclose(*tables, rtol=1e-8, atol=1e-10)


def test_names_of_interacted_fixed_effects(interacted_data):
    fit = pf.feols("Y ~ X1 + X2 | f1:f2 + f3", data=interacted_data)
    gb = fit.decompose(
        decomp_var="X1",
        combine_covariates={"interacted": re.compile(r"^C\(f1:f2\)")},
        only_coef=True,
    )
    levels = sorted(set(zip(interacted_data["f1"], interacted_data["f2"], strict=True)))
    assert gb.combine_covariates_dict["interacted"] == [
        f"C(f1:f2)[T.{f1},{f2}]" for f1, f2 in levels[1:]
    ]


def test_ambiguous_names_of_interacted_fixed_effects_raise(interacted_data):
    "Levels ('a,b', 'c') and ('a', 'b,c') would get the same name."
    is_even = interacted_data.index % 2 == 0
    interacted_data["g1"] = np.where(is_even, "a,b", "a")
    interacted_data["g2"] = np.where(is_even, "c", "b,c")
    interacted_data.loc[:9, ["g1", "g2"]] = "0"
    fit = pf.feols("Y ~ X1 + X2 | g1:g2", data=interacted_data)
    with pytest.raises(ValueError, match=r"unique.*C\(g1:g2\)\[T\.a,b,c\].*comma"):
        fit.decompose(decomp_var="X1", only_coef=True)


@pytest.mark.parametrize("fixed_effects", ["f1 + f1:f2", "f1:f2 + f1:f3"])
def test_fixed_effects_with_shared_variable_raise(interacted_data, fixed_effects):
    fit = pf.feols(f"Y ~ X1 + X2 | {fixed_effects}", data=interacted_data)
    with pytest.raises(NotImplementedError, match=r"same variable: \['f1'\]"):
        fit.decompose(decomp_var="X1", only_coef=True)


def test_regex():
    "Test the regex functionality for combine_covariates."
    data = gelbach_data(nobs=100)
    fit1 = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)
    fit2 = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

    fit1.decompose(
        param="x1",
        combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]},
        seed=3,
        reps=100,
    )

    combine_covariates = {"g1": re.compile(r"x2[1-2]"), "g2": ["x23"]}
    fit2.decompose(
        param="x1",
        combine_covariates=combine_covariates,
        seed=3,
        reps=100,
    )
    assert isinstance(combine_covariates["g1"], re.Pattern)

    for key, value in fit1.GelbachDecompositionResults.results.absolute.items():
        np.testing.assert_allclose(
            value, fit2.GelbachDecompositionResults.results.absolute.get(key)
        )


def test_agg_first():
    "Test that choosing agg_first = True or False does not change the results."
    data = pf.get_data(N=400)
    fit1 = pf.feols("Y ~ X1 + C(f1) + C(f2)", data=data)
    fit2 = pf.feols("Y ~ X1 + C(f1) + C(f2)", data=data)

    fit1.decompose(
        param="X1",
        combine_covariates={
            "f1": re.compile(r"\b\w*f1\w*\b"),
            "f2": re.compile(r"\b\w*f2\w*\b"),
        },
        nthreads=2,
        agg_first=False,
        reps=3,
        seed=123,
    )

    fit2.decompose(
        param="X1",
        combine_covariates={
            "f1": re.compile(r"\b\w*f1\w*\b"),
            "f2": re.compile(r"\b\w*f2\w*\b"),
        },
        nthreads=2,
        agg_first=True,
        reps=3,
        seed=123,
    )

    for key, value in fit1.GelbachDecompositionResults.results.absolute.items():
        assert (
            value - fit2.GelbachDecompositionResults.results.absolute.get(key) < 1e-08
        ), (
            f"Failed for {key} with values {value} and {fit2.GelbachDecompositionResults.results.absolute.get(key)}"
        )


def test_cluster():
    "Test that clustering is picked up correctly when set in feols, but not in decompose."
    df = pd.read_stata("tests/data/gelbach.dta")

    fit1 = pf.feols("y ~ x1 + x21 + x22 + x23", data=df, vcov={"CRV1": "cluster"})
    fit2 = pf.feols("y ~ x1 + x21 + x22 + x23", data=df)

    # cluster set in feols call
    fit1.decompose(
        param="x1", combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]}, digits=6
    )
    # cluster set in decompose
    fit2.decompose(
        param="x1",
        combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]},
        digits=6,
        cluster="cluster",
    )

    for key, value in fit1.GelbachDecompositionResults.results.absolute.items():
        np.testing.assert_allclose(
            value, fit2.GelbachDecompositionResults.results.absolute.get(key)
        )


@pytest.mark.parametrize("cluster", [None, "cluster"])
def test_bootstrap_draws_independent_of_nthreads(cluster):
    "Each replication draws fresh indices, and a seed fixes results for any nthreads."
    df = pd.read_stata("tests/data/gelbach.dta")
    fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=df)
    reps = 20

    gb = {
        nthreads: fit.decompose(
            decomp_var="x1", cluster=cluster, reps=reps, seed=42, nthreads=nthreads
        )
        for nthreads in [1, 2]
    }

    for nthreads, decomposition in gb.items():
        n_unique = len(decomposition._bootstrap_absolute_df.drop_duplicates())
        assert n_unique == reps, (
            f"nthreads={nthreads}: only {n_unique} of {reps} bootstrap draws are unique"
        )

    pd.testing.assert_frame_equal(
        gb[1]._bootstrap_absolute_df,
        gb[2]._bootstrap_absolute_df,
        check_exact=True,
        obj="bootstrap draws for nthreads=1 vs nthreads=2",
    )

    # tidy() computes the percentile CIs for the alpha it is given.
    levels = {alpha: gb[1].tidy(alpha=alpha, panels="levels") for alpha in [0.05, 0.5]}
    assert (levels[0.5].ci_lower > levels[0.05].ci_lower).all()
    assert (levels[0.5].ci_upper < levels[0.05].ci_upper).all()

    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        gb[1].tidy(alpha=1.5)


def test_multiway_cluster_raises():
    "A two-way clustered fit must not silently bootstrap on its first cluster only."
    df = pd.read_stata("tests/data/gelbach.dta")
    df["cluster2"] = np.arange(len(df)) % 7

    fit = pf.feols(
        "y ~ x1 + x21 + x22 + x23", data=df, vcov={"CRV1": "cluster + cluster2"}
    )
    with pytest.raises(ValueError, match="Multiway clustering"):
        fit.decompose(param="x1", reps=2)

    # an explicit one-way cluster overrides the fit's two-way clustering
    fit.decompose(param="x1", reps=2, cluster="cluster")
    fit_oneway = pf.feols("y ~ x1 + x21 + x22 + x23", data=df, vcov={"CRV1": "cluster"})
    fit_oneway.decompose(param="x1", reps=2)
    for key, value in fit.GelbachDecompositionResults.results.absolute.items():
        np.testing.assert_allclose(
            value, fit_oneway.GelbachDecompositionResults.results.absolute.get(key)
        )


def test_fixef():
    "Test that choosing agg_first = True or False does not change the results."
    df = pd.read_stata("tests/data/gelbach.dta")

    fit1 = pf.feols(
        "y ~ x1 + x21 + x22 + x23 | cluster", data=df, vcov={"CRV1": "cluster"}
    )
    fit2 = pf.feols("y ~ x1 + x21 + x22 + x23 + C(cluster)", data=df)

    fit1.decompose(
        param="x1", combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]}, digits=6
    )
    fit2.decompose(
        param="x1", combine_covariates={"g1": ["x21", "x22"], "g2": ["x23"]}, digits=6
    )

    for key, value in fit1.GelbachDecompositionResults.results.absolute.items():
        np.testing.assert_allclose(
            value, fit2.GelbachDecompositionResults.results.absolute.get(key)
        )


@pytest.mark.parametrize(
    "combine_config,x1_vars",
    [
        ({"g1": ["x21", "x22"], "g2": ["x23"]}, None),
        ({"mixed": ["x21"], "other": ["x22", "x23"]}, None),
        ({"all": ["x21", "x22", "x23"]}, None),
        ({"g1": ["x22"], "g2": ["x23"]}, ["x21"]),
        ({"remaining": ["x22", "x23"]}, ["x21"]),
        ({"g1": ["x23"]}, ["x21", "x22"]),
        ({"single": ["x23"]}, ["x21", "x22"]),
    ],
)
def test_agg_first_equivalence(combine_config, x1_vars):
    """
    Test that agg_first=True and agg_first=False produce identical tidy() DataFrames.
    Tests both scenarios with and without x1_vars (background controls).
    """
    data = gelbach_data(nobs=150)

    results = {}
    for agg_first in [True, False]:
        fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

        decomp_kwargs = {
            "decomp_var": "x1",
            "combine_covariates": combine_config,
            "seed": 123,
            "agg_first": agg_first,
            "only_coef": True,
        }

        if x1_vars is not None:
            decomp_kwargs["x1_vars"] = x1_vars

        fit.decompose(**decomp_kwargs)
        results[agg_first] = fit.GelbachDecompositionResults.tidy()

    pd.testing.assert_frame_equal(
        results[True],
        results[False],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
        obj=f"tidy() DataFrames for agg_first=True vs agg_first=False with combine_config={combine_config}, x1_vars={x1_vars}",
    )


@pytest.mark.parametrize("agg_first", [True, False])
def test_x1_vars(agg_first):
    "Test Gelbach decomposition with x1_vars."
    data = pd.read_csv("tests/data/gelbach.csv")

    fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

    fit.decompose(
        param="x1",
        x1_vars=["x21"],
        seed=3,
        only_coef=True,
        agg_first=agg_first,
        combine_covariates={"ALL": ["x22", "x23"]},
    )
    # test that param ALL is .5024257
    np.testing.assert_allclose(
        fit.GelbachDecompositionResults.results.absolute["ALL"], 0.5024257
    )

    fit.decompose(
        param="x1",
        x1_vars=["x21", "x22"],
        combine_covariates={"ALL": ["x23"]},
        seed=3,
        agg_first=agg_first,
        only_coef=True,
    )
    np.testing.assert_allclose(
        fit.GelbachDecompositionResults.results.absolute["ALL"], 0.3149754
    )

    fit.decompose(
        param="x1",
        x1_vars="x21+x22",
        combine_covariates={"ALL": ["x23"]},
        seed=3,
        agg_first=agg_first,
        only_coef=True,
    )
    np.testing.assert_allclose(
        fit.GelbachDecompositionResults.results.absolute["ALL"], 0.3149754
    )


@pytest.mark.parametrize("agg_first", [True, False])
def test_x1_vars_order_invariant(agg_first):
    "x1_vars that precede the decomposition variable give the same decomposition."
    data = pd.read_csv("tests/data/gelbach.csv")

    def decompose(fml):
        fit = pf.feols(fml, data=data)
        fit.decompose(
            decomp_var="x1",
            x1_vars=["x21"],
            agg_first=agg_first,
            only_coef=True,
        )
        return fit.GelbachDecompositionResults.results

    results = decompose("y ~ x1 + x21 + x22 + x23")
    results_reordered = decompose("y ~ x21 + x1 + x22 + x23")

    beta_short = pf.feols("y ~ x1 + x21", data=data).coef()["x1"]
    np.testing.assert_allclose(results.direct_effect, beta_short)
    np.testing.assert_allclose(results_reordered.direct_effect, beta_short)
    for name in ["full_effect", "explained_effect", "unexplained_effect"]:
        np.testing.assert_allclose(
            getattr(results_reordered, name), getattr(results, name)
        )
    for mediator, value in results.absolute.items():
        np.testing.assert_allclose(results_reordered.absolute[mediator], value)


def test_tidy_snapshot(gelbach_decomposition):
    "Mock test for tidy()."
    tidy_result = gelbach_decomposition.tidy(alpha=0.05).query(
        "panels == 'Levels (units)'"
    )
    tidy_result.round(6).to_string()

    return tidy_result


@pytest.mark.parametrize(
    "panels",
    ["all", "levels", "share_full", "share_explained", ["levels", "share_full"]],
)
@pytest.mark.parametrize("caption", [None, "Test Caption"])
@pytest.mark.parametrize("column_heads", [None, ["Total", "Direct", "Mediated"]])
@pytest.mark.parametrize("use_panel_heads", [False, True])
# @pytest.mark.parametrize("rgroup_sep", [None, "tb", "t", "b", ""])
# @pytest.mark.parametrize("add_notes", [None, "Custom test note"])
def test_etable_snapshot(
    gelbach_decomposition,
    panels,
    caption,
    column_heads,
    use_panel_heads,
    # rgroup_sep,
    # add_notes,
):
    if use_panel_heads:
        if panels == "all":
            panel_heads = ["Absolute", "Share of Total", "Share of Explained"]
        elif panels == ["levels", "share_full"]:
            panel_heads = ["Absolute", "Share of Total"]
        else:
            panel_heads = ["Custom Panel"]
    else:
        panel_heads = None

    gelbach_decomposition.etable(
        panels=panels,
        caption=caption,
        column_heads=column_heads,
        panel_heads=panel_heads,
        # rgroup_sep=rgroup_sep,
        # add_notes=add_notes,
        digits=3,
        type="gt",
    ).as_raw_html()

    assert 0 == 0


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="matplotlib not available")
@pytest.mark.parametrize(
    "data_transform",
    [
        "base",  # No transformation
        "neg_y_plus_2x23",  # y = -y + 2*x23
        "tiny_f1_effect",  # y += 0.0001 * f1 (tests small effects)
        "neg_y",  # y = -y
    ],
)
@pytest.mark.parametrize("annotate_shares", [True, False])
def test_coefplot_comprehensive(data_transform, annotate_shares):
    "Comprehensive smoke test for coefplot covering all parameters and data transformations."
    rng = np.random.default_rng(12345)
    data = gelbach_data(nobs=200)
    data["f1"] = rng.normal(size=200)

    if data_transform == "neg_y_plus_2x23":
        data["y"] = -data["y"] + 2 * data["x23"]
    elif data_transform == "tiny_f1_effect":
        data["y"] += 0.0001 * data["f1"]
    elif data_transform == "neg_y":
        data["y"] = -data["y"]

    fit = pf.feols(
        "y ~ x1 + x21 + x22 + x23 + f1",
        data=data,
        demeaner=pf.MapDemeaner(backend="rust"),
    )
    gb = fit.decompose(  # type: ignore[attr-defined]
        decomp_var="x1",
        combine_covariates={"g1": ["x21"], "g2": ["x22", "x23", "f1"]},
        only_coef=True,
    )

    gb.coefplot(annotate_shares=annotate_shares)
    plt.close("all")

    gb.coefplot(
        title="Custom Test Title", figsize=(10, 6), annotate_shares=annotate_shares
    )
    plt.close("all")

    gb.coefplot(keep=["g1", "g2"], annotate_shares=annotate_shares)
    plt.close("all")

    gb.coefplot(drop=["f1"], annotate_shares=annotate_shares)
    plt.close("all")

    gb.coefplot(keep=["g1"], exact_match=True, annotate_shares=annotate_shares)
    plt.close("all")

    gb.coefplot(
        labels={"g1": "Group One", "g2": "Group Two"}, annotate_shares=annotate_shares
    )
    plt.close("all")

    gb.coefplot(
        notes="Custom test note for validation", annotate_shares=annotate_shares
    )
    plt.close("all")

    gb.coefplot(
        title="Complex Test",
        figsize=(14, 8),
        keep=["g1", "g2"],
        labels={"g1": "First Group", "g2": "Second Group"},
        notes="Testing multiple parameters together",
        annotate_shares=annotate_shares,
    )
    plt.close("all")


@pytest.mark.parametrize(
    "fml", ["Y ~ x1 + x21 + x22 + x23", "Y ~ x1 + x21 + x22 | x23"]
)
def test_weights(fml):
    rng = np.random.default_rng(123)
    N = 1000
    Y = rng.choice(range(10), N)
    x1 = rng.choice(range(2), N)
    x21 = rng.choice(range(2), N)
    x22 = rng.choice(range(2), N)
    x23 = rng.choice(range(5), N)

    data = pd.DataFrame({"Y": Y, "x1": x1, "x21": x21, "x22": x22, "x23": x23})
    agg_vars = ["Y", "x1", "x21", "x22", "x23"]

    data_agg = data.groupby(agg_vars).size().reset_index().rename(columns={0: "count"})

    fit = pf.feols(fml=fml, data=data)
    fit_agg = pf.feols(
        fml=fml,
        data=data_agg,
        weights="count",
        weights_type="fweights",
        # demeaner_backend="rust",
    )

    # test that coefs() are identical
    np.testing.assert_allclose(fit.coef(), fit_agg.coef())

    # decomposition without combine_covariates:
    decompse_kwargs_1 = {"param": "x1", "only_coef": True}
    # with combine covariates 1:
    decompse_kwargs_2 = {
        "param": "x1",
        "only_coef": True,
        "combine_covariates": {"g1": ["x21"], "g2": ["x22"], "g3": re.compile("x23")},
    }
    # with combine covariates 2:
    decompse_kwargs_3 = {
        "param": "x1",
        "only_coef": True,
        "combine_covariates": {"g1": ["x21", "x22"], "g2": re.compile("x23")},
    }

    for kwargs in [decompse_kwargs_1, decompse_kwargs_2, decompse_kwargs_3]:
        gb = fit.decompose(**kwargs)
        gb_agg = fit_agg.decompose(**kwargs)
        tidy_orig = gb.tidy()
        tidy_agg = gb_agg.tidy()
        np.testing.assert_allclose(
            tidy_orig.select_dtypes(include=[np.number]),
            tidy_agg.select_dtypes(include=[np.number]),
        )
