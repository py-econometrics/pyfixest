"""Public OLS/IV contracts for the Rust formula engine."""

import formula
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

import pyfixest as pf
from pyfixest.errors import FormulaSyntaxError
from pyfixest.estimation.formula.model_matrix import ModelMatrix


@pytest.fixture
def data():
    rng = np.random.default_rng(173)
    n = 120
    x, z, u = rng.normal(size=(3, n))
    d = 0.8 * z + 0.3 * x + u
    group = np.tile(np.arange(12), 10)
    y = 1.2 + 2 * x - 0.7 * d + group / 4 + u + rng.normal(size=n)
    return pd.DataFrame(dict(y=y, x=x, z=z, d=d, group=group, w=rng.uniform(0.5, 2, n)))


@pytest.mark.parametrize("fixed_effects", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_ols_matches_explicit_design(data, fixed_effects, weighted):
    design = np.column_stack([np.ones(len(data)), data.x, data.d])
    if fixed_effects:
        design = np.column_stack([design, pd.get_dummies(data.group, drop_first=True)])
    weights = data.w.to_numpy() if weighted else np.ones(len(data))
    expected = np.linalg.lstsq(
        design * np.sqrt(weights[:, None]), data.y * np.sqrt(weights), rcond=None
    )[0]
    fit = pf.feols(
        "y ~ x + d" + (" | group" if fixed_effects else ""),
        data,
        weights="w" if weighted else None,
    )
    assert isinstance(fit.model_matrix, ModelMatrix)
    assert fit._model_name_plot == fit.model.model_name
    np.testing.assert_allclose(
        fit.coef().loc[["x", "d"]],
        expected[1:3],
        atol=1e-10,
        err_msg="OLS coefficients",
    )
    # Tighten FE recovery's LSQR stopping tolerance for the dense-solve comparison.
    np.testing.assert_allclose(
        fit.predict(data.iloc[:8], atol=1e-12, btol=1e-12),
        (design @ expected)[:8],
        atol=1e-8,
        err_msg="OLS predictions",
    )


@pytest.mark.parametrize("fixed_effects", [False, True])
def test_iv_matches_explicit_2sls(data, fixed_effects):
    syntax = "y ~ x + [d ~ z]" + (" | group" if fixed_effects else "")
    X = np.column_stack([np.ones(len(data)), data.x, data.d])
    Z = np.column_stack([np.ones(len(data)), data.x, data.z])
    if fixed_effects:
        dummies = pd.get_dummies(data.group, drop_first=True).to_numpy()
        X, Z = np.column_stack([X, dummies]), np.column_stack([Z, dummies])
    projected = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    expected = np.linalg.solve(projected.T @ X, projected.T @ data.y)
    fit = pf.feols(syntax, data)
    np.testing.assert_allclose(
        fit.coef().loc[["x", "d"]],
        expected[1:3],
        atol=1e-10,
        err_msg="2SLS coefficients",
    )
    expected_first = np.linalg.lstsq(Z, data.d, rcond=None)[0]
    np.testing.assert_allclose(
        fit.first_stage.model.coef().loc[["x", "z"]],
        expected_first[1:3],
        atol=1e-10,
        err_msg="published first-stage coefficients",
    )


def test_fixest_pipe_iv_syntax_is_rejected(data):
    with pytest.raises(FormulaSyntaxError):
        pf.feols("y ~ x | d ~ z", data)
    with pytest.raises(FormulaSyntaxError):
        pf.feols("y ~ x | group | d ~ z", data)


def test_joint_missing_sample_and_index(data):
    data.index = np.arange(len(data)) * 3 + 11
    data.iloc[0, data.columns.get_loc("z")] = np.nan
    data.iloc[1, data.columns.get_loc("w")] = np.nan
    data.iloc[2, data.columns.get_loc("y")] = np.nan
    fit = pf.feols("y ~ x + [d ~ z] | group", data, weights="w")
    reference = pf.feols("y ~ x + [d ~ z] | group", data.iloc[3:], weights="w")
    assert fit.model_matrix.dropped_row_index == frozenset([0, 1, 2])
    np.testing.assert_allclose(
        fit.coef(), reference.coef(), atol=1e-11, err_msg="joint IV estimation sample"
    )
    assert data.index[0] == 11


def test_redundant_endogenous_term_is_rejected(data):
    # The engine does not deduplicate a regressor that repeats the endogenous
    # variable; the term would occur in two roles.
    with pytest.raises(ValueError, match="occurs in both roles"):
        pf.feols("y ~ x + d + [d ~ z]", data)


@pytest.mark.parametrize(
    "source", ["y ~ x + [d ~ z + z2 - 1]", "y ~ x - 1 + [d ~ 1 + z + z2]"]
)
def test_iv_stage_intercepts_survive_normalization(data, source):
    data["z2"] = np.random.default_rng(432).normal(size=len(data))
    fit = pf.feols(source, data)
    replay = pf.feols(fit.model.formula, data)
    np.testing.assert_allclose(
        fit.coef(), replay.coef(), atol=1e-10, err_msg="IV formula replay"
    )
    # The first stage lists the excluded instruments first.
    pl.testing.assert_frame_equal(
        fit.first_stage.model.model_matrix.independent,
        fit.model_matrix.instruments,
        check_column_order=False,
    )


def test_prediction_reuses_polynomial_state(data):
    fit = pf.feols("y ~ poly(x, degree=2)", data)
    np.testing.assert_allclose(
        fit.predict(data.iloc[[2, 9, 18]]),
        fit.predict()[[2, 9, 18]],
        atol=1e-11,
        err_msg="fitted polynomial prediction state",
    )


def test_unseen_categories_and_fixed_effects(data):
    fit = pf.feols("y ~ x + C(group, omit=0)", data)
    new = data.iloc[:3].copy()
    new.loc[new.index[1], "group"] = 999
    assert np.isnan(fit.predict(new)[1])
    fe = pf.feols("y ~ x | group", data)
    assert np.isnan(fe.predict(new)[1])


def test_stepwise(data):
    fits = pf.feols("y ~ sw(x, d)", data)
    assert len(fits.to_list()) == 2


def test_multiple_responses_with_iv(data):
    data["y2"] = 2 * data.y
    fits = pf.feols("sw(y, y2) ~ x + [d ~ z]", data).to_list()
    assert len(fits) == 2
    np.testing.assert_allclose(
        fits[1].coef(), 2 * fits[0].coef(), atol=1e-10, err_msg="multiple IV outcomes"
    )


def test_two_sided_response_sum_is_one_model(data):
    """`y + y2 ~ x` is one formula with a two-column response, not two models."""
    data["y2"] = 2 * data.y
    with pytest.raises(TypeError, match="exactly one numeric dependent"):
        pf.feols("y + y2 ~ x", data)


def test_formula_nulls_mark_invalid_rows():
    """Engine contract: invalid inputs null every column of their term."""
    training = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [1.0, 2.0, 3.0, 4.0],
            "g": ["a", "b", "a", "b"],
            "f": ["u", "v", "u", "w"],
        }
    )
    model = formula.parse("y ~ x + C(g, omit='a') + C(g):x | f").fit(training)[0]
    predictors = model.select([formula.Role.Independent, formula.Role.FixedEffect])
    new = pl.DataFrame(
        {
            "x": [1.0, 2.0, None, 4.0],
            "g": ["a", "c", "b", None],
            "f": ["u", "u", "v", "zz"],
        }
    )
    nulls = predictors.transform(new).frame().select(pl.all().is_null()).to_pandas()
    pd.testing.assert_frame_equal(
        nulls,
        pd.DataFrame(
            {
                "x": [False, False, True, False],
                "C(g, omit='a')[`b`]": [False, True, False, True],
                "C(g)[`b`]:x": [False, True, True, True],
                "G(f, intercept=true)[group]": [False, False, False, True],
            }
        ),
    )
    training_nulls = model.transform(training.with_columns(g=pl.lit(None, pl.String)))
    assert training_nulls.frame()["C(g)[`b`]:x"].is_null().all()


def test_formula_fixed_effect_codes_and_term_state_are_stable():
    """Engine contract behind FE decoding and label-keyed demeaning caches."""
    data = pl.DataFrame(
        {
            "y": [1.0, 2.0, None, 4.0, 3.0],
            "x": [1.0, 2.0, 3.0, 5.0, 8.0],
            "f": ["u", "v", "u", "w", "v"],
        }
    )
    model = formula.parse("y ~ poly(x, degree=2) | f").fit(data)[0]
    reordered = model.transform(data.reverse())
    np.testing.assert_array_equal(
        reordered.fixed_effect("f").codes.to_numpy(),
        model.fixed_effect("f").codes.to_numpy()[::-1],
    )
    column = "poly(x, degree=2, raw=false)[1]"
    other = formula.parse("x ~ 1 + poly(x, degree=2)").fit(data)[0].frame()
    np.testing.assert_array_equal(other[column], model.frame()[column])


def test_demeaned_columns_shared_across_specifications_by_label(data):
    # The data column `log(x)` and the expression log(x) must not share a label.
    data["x"] = data.x.abs() + 1
    data["log(x)"] = data.z
    fits = pf.feols("y ~ x + sw(`log(x)`, log(x), poly(x, degree=2)) | group", data)
    for fit in fits.to_list():
        np.testing.assert_allclose(
            fit.coef(),
            pf.feols(fit.model.formula, data).coef(),
            atol=1e-10,
            err_msg=fit.model.formula,
        )


@pytest.mark.parametrize("source", ["C(group) ~ x", "y ~ x + [C(group) ~ z]"])
def test_categorical_response_is_rejected(data, source):
    with pytest.raises(TypeError, match="exactly one numeric"):
        pf.feols(source, data)


def test_boolean_and_zero_intercept(data):
    # A bool column is categorical: without an intercept both levels enter.
    data["treated"] = data.x > 0
    fit = pf.feols("y ~ 0 + treated + x", data)
    assert list(fit.coef().index) == ["C(treated)[`False`]", "C(treated)[`True`]", "x"]
    design = np.column_stack([~data.treated, data.treated, data.x]).astype(float)
    expected = np.linalg.lstsq(design, data.y, rcond=None)[0]
    np.testing.assert_allclose(
        fit.coef(), expected, atol=1e-11, err_msg="Boolean regressor without intercept"
    )
    np.testing.assert_allclose(
        fit.predict(data.iloc[:5]),
        (design @ expected)[:5],
        atol=1e-11,
        err_msg="Boolean prediction",
    )


def test_quoted_columns_and_missing_numeric_categories(data):
    data["category"] = pd.Categorical(data.group)
    data.loc[0, "category"] = np.nan
    data = data.rename(columns={"x": "x + other", "group": "g | group"})
    fit = pf.feols("y ~ `x + other` + C(category, omit=0) | `g | group`", data)
    # Quoted names keep their backticks in the coefficient labels.
    assert fit.coef().index[0] == "`x + other`"
    assert fit.model_matrix.dropped_row_index == frozenset([0])
    assert len(fit.predict(data.iloc[1:4])) == 3


def test_i_matches_categorical_encoding(data):
    via_i = pf.feols("y ~ x + i(group, omit=0)", data)
    via_c = pf.feols("y ~ x + C(group, omit=0)", data)
    pd.testing.assert_series_equal(via_i.coef(), via_c.coef())


@pytest.mark.parametrize(
    "source",
    ["y ~ x + [d ~ z] + [x ~ z]", "y ~ x + [d ~ [x ~ z]]", "y ~ x + [d ~ z | group]"],
)
def test_unsupported_iv_shapes_are_rejected(data, source):
    with pytest.raises(FormulaSyntaxError, match=r"not supported|Only one"):
        pf.feols(source, data)


def test_formula_child_terms_match_parent_terms():
    """Engine contract behind sharing included instruments with the main equation."""
    data = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 6.0],
            "x": [1.0, 2.0, 4.0, 3.0, 5.0],
            "d": [2.0, 1.0, 3.0, 5.0, 4.0],
            "z": [1.0, 3.0, 2.0, 5.0, 4.0],
        }
    )
    model = formula.parse("y ~ poly(x, degree=2) + [d ~ poly(x, degree=2) + z]").fit(
        data
    )[0]
    child = model.children(formula.Role.Independent)[0]
    parent = model.select(formula.Role.Independent).frame()
    instruments = child.select(formula.Role.Independent).frame()
    for column in (
        "poly(x, degree=2, raw=false)[1]",
        "poly(x, degree=2, raw=false)[2]",
    ):
        np.testing.assert_array_equal(instruments[column], parent[column])
    # Provenance, not the label, identifies the child's intercept.
    assert [
        column.data.name
        for column in child.columns(formula.Role.Independent)
        if not column.term
    ] == ["1"]


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
def test_native_varying_slopes_match_dense_design(data, intercept, weighted):
    groups = pd.get_dummies(data.group).to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(data)), data.x, groups * data.d.to_numpy()[:, None]]
    )
    if intercept:
        design = np.column_stack([design, groups])
    weights = data.w.to_numpy() if weighted else np.ones(len(data))
    expected = np.linalg.lstsq(
        design * np.sqrt(weights[:, None]), data.y * np.sqrt(weights), rcond=None
    )[0]
    effect = "group[d]" if intercept else "group[[d]]"
    fit = pf.feols(f"y ~ x | {effect}", data, weights="w" if weighted else None)
    np.testing.assert_allclose(fit.coef().loc["x"], expected[1], atol=1e-9)
    np.testing.assert_allclose(fit.resid(), data.y - design @ expected, atol=1e-8)
    assert ("Intercept" in fit.coef().index) is not intercept
    replay = pf.feols(fit.model.formula, data, weights="w" if weighted else None)
    np.testing.assert_allclose(replay.coef(), fit.coef(), atol=1e-10)


def test_native_encoding_survives_sample_filtering(data):
    # One group disappears with missing responses; another is a singleton.
    data["group"] = data.group.astype(str)
    data.loc[data.group == "0", "y"] = np.nan
    data.loc[1, "group"] = "singleton"
    data["second"] = (np.arange(len(data)) % 3).astype(str)
    fit = pf.feols("y ~ x | group:second", data)
    retained = data.drop(index=list(fit.model_matrix.dropped_row_index))
    groups = pd.get_dummies(retained.group + ":" + retained.second).to_numpy(
        dtype=float
    )
    design = np.column_stack([retained.x, groups])
    expected = design @ np.linalg.lstsq(design, retained.y, rcond=None)[0]
    np.testing.assert_allclose(
        fit.predict(retained, atol=1e-12, btol=1e-12), expected, atol=1e-8
    )
    recovered = fit.fixef()
    assert not recovered.empty
    new = retained.iloc[:3].copy()
    new.iloc[1, new.columns.get_loc("group")] = "unseen"
    assert np.isnan(fit.predict(new)[1])


def test_native_multiverse_matches_explicit_models(data):
    fits = pf.feols("y ~ mvsw(x, d)", data).to_list()
    assert len(fits) == 4
    for fit in fits:
        np.testing.assert_allclose(
            fit.coef(), pf.feols(fit.model.formula, data).coef(), atol=1e-10
        )


@pytest.mark.parametrize(
    "effect, dense",
    [
        ("group[d]", "C(group):d | group"),
        ("group[[d]]", "C(group):d"),
        ("group[d, z]", "C(group):d + C(group):z | group"),
        ("group + group[[d]]", "C(group):d | group"),
    ],
)
@pytest.mark.parametrize("weights_type", ["aweights", "fweights"])
@pytest.mark.parametrize("iv", [False, True])
def test_native_slopes_preserve_estimates_and_sample(
    data, effect, dense, weights_type, iv
):
    """Absorbed slopes match explicitly interacted dummies."""
    data["w"] = np.arange(len(data)) % 3 + 1
    data.loc[3, "d"] = np.nan
    data["z2"] = np.random.default_rng(427).normal(size=len(data))
    regressor = "[x ~ z2]" if iv else "x"
    options = dict(weights="w", weights_type=weights_type, vcov={"CRV1": "group"})
    fit = pf.feols(f"y ~ {regressor} | {effect}", data, **options)
    reference = pf.feols(f"y ~ {regressor} + {dense}", data, **options)
    np.testing.assert_allclose(
        fit.coef().loc["x"], reference.coef().loc["x"], atol=1e-8
    )
    assert (
        fit.model_matrix.dropped_row_index == reference.model_matrix.dropped_row_index
    )
    with pytest.raises(NotImplementedError, match="varying slopes"):
        fit.predict()


def test_native_stepwise_slopes_keep_separate_demeaning_caches(data):
    fits = pf.feols("y ~ x | sw(group, group[d], group[[d]], group[z])", data)
    for fit in fits.to_list():
        single = pf.feols(fit.model.formula, data)
        np.testing.assert_allclose(fit.coef(), single.coef(), atol=1e-10)
        np.testing.assert_allclose(fit.se(), single.se(), atol=1e-10)
