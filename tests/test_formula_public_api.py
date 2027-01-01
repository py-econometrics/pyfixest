"""Formula behavior that users see through estimation and prediction."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import FactorEvaluationError, FormulaSyntaxError


@pytest.fixture(scope="module")
def test_data():
    """Generate test data for compatibility tests."""
    return pf.get_data(N=500, seed=12345)


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "Y": rng.normal(size=100),
            "X1": rng.normal(size=100),
            "X2": rng.normal(size=100),
            "Z1": rng.normal(size=100),
            "f1": rng.integers(0, 5, size=100),
            "f2": rng.integers(0, 3, size=100),
        }
    )


@pytest.mark.parametrize(
    "formula,expected_n_models",
    [
        ("Y ~ X1", 1),
        ("Y ~ sw(X1)", 1),
        ("Y ~ csw(X1)", 1),
        ("Y ~ sw0(X1)", 2),
        ("Y ~ csw0(X1)", 2),
        ("Y ~ X1 | sw0(f1)", 2),
        ("Y ~ X1 | csw0(f1)", 2),
        ("Y ~ csw(X1, X2):Z1", 2),
        ("Y ~ csw0(X1, X2):Z1", 3),
        ("Y ~ csw0(1 + X1, X2):Z1", 3),
        ("Y ~ csw(X1, X2)*Z1", 2),
        ("Y ~ f3*sw(X1, X2)", 2),
        ("Y ~ Z1*csw(X1, X2)", 2),
        ("Y ~ X1 + X2 + Z1 - csw(X1, X2)", 2),
        ("Y ~ X1 | csw(f1, f2):f3", 2),
        ("Y ~ sw(X1, X2)", 2),
        ("Y ~ csw(X1, X2)", 2),
        ("Y ~ sw0(X1, X2)", 3),
        ("Y ~ csw0(X1, X2)", 3),
        ("sw(Y, Y2) ~ X1", 2),
        ("Y ~ X1 | sw(f1, f2)", 2),
        ("Y ~ mvsw(X1, X2)", 4),
        ("Y ~ mvsw(X1, X2, Z1)", 8),
        ("Y ~ mvsw(X1, X2) | f1", 4),
        ("Y ~ sw(X1, X2) | csw(f1, f2)", 4),  # 2 x 2
    ],
)
def test_correct_number_of_models(test_data, formula: str, expected_n_models: int):
    """Verify the correct number of models are generated from multiple estimation syntax."""
    fit = pf.feols(formula, data=test_data)

    n_models = len(fit.to_list()) if hasattr(fit, "to_list") else 1

    assert n_models == expected_n_models, (
        f"Expected {expected_n_models} models for '{formula}', got {n_models}"
    )


def test_stepwise_call_over_several_lines_matches_single_line(test_data):
    """A triple-quoted formula with one stepwise argument per line fits the same models."""
    multiline = """
    Y ~ csw(
        X1,
        X2,
        f2
    )
    | f1
    """
    fit_multiline = pf.feols(multiline, data=test_data).to_list()
    fit_single_line = pf.feols("Y ~ csw(X1, X2, f2) | f1", data=test_data).to_list()

    assert [fit.model.formula for fit in fit_multiline] == [
        "Y ~ X1 | f1",
        "Y ~ X1 + X2 | f1",
        "Y ~ X1 + X2 + f2 | f1",
    ]
    for multiline_fit, single_line_fit in zip(
        fit_multiline, fit_single_line, strict=True
    ):
        np.testing.assert_allclose(multiline_fit.coef(), single_line_fit.coef())


def test_transformed_dependent_matches_precomputed_column(test_data):
    """`I(Y + Y2)` estimates the summed outcome, not two separate models."""
    data = test_data.dropna().copy()
    data["Y_sum"] = data["Y"] + data["Y2"]

    transformed = pf.feols("I(Y + Y2) ~ X1", data)
    precomputed = pf.feols("Y_sum ~ X1", data)

    np.testing.assert_allclose(
        transformed.coef().to_numpy(), precomputed.coef().to_numpy()
    )


def test_multisource_endogenous_term_matches_precomputed_column(
    data: pd.DataFrame,
) -> None:
    """One endogenous term may depend on multiple source columns."""
    precomputed = data.assign(X1_plus_X2=data["X1"] + data["X2"])

    inline = pf.feols("Y ~ 1 + [I(X1 + X2) ~ Z1]", data=data)
    column = pf.feols("Y ~ 1 + [X1_plus_X2 ~ Z1]", data=precomputed)

    np.testing.assert_allclose(inline.coef().to_numpy(), column.coef().to_numpy())
    np.testing.assert_allclose(inline.se().to_numpy(), column.se().to_numpy())


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ X1 + i(f1)",
        "Y ~ X1 + C(f1)",
        "Y ~ X1 | f1",
        "Y ~ X1 | f1:f2",
        # The levels are evaluated rather than read off a column.
        "Y ~ X1 + C(f1 + f2)",
        "Y ~ C(f1 + f2):X1",
        # The state of the fit is used for new data.
        "Y ~ scale(X1) + poly(X2, 2)",
    ],
)
def test_predictions_on_new_data_match_the_fit(data: pd.DataFrame, fml: str) -> None:
    fit = pf.feols(fml, data=data)
    pred = fit.predict(newdata=data.iloc[:20])

    assert pred.shape[0] == 20
    assert np.all(np.isfinite(pred))
    # atol covers the lsqr tolerance used to recover fixed effects.
    np.testing.assert_allclose(pred, fit.predict()[:20], atol=1e-4)


def test_prediction_preserves_fitted_reference() -> None:
    """Prediction retains the fitted reference when new data lacks its rows."""
    train = pd.DataFrame(
        {
            "Y": [9.0, 11.0, 19.0, 21.0, 29.0, 31.0],
            "f": pd.Categorical(
                ["a1", "a1", "a2", "a2", "a3", "a3"],
                categories=["a0", "a1", "a2", "a3"],
            ),
        }
    )
    # Ignore unused a0 and fit with a1 as the reference.
    fit = pf.feols("Y ~ i(f)", data=train)

    # Omit the rows of the fitted reference a1.
    newdata = pd.DataFrame({"f": pd.Categorical(["a2", "a3"], dtype=train["f"].dtype)})
    np.testing.assert_allclose(
        fit.predict(newdata=newdata),
        [20.0, 30.0],
        rtol=1e-10,
        atol=1e-10,
        err_msg="Predictions must preserve the fitted group means",
    )


def test_unseen_level_of_transformed_categorical_is_nan(data: pd.DataFrame) -> None:
    """Only rows whose *evaluated* level is unseen are dropped to NaN."""
    fit = pf.feols("Y ~ C(f1 + f2)", data=data)

    newdata = data.iloc[:20].copy()
    newdata.loc[newdata.index[0], "f2"] = 100
    with pytest.warns(UserWarning, match="1 of 20 predictions are NaN"):
        pred = fit.predict(newdata=newdata)

    assert np.isnan(pred[0])
    assert np.all(np.isfinite(pred[1:]))


@pytest.mark.parametrize(
    "formula",
    [
        "b ~ X1",
        "Y ~ b",
        "Y ~ b*X1",
        "Y ~ b:f1 | f2",
        "Y ~ i(f1, b)",
        "Y ~ I(b*X1) + scale(b)",
        "Y ~ 1 + [X1 ~ b]",
        "Y ~ C(b)",
        "Y ~ i(b, X1, ref=True)",
        # One use as a factor does not make the others categorical.
        "Y ~ b:X1 + C(b)",
        "Y ~ X1 + b:X1 | b",
    ],
)
def test_booleans_are_zero_one_columns(data, formula):
    """A Boolean fits the same model as the integers 0 and 1."""
    frame = data.assign(b=data["X2"] > 0)
    boolean = pf.feols(formula, data=frame)
    number = pf.feols(formula.replace("True", "1"), data=frame.astype({"b": "int64"}))
    np.testing.assert_allclose(boolean.coef(), number.coef())


def test_fixed_effects_do_not_depend_on_the_order_of_the_rows(data):
    """The first level in sorted order is the reference, not the first row's."""
    frame = data.assign(g=data["f2"].map({0: "b", 1: "c", 2: "a"}))
    formula = "Y ~ X1 | f1 + g"
    expected = pf.feols(formula, data=frame).fixef()
    shuffled = pf.feols(formula, data=frame.sample(frac=1, random_state=1)).fixef()
    pd.testing.assert_frame_equal(shuffled, expected)
    reference = expected.query("variable == 'g' and level == 'a'")
    assert reference["coefficient"].tolist() == [0.0]


@pytest.mark.parametrize(
    "formula, names",
    [
        ("Y ~ C(k)", ["Intercept", "k::1", "k::2"]),
        ("Y ~ i(k, X1, ref=1)", ["Intercept", "k::0:X1", "k::2:X1"]),
        (
            "Y ~ i(k, C(b), ref=1, ref2=False)",
            ["Intercept", "b::True:k::0", "b::True:k::2"],
        ),
        ("Y ~ g", ["Intercept", "g::`b:c`", "g::d"]),
        ("Y ~ X1 + [X2 ~ C(k)]", ["Intercept", "X1", "X2"]),
    ],
)
def test_coefficients_have_short_names(data, formula, names):
    k = np.arange(len(data)) % 3
    frame = data.assign(k=k, b=data["X2"] > 0, g=np.array(["a", "b:c", "d"])[k])
    fit = pf.feols(formula, data=frame)
    assert fit.coef().index.tolist() == names
    assert fit.model_matrix.independent.columns.tolist() == names
    if not formula.endswith("]"):
        np.testing.assert_allclose(fit.predict(newdata=frame), fit.predict())


@pytest.mark.parametrize("fixed_effects", ["", " | f1"])
def test_models_of_one_call_can_share_coefficient_names(data, fixed_effects):
    """`k::2` is another column in each model."""
    frame = data.assign(k=np.arange(len(data)) % 4)
    terms = ["i(k, X1, ref=1)", "i(k, X1, bin={'2': [2, 3]})"]
    multi = pf.feols(f"Y ~ sw({', '.join(terms)}){fixed_effects}", data=frame)
    for fit, term in zip(multi.to_list(), terms, strict=True):
        alone = pf.feols(f"Y ~ {term}{fixed_effects}", data=frame)
        assert "k::2:X1" in fit.coef().index
        pd.testing.assert_series_equal(fit.coef(), alone.coef())


def test_two_coefficients_of_a_model_cannot_have_the_same_name(data):
    bins = ["bin={'low': [0, 1]}", "bin={'low': [1, 2]}"]
    formula = "Y ~ " + " + ".join(f"i(k, X1, {bin_})" for bin_ in bins)
    with pytest.raises(ValueError, match="both have the coefficient name `k::low:X1`"):
        pf.feols(formula, data=data.assign(k=np.arange(len(data)) % 4))


def test_booleans_keep_their_levels(data):
    """The levels of a Boolean are `False` and `True`, also of a fixed effect."""
    frame = data.assign(b=data["X2"] > 0)
    assert pf.feols("Y ~ C(b)", data=frame).coef().index[1] == "b::True"
    fit = pf.feols("Y ~ i(b, ref=True)", data=frame)
    assert fit.coef().index[1] == "b::False"
    fixed_effects = pf.feols("Y ~ X1 | b", data=frame).fixef()
    assert fixed_effects["level"].tolist() == ["False", "True"]


def test_a_number_names_the_level_of_a_categorical(data):
    frame = data.assign(k=pd.Categorical(data["f2"]))
    fit = pf.feols("Y ~ i(k, ref=1)", data=frame)
    quoted = pf.feols("Y ~ i(k, ref='1')", data=frame)
    np.testing.assert_allclose(fit.coef(), quoted.coef())


def test_booleans_in_new_data_are_zero_one_columns(data):
    frame = data.assign(b=data["X2"] > 0)
    fit = pf.feols("Y ~ b:X1 + C(b)", data=frame)
    np.testing.assert_allclose(fit.predict(newdata=frame.iloc[:10]), fit.predict()[:10])
    with pytest.raises(FactorEvaluationError, match="expected bool, received i64"):
        fit.predict(newdata=frame.iloc[:10].astype({"b": "int64"}))


def test_a_factor_of_one_model_does_not_change_another_model(data):
    """`C(b)` in the second model leaves `b` a number in the first."""
    frame = data.assign(b=data["X2"] > 0)
    first, _ = pf.feols("Y ~ sw(b:X1, C(b))", data=frame).to_list()
    alone = pf.feols("Y ~ b:X1", data=frame)
    pd.testing.assert_series_equal(first.coef(), alone.coef())


def test_multiple_estimation_warns_about_the_shared_sample(data):
    """Every model uses the rows that all models can use."""
    data.loc[:9, "X2"] = np.nan
    with pytest.warns(UserWarning, match="Dropped 10 rows .* 3 models of this call"):
        multi = pf.feols("Y ~ csw0(X1, X2)", data=data)
    complete = data.dropna()
    for fit, formula in zip(
        multi.to_list(), ["Y ~ 1", "Y ~ X1", "Y ~ X1 + X2"], strict=True
    ):
        np.testing.assert_allclose(fit.coef(), pf.feols(formula, complete).coef())


def test_models_that_read_the_same_incomplete_columns_do_not_warn(data):
    """Each model alone would lose the same rows, those without an outcome."""
    data.loc[:9, "Y"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi = pf.feols("Y ~ csw(X1, X2)", data=data)
    assert [fit._N for fit in multi.to_list()] == [90, 90]


def test_shared_sample_warning_leaves_out_undefined_values(data):
    data = data.assign(X1=1.0 + data.X1.abs())
    data.loc[:9, "X1"] = -1.0
    data.loc[10:14, "X2"] = np.nan
    with pytest.warns(UserWarning, match="Dropped 5 rows with a missing value"):
        multi = pf.feols("Y ~ sw(log(X1), X2)", data=data)
    assert [fit._N for fit in multi.to_list()] == [85, 85]


@pytest.mark.parametrize(
    ("function", "expected"),
    [("abs", np.abs), ("log2", np.log2), ("log10", np.log10), ("log1p", np.log1p)],
)
def test_functions_have_the_values_of_numpy(data, function, expected):
    frame = data.assign(x=data["X1"].abs() + 0.1, z=lambda d: expected(d["x"]))
    fit = pf.feols(f"Y ~ {function}(x)", data=frame)
    np.testing.assert_allclose(fit.coef(), pf.feols("Y ~ z", data=frame).coef())


@pytest.mark.parametrize(
    "formula", ["Y ~ f1", "Y ~ C(f1)", "Y ~ X1 | f1", "Y ~ i(f1, X1)"]
)
def test_predict_accepts_any_number_type(data, formula):
    """Levels are compared by value, so 1.5 is a value of `f1` but not a level."""
    fit = pf.feols(formula, data=data.astype({"f1": "int64"}))
    newdata = data.iloc[:6].reset_index(drop=True)
    expected = fit.predict(newdata=newdata)
    for dtype in ["int8", "float64"]:
        actual = fit.predict(newdata=newdata.astype({"f1": dtype}))
        np.testing.assert_allclose(actual, expected)

    # pandas turns whole numbers with a missing value into decimals
    actual = fit.predict(newdata=newdata.assign(f1=[1.5, None, *newdata["f1"][2:]]))
    np.testing.assert_allclose(actual[2:], expected[2:])
    assert np.isnan(actual[:2]).tolist() == [formula != "Y ~ f1", True]


@pytest.mark.parametrize("formula", ["Y ~ X1 + g", "Y ~ X1 | g"])
@pytest.mark.parametrize("dtype", ["str", "category"])
def test_predict_compares_text_and_categories_by_their_text(data, formula, dtype):
    text = data["f1"].map(dict(enumerate("abcde")))
    fit = pf.feols(formula, data=data.assign(g=text.astype(dtype)))
    expected = fit.predict()[:10]
    newdata, text = data[:10], text[:10]
    some_levels = text.astype("category")
    another_order = pd.Categorical(text, categories=[*"edcba"])
    for values in [text, some_levels, another_order]:
        actual = fit.predict(newdata=newdata.assign(g=values))
        np.testing.assert_allclose(actual, expected)

    with pytest.warns(UserWarning, match="1 of 10 predictions are NaN"):
        actual = fit.predict(newdata=newdata.assign(g=["unknown", *text[1:]]))
    assert np.isnan(actual[0])
    np.testing.assert_allclose(actual[1:], expected[1:])


def test_predict_accepts_whole_numbers_for_decimals(data):
    fit = pf.feols("Y ~ X1", data=data)
    actual = fit.predict(newdata=pd.DataFrame({"X1": [1, 2]}))
    expected = fit.predict(newdata=pd.DataFrame({"X1": [1.0, 2.0]}))
    np.testing.assert_allclose(actual, expected)


def test_the_suggested_comparison_drops_missing_values(data):
    data.loc[:9, "X1"] = np.nan
    with pytest.raises(FormulaSyntaxError) as error:
        pf.feols("Y ~ I(X1 > 0)", data=data)
    suggestion = re.search(r"data\['d'\] = (.*)`\.", str(error.value))
    assert suggestion is not None
    data["d"] = eval(suggestion[1].replace("'x'", "'X1'"), {"data": data})
    fit = pf.feols("Y ~ d", data=data)
    complete = data[10:].assign(d=lambda frame: (frame["X1"] > 0).astype(int))
    assert fit.sample_info.n_rows == 90
    np.testing.assert_allclose(fit.coef(), pf.feols("Y ~ d", data=complete).coef())


def test_a_product_of_a_variable_with_itself_is_the_variable(data):
    fit = pf.feols("Y ~ X1:X1", data=data)
    pd.testing.assert_series_equal(fit.coef(), pf.feols("Y ~ X1", data=data).coef())


def test_standardize_divides_by_the_number_of_rows(data):
    """`standardize()` divides by n, `scale()` by n - 1, as in formulaic."""
    frame = data.assign(z=lambda d: (d["X1"] - d["X1"].mean()) / d["X1"].std(ddof=0))
    fit = pf.feols("Y ~ standardize(X1)", data=frame)
    np.testing.assert_allclose(fit.coef(), pf.feols("Y ~ z", data=frame).coef())
    scaled = pf.feols("Y ~ scale(X1)", data=frame)
    ratio = fit.coef().iloc[1] / scaled.coef().iloc[1]
    np.testing.assert_allclose(ratio, np.sqrt(99 / 100))


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("X1*X2 + Z1", ["X1", "X2", "Z1", "X1:X2"]),
        ("X1:X2 + X2 + X1", ["X2", "X1", "X1:X2"]),
    ],
)
def test_interactions_come_after_regressors_of_one_variable(data, formula, expected):
    fit = pf.feols(f"Y ~ {formula}", data=data)
    assert [*fit.coef().index] == ["Intercept", *expected]


def test_sw0_in_a_product_starts_without_it(data):
    fits = pf.feols("Y ~ sw0(X1, X2):Z1", data=data).to_list()
    names = [[*fit.coef().index][1:] for fit in fits]
    assert names == [[], ["X1:Z1"], ["X2:Z1"]]


def test_numbers_in_an_object_column_are_one_slope(data):
    data["o"] = data["f1"].astype(object)
    fit = pf.feols("Y ~ o", data=data)
    np.testing.assert_allclose(fit.coef(), pf.feols("Y ~ f1", data=data).coef())
    assert len(pf.feols("Y ~ C(o)", data=data).coef()) == data["f1"].nunique()


@pytest.mark.parametrize("ref", ["1", "'1'"])
def test_reference_of_a_categorical_is_found_by_its_text(data, ref):
    frame = data.astype({"f1": "category"})
    fit = pf.feols(f"Y ~ i(f1, ref={ref})", data=frame)
    expected = pf.feols("Y ~ i(f1, ref=1)", data=data)
    pd.testing.assert_series_equal(fit.coef(), expected.coef())


@pytest.mark.parametrize(
    "product, formula", [("X1:X1", "X1"), ("i(f1, X2):X2", "i(f1, X2)")]
)
def test_a_product_keeps_each_variable_once(data, product, formula):
    """`i(f1, X2):X2` has slopes of `X2`, not of its square as in `fixest`."""
    fit = pf.feols(f"Y ~ {product}", data=data)
    expected = pf.feols(f"Y ~ {formula}", data=data)
    pd.testing.assert_series_equal(fit.coef(), expected.coef())


def test_transformations_use_only_the_estimation_rows(data):
    """A row without an outcome does not move the mean that `scale()` subtracts."""
    data.loc[:9, "Y"] = np.nan
    complete = data.dropna()
    fit = pf.feols("Y ~ scale(X1) + poly(X2, 2)", data=data)
    reference = pf.feols("Y ~ scale(X1) + poly(X2, 2)", data=complete)
    np.testing.assert_allclose(fit.coef(), reference.coef())


def test_fe_unseen_combination_predicts_nan(data):
    """A new pair of individually seen levels is an unseen level."""
    frame = data.copy()
    frame["f2"] = frame.f1 % 2
    fit = pf.feols("Y ~ X1 | f1:f2", data=frame)
    newdata = frame.iloc[:10].copy()
    newdata.loc[0, "f2"] = 1 - newdata.loc[0, "f2"]
    with pytest.warns(UserWarning, match="1 of 10 predictions are NaN"):
        prediction = fit.predict(newdata=newdata)
    assert np.isnan(prediction[0])
    np.testing.assert_allclose(
        prediction[1:],
        fit.predict(newdata=frame.iloc[1:10]),
        rtol=0,
        atol=1e-10,
        err_msg="seen FE combinations",
    )


@pytest.mark.parametrize(
    "formula, equivalent",
    [
        # A power of terms expands to their interactions; it is not arithmetic.
        ("Y ~ X1 + X1^2", ["Y ~ X1"]),
        ("Y ~ (X1 + X2)^2", ["Y ~ X1 + X2 + X1:X2"]),
        ("Y ~ (X1 + X2)**2 | f1", ["Y ~ X1 + X2 + X1:X2 | f1"]),
        # Operators next to a stepwise call apply to every step.
        ("Y ~ csw(X1, X2):Z1", ["Y ~ X1:Z1", "Y ~ X1:Z1 + X2:Z1"]),
        ("Y ~ Z1*sw(X1, X2)", ["Y ~ Z1*X1", "Y ~ Z1*X2"]),
        ("Y ~ X1 | sw(f1, f2):f3", ["Y ~ X1 | f1:f3", "Y ~ X1 | f2:f3"]),
    ],
)
def test_operators_expand_terms(test_data, formula, equivalent):
    data = test_data.dropna()
    fit = pf.feols(formula, data=data)
    fits = fit.to_list() if hasattr(fit, "to_list") else [fit]
    for expanded, single in zip(fits, equivalent, strict=True):
        pd.testing.assert_series_equal(
            expanded.coef(), pf.feols(single, data=data).coef(), rtol=1e-8
        )


def test_unseen_level_of_a_factor_without_coefficients_is_nan(data):
    """A factor with one fitted level has no coefficient, but new levels are still unseen."""
    fit = pf.feols("Y ~ C(g)", data=data.assign(g="a"))
    prediction = fit.predict(newdata=pd.DataFrame({"g": ["a", "b"]}))

    assert np.isnan(prediction).tolist() == [False, True]


def test_first_stage_predicts_without_the_endogenous_variable(data):
    first_stage = pf.feols("Y ~ X1 + [X2 ~ Z1]", data=data).first_stage.model

    np.testing.assert_allclose(
        first_stage.predict(newdata=data.drop(columns="X2")), first_stage.predict()
    )
