"""Formula behavior that users see through estimation and prediction."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import (
    FixedEffectEvaluationError,
    FormulaSyntaxError,
)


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


@pytest.mark.parametrize(
    "formula,expected_n_models",
    [
        ("Y ~ csw(X1, X1)", 1),
        ("Y ~ X1 + sw0(X1, X2)", 2),
        ("Y ~ csw(X1, X2) + [X2 ~ Z1]", 1),
        ("Y ~ csw0(X2, X1) + [X2 ~ Z1]", 2),
        ("Y ~ X1 + [X2 ~ Z1] + sw0(Z2, X2)", 2),
    ],
)
def test_duplicate_stepwise_models_warn(
    test_data, formula: str, expected_n_models: int
):
    """Steps that parse to the same model warn instead of silently collapsing."""
    with pytest.warns(UserWarning, match="parse to the same model"):
        fit = pf.feols(formula, data=test_data)

    assert len(fit.to_list()) == expected_n_models


@pytest.mark.parametrize(
    "formula,kwargs",
    [
        ("Y ~ X1 + csw(X1, X2)", {}),
        ("Y ~ csw(X1, Z2) + [X2 ~ Z1]", {}),
        ("Y ~ X1", {"fsplit": "f1"}),
    ],
)
def test_distinct_stepwise_models_do_not_warn(test_data, formula: str, kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*parse to the same model", category=UserWarning
        )
        pf.feols(formula, data=test_data, **kwargs)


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


def test_explicit_no_fe_coefficients_match(test_data):
    """Verify Y ~ X1 | 1 produces same coefficients as Y ~ X1."""
    fit_implicit = pf.feols("Y ~ X1", data=test_data)
    fit_explicit = pf.feols("Y ~ X1 | 1", data=test_data)

    assert np.allclose(fit_implicit.coef().values, fit_explicit.coef().values)
    assert np.allclose(fit_implicit.se().values, fit_explicit.se().values)


def test_explicit_no_fe_iv_coefficients_match(test_data):
    """An explicit `| 1` leaves the coefficients of an IV model unchanged."""
    fit_implicit = pf.feols("Y ~ 1 + [Y2 ~ X1]", data=test_data)
    fit_explicit = pf.feols("Y ~ 1 + [Y2 ~ X1] | 1", data=test_data)

    assert np.allclose(fit_implicit.coef().values, fit_explicit.coef().values)
    assert np.allclose(fit_implicit.se().values, fit_explicit.se().values)


def test_transformed_dependent_matches_precomputed_column(test_data):
    """`I(Y + Y2)` estimates the summed outcome, not two separate models."""
    data = test_data.dropna().copy()
    data["Y_sum"] = data["Y"] + data["Y2"]

    transformed = pf.feols("I(Y + Y2) ~ X1", data)
    precomputed = pf.feols("Y_sum ~ X1", data)

    np.testing.assert_allclose(
        transformed.coef().to_numpy(), precomputed.coef().to_numpy()
    )


def test_transformed_endogenous_matches_precomputed_column(data: pd.DataFrame) -> None:
    """Transforming the endogenous variable inline equals transforming it in the data."""
    precomputed = data.assign(exp_X2=np.exp(data["X2"]))

    inline = pf.feols("Y ~ X1 + [exp(X2) ~ Z1]", data=data)
    column = pf.feols("Y ~ X1 + [exp_X2 ~ Z1]", data=precomputed)

    np.testing.assert_allclose(inline.coef().to_numpy(), column.coef().to_numpy())
    np.testing.assert_allclose(inline.se().to_numpy(), column.se().to_numpy())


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
        # Categorical factors whose levels are *evaluated* rather than read off
        # a column: ModelSpec.factor_variables reports X2, not floor(X2).
        "Y ~ X1 + C(np.floor(X2))",
        "Y ~ X1 + C(np.floor(center(X2)))",
        "Y ~ C(np.floor(X2)):X1",
        "Y ~ X1 + C(f1 + f2)",
    ],
)
def test_model_spec_get_model_matrix_prediction_roundtrip(
    data: pd.DataFrame, fml: str
) -> None:
    """Stored ModelSpec round-trips: seen rows predict, and match in-sample fits."""
    fit = pf.feols(fml, data=data)
    pred = fit.predict(newdata=data.iloc[:20])

    assert pred.shape[0] == 20
    assert np.all(np.isfinite(pred))
    # atol covers the lsqr tolerance used to recover fixed effects.
    np.testing.assert_allclose(pred, fit.predict()[:20], atol=1e-4)


def test_prediction_preserves_fitted_reference() -> None:
    """Prediction retains the fitted reference despite new category metadata."""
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

    # Omit fitted reference a1 and reverse the remaining category order.
    newdata = pd.DataFrame({"f": pd.Categorical(["a2", "a3"], categories=["a3", "a2"])})
    np.testing.assert_allclose(
        fit.predict(newdata=newdata),
        [20.0, 30.0],
        rtol=1e-10,
        atol=1e-10,
        err_msg="Predictions must preserve the fitted group means",
    )


def test_unseen_level_of_transformed_categorical_is_nan(data: pd.DataFrame) -> None:
    """Only rows whose *evaluated* level is unseen are dropped to NaN."""
    fit = pf.feols("Y ~ C(np.floor(X2))", data=data)

    newdata = data.iloc[:20].copy()
    newdata.loc[newdata.index[0], "X2"] = 1e6
    pred = fit.predict(newdata=newdata)

    assert np.isnan(pred[0])
    assert np.all(np.isfinite(pred[1:]))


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


@pytest.mark.parametrize("term", ["f1", "f1:f2"])
@pytest.mark.parametrize(
    "dtype, query_dtype",
    [
        ("float64", "int64"),
        ("int64", "float64"),
        ("int64", "int32"),
        ("int64", "Int64"),
        ("bool", "int64"),
        ("int64", "bool"),
        ("category", "int64"),
        ("string", "category"),
        (pd.CategoricalDtype([0, 1]), pd.CategoricalDtype([0, 1, 2])),
        (pd.CategoricalDtype([0, 1]), pd.CategoricalDtype([0, 1], ordered=True)),
    ],
)
def test_fe_prediction_requires_fitted_dtype(data, term, dtype, query_dtype):
    """Equal label values do not bypass the fitted dtype contract."""
    frame = data.copy()
    frame["f1"] = (frame.f1 % 2).astype(dtype)
    fit = pf.feols(f"Y ~ X1 | {term}", data=frame)
    newdata = frame.iloc[:10].copy()
    np.testing.assert_allclose(
        fit.predict(newdata=newdata),
        fit.predict()[:10],
        rtol=0,
        atol=1e-10,
        err_msg="FE predictions with the fitted dtype",
    )
    newdata["f1"] = newdata.f1.astype(query_dtype)
    with pytest.raises(
        FixedEffectEvaluationError, match=r"`f1` has dtype .* fitted on dtype"
    ):
        fit.predict(newdata=newdata)


@pytest.mark.parametrize("term", ["f1", "f1:f2"])
@pytest.mark.parametrize("prediction", [False, True])
@pytest.mark.parametrize("kind", ["numeric", "string", "mixed", "missing"])
def test_fe_rejects_object_dtype(data, term, prediction, kind):
    """Object columns are rejected before factorization or prediction lookup."""
    frame = data.copy()
    fit = pf.feols(f"Y ~ X1 | {term}", data=frame) if prediction else None
    frame["f1"] = frame.f1.astype(object)
    if kind == "string":
        frame["f1"] = frame.f1.astype(str).astype(object)
    elif kind == "mixed":
        frame.loc[0, "f1"] = True
    elif kind == "missing":
        frame["f1"] = pd.Series(None, index=frame.index, dtype=object)
    with pytest.raises(
        FixedEffectEvaluationError,
        match=r"`f1` has unsupported object dtype.*explicit dtype",
    ):
        if fit is not None:
            fit.predict(newdata=frame.iloc[:10])
        else:
            pf.feols(f"Y ~ X1 | {term}", data=frame)


@pytest.mark.parametrize(
    "expression",
    [
        "I(f1 * 10)",
        "f1:{f1 // 2}",
        "I(center(f1))",
        "C(f1)",
        "Q('f1')",
        "f1:relabel(f2)",
        "f1:2",
        "C(f1)[X1]",
        "f1:C(f2)[[X1]]",
    ],
)
def test_fe_rejects_non_lookup_terms(data, expression):
    """Estimation rejects fixed-effect transforms, including slope levels."""
    with pytest.raises(
        FormulaSyntaxError,
        match=r"Unsupported fixed-effect term.*existing data column.*specified with `:`",
    ):
        pf.feols(f"Y ~ X1 | {expression}", data=data)


def test_fe_unseen_combination_predicts_nan(data):
    """Reject new pairs of individually seen levels."""
    frame = data.copy()
    frame["f2"] = frame.f1 % 2
    fit = pf.feols("Y ~ X1 | f1:f2", data=frame)
    newdata = frame.iloc[:10].copy()
    newdata.loc[0, "f2"] = 1 - newdata.loc[0, "f2"]
    with pytest.warns(UserWarning, match="1 unseen level"):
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
    "name, message",
    [
        ("my fe", "valid Python identifier"),
        ("class", "cannot be a Python keyword"),
        ("\N{KELVIN SIGN}", "normalized identifier spelling"),
    ],
)
def test_fe_rejects_invalid_column_names(data, name, message):
    """Reject names requiring aliases or Python's identifier normalization."""
    renamed = data.rename(columns={"f1": name})
    with pytest.raises(FormulaSyntaxError, match=message):
        pf.feols(f"Y ~ X1 | `{name}`:f2", data=renamed)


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


def test_product_of_a_variable_with_itself_is_its_square(data):
    product = pf.feols("Y ~ X1:I(X1)", data=data)
    square = pf.feols("Y ~ I(X1**2)", data=data)

    np.testing.assert_allclose(product.coef(), square.coef())


def test_integer_levels_predict_from_float_data(data):
    fit = pf.feols("Y ~ C(f1)", data=data)

    np.testing.assert_allclose(
        fit.predict(newdata=data.astype({"f1": "float64"})), fit.predict()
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
