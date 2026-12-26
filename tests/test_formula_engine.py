"""Formula behavior that pyfixest adds to the formula engine."""

import gc
import re
import tracemalloc
import warnings
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import FactorEvaluationError, FormulaSyntaxError
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.batch import create_model_matrix_batches
from pyfixest.estimation.formula.model_spec import FittedSample
from pyfixest.estimation.formula.parse import Formula


@pytest.fixture(scope="module")
def data():
    return pf.get_data(N=300, seed=3).dropna().reset_index(drop=True)


@pytest.mark.parametrize("fml", ["Y ~ X1 | 1", "Y ~ sw(X1, X2) | 1"])
def test_constant_declares_no_fixed_effects(data, fml):
    fit = pf.feols(fml, data=data)
    expected = pf.feols(fml.removesuffix("| 1"), data=data)

    np.testing.assert_allclose(fit.coef(), expected.coef())


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ sw(X1, X2) + sw(X1, X2)",
        "Y ~ Z1:sw(X1,X2) + sw(X1, X2)",
        "Y ~ X1:csw0(f1, f2) | csw0(f1, f2)",
    ],
)
def test_repeated_stepwise_call_raises(data, fml):
    with pytest.raises(FormulaSyntaxError, match="more than once"):
        pf.feols(fml, data=data)


@pytest.mark.parametrize("fml", ["Y ~ csw(X1, X1)", "Y ~ sw(X1 + X2, X2 + X1)"])
def test_steps_with_the_same_terms_warn(data, fml):
    with pytest.warns(UserWarning, match="steps have the same terms"):
        pf.feols(fml, data=data)


@pytest.mark.parametrize(
    "fml, equivalent",
    [
        # fixest reads a power of a covariate as arithmetic.
        ("Y ~ X1 + X1^2", ["Y ~ X1"]),
        ("Y ~ (X1 + X2)^2", ["Y ~ X1 + X2 + X1:X2"]),
        ("Y ~ (X1 + X2)**2 | f1", ["Y ~ X1 + X2 + X1:X2 | f1"]),
        # fixest rejects stepwise calls next to other operators.
        ("Y ~ csw(X1, X2):Z1", ["Y ~ X1:Z1", "Y ~ X1:Z1 + X2:Z1"]),
        ("Y ~ Z1*sw(X1, X2)", ["Y ~ Z1*X1", "Y ~ Z1*X2"]),
        ("Y ~ X1 | sw(f1, f2):f3", ["Y ~ X1 | f1:f3", "Y ~ X1 | f2:f3"]),
    ],
)
def test_operators_expand_terms(data, fml, equivalent):
    fits = pf.feols(fml, data=data)
    fits = fits.to_list() if isinstance(fits, FixestMulti) else [fits]
    for fit, single in zip(fits, equivalent, strict=True):
        pd.testing.assert_series_equal(
            fit.coef(), pf.feols(single, data=data).coef(), rtol=1e-8
        )


def test_models_that_lose_rows_to_another_model_are_named(data):
    data = data.assign(Z1=data["Z1"].where(data.index >= 3))

    with pytest.warns(UserWarning, match=r"dropped from all: 'Y ~ 1 \+ X1' loses 3\."):
        fits = pf.feols("Y ~ sw(X1, Z1)", data=data)

    assert [fit.sample_info.n_obs for fit in fits.to_list()] == [len(data) - 3] * 2


def test_row_lost_to_another_model_may_hold_a_level_of_its_own(data):
    # Only the first row has this level of `f1`.
    data = data.assign(
        X1=data.X1.where(data.index > 0), f1=data.f1.where(data.index > 0, 99.0)
    )

    with pytest.warns(UserWarning, match=r"loses 1\."):
        pf.feols("Y ~ sw(X1, C(f1))", data=data)


def test_models_with_the_same_missing_rows_do_not_warn(data):
    data = data.assign(X1=data["X1"].where(data.index >= 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pf.feols("Y ~ X1 + sw(X2, Z1)", data=data)


@pytest.mark.parametrize(
    ("fml", "suggested", "equivalent"),
    [
        ("Y ~ np.power(X1, 2)", "Y ~ pow(X1, 2)", ["Y ~ X1_squared"]),
        ("Y ~ i(f1, np.exp(X1 / 5))", "Y ~ i(f1, exp(X1 / 5))", ["Y ~ i(f1, X1_exp)"]),
        ("Y ~ X1 | f1*f2", "Y ~ X1 | f1 + f2 + f1:f2", ["Y ~ X1 | f1 + f2 + f1_f2"]),
        ("Y ~ X1 | f1/f2", "Y ~ X1 | f1 + f1:f2", ["Y ~ X1 | f1 + f1_f2"]),
        (
            "Y ~ X1 | csw(1, f1, f2)",
            "Y ~ X1 | csw0(f1, f2)",
            ["Y ~ X1", "Y ~ X1 | f1", "Y ~ X1 | f1 + f2"],
        ),
        ("Y ~ Q('X 1') + X2", "Y ~ `X 1` + X2", ["Y ~ X1 + X2"]),
        ("Y ~ C(f3, Treatment(2))", "Y ~ C(f3, ref=2)", ["Y ~ i(f3, ref=2)"]),
        (
            "Y ~ C(f3, contr.treatment(base=2))",
            "Y ~ C(f3, ref=2)",
            ["Y ~ i(f3, ref=2)"],
        ),
        ("Y ~ X1 %in% f3_text", "Y ~ f3_text + f3_text:X1", ["Y ~ C(f3) + C(f3):X1"]),
    ],
)
def test_rejected_syntax_names_the_right_one(data, fml, suggested, equivalent):
    data = data.assign(
        f3_text="level " + data.f3.astype(int).astype(str).str.zfill(2),
        X1_squared=data.X1**2,
        X1_exp=np.exp(data.X1 / 5),
        f1_f2=data.f1.astype(str) + "_" + data.f2.astype(str),
        **{"X 1": data.X1},
    )
    with pytest.raises(FormulaSyntaxError, match=re.escape(f"Use `{suggested}`")):
        pf.feols(fml, data=data)

    fits = pf.feols(suggested, data=data)
    fits = fits.to_list() if len(equivalent) > 1 else [fits]
    for fit, expected in zip(fits, equivalent, strict=True):
        np.testing.assert_allclose(fit.coef(), pf.feols(expected, data=data).coef())


@pytest.mark.parametrize(
    ("fml", "advice"),
    [
        ("Y ~ np.log(Z1) + np.sin(X1)", "Add the transformed variable to `data`"),
        ("Y ~ np.log(Z1) + (X2 + Z1):I(Z1)", "Add the transformed variable to `data`"),
        ("Y ~ np.power(f3 ^ 2, 2)", "Add the transformed variable to `data`"),
        ("Y ~ C(X1 > 0)", "Add the transformed variable to `data`"),
        ("Y ~ C(f1, contr.sum)", "Only treatment contrasts"),
        ("Y ~ cr(X1, df=4)", r"splines .* cr\(\)"),
        ("Y ~ bs(X1, df=4)", r"splines bs\(\)"),
        ("Y ~ abs(X1)", "Add the transformed variable to `data`"),
        ("Y ~ np.log10(Z1)", "Add the transformed variable to `data`"),
        ("Y ~ standardize(X1)", r"`scale\(x\)` gives the same fit"),
        ("Y ~ C(f1, levels=[2, 1])", r"pd\.Categorical"),
        ("Y ~ i(f1, bin={'low': list(range(3))})", "f-string"),
        ("Y ~ X1*X2 %in% f1", r"Write `x %in% g` as `g \+ g:x`"),
        ("Y ~ 2:X1", r"write `I\(2 \* x\)`"),
    ],
)
def test_syntax_without_replacement_gets_advice(data, fml, advice):
    with pytest.raises((FormulaSyntaxError, FactorEvaluationError), match=advice):
        pf.feols(fml, data=data)


def test_names_keep_the_written_order_of_i(data):
    data = data.assign(group=np.resize(["a", "b", "c"], len(data)))
    fit = pf.feols("Y ~ i(group_id, group, ref2='a')", data=data)
    names = fit.coef().index.drop("Intercept")
    assert all(name.startswith("group_id::") for name in names)


@pytest.mark.parametrize(
    ("fml", "expected"),
    [
        ("Y ~ i(f3, I(X1 ** 2))", "f3::1.0:I(X1 ** 2)"),
        ("Y ~ i(log(f3 + 1))", "log(f3 + 1)::0.6931471805599453"),
        ("Y ~ i(log(f3 + 1), X1)", "log(f3 + 1)::0.0:X1"),
    ],
)
def test_names_of_i_with_a_transformed_argument(data, fml, expected):
    assert expected in pf.feols(fml, data=data.query("f3 < 3")).coef().index


@pytest.mark.parametrize("option", ["ref2=1", "bin2={'low': [0, 1]}"])
def test_levels_of_a_numeric_second_variable_of_i_raise(data, option):
    data = data.assign(k=np.arange(len(data)) % 3)
    with pytest.raises(FactorEvaluationError, match=r"`k` is numeric.*C\(k\)"):
        pf.feols(f"Y ~ i(f1, k, {option})", data=data)

    pf.feols(f"Y ~ i(f1, C(k), {option})", data=data)
    pf.feols(f"Y ~ i(f1, k, {option})", data=data.astype({"k": "category"}))


def test_first_stage_tests_only_the_excluded_instruments(data):
    # The controls `f1:X1` span the instrument `X1`.
    fit = pf.feols("Y ~ C(f1):X1 + [X2 ~ X1 + Z1]", data=data)
    expected = pf.feols("Y ~ C(f1):X1 + [X2 ~ Z1]", data=data)

    assert fit.first_stage.instruments == ("Z1",)
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat, expected.first_stage.diagnostics.f_stat
    )


def test_factor_of_a_numeric_control_is_an_excluded_instrument(data):
    few = data.query("f3 < 3").assign(is_one=lambda df: (df.f3 == 1).astype(float))
    fit = pf.feols("Y ~ f3 + [X1 ~ C(f3) + Z1]", data=few)
    expected = pf.feols("Y ~ f3 + [X1 ~ is_one + Z1]", data=few)

    np.testing.assert_allclose(fit.coef(), expected.coef())
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat, expected.first_stage.diagnostics.f_stat
    )


def test_first_stage_predicts_without_the_endogenous_regressor(data):
    first_stage = pf.feols("Y ~ X2 + [X1 ~ Z1]", data=data).first_stage.model

    np.testing.assert_allclose(
        first_stage.predict(newdata=data.drop(columns="X1")), first_stage.predict()
    )


@pytest.mark.parametrize(
    "product",
    [
        "i(f1, X1):X1",
        "X1:I(X1)",
        "X1:(I(X1))",
        "(X1 + X2):I(X1)",
        "(i(f1, X1) + X2):X1",
        "X2:sw(I(X2), X1)",
    ],
)
def test_product_that_repeats_a_variable_raises(data, product):
    with pytest.raises(FormulaSyntaxError, match=r"multiplies `X[12]` by itself"):
        pf.feols(f"Y ~ {product}", data=data)


def test_products_may_share_an_indicator(data):
    fit = pf.feols("Y ~ i(f1, X1):i(f1, X2)", data=data)
    expected = pf.feols("Y ~ i(f1, X12)", data=data.assign(X12=data.X1 * data.X2))

    np.testing.assert_allclose(fit.coef(), expected.coef())


@pytest.mark.parametrize(
    ("fml", "left_out"),
    [
        ("y ~ x + i(k, x)", "0"),
        # The engine encodes `is_positive` first, because it orders terms by name.
        ("y ~ i(k, x) + i(is_positive, x)", "0"),
        ("y ~ x + i(shifted, x)", "'-1'"),
        ("y ~ x + i(k, x, bin={'low': [0, 1]}) | is_positive", "'low'"),
    ],
)
def test_level_that_i_leaves_out_unasked_is_named(levels, fml, left_out):
    with pytest.warns(UserWarning, match=f"leaves out the level {left_out} of"):
        pf.feols(fml, data=levels)


@pytest.mark.parametrize(
    "fml",
    [
        "y ~ x + i(k, x, ref=1)",
        "y ~ x + i(k, x, omit=1)",
        "y ~ i(k, x)",
        "y ~ i(k) + i(k, x)",
        "y ~ x + i(k)",
        "y ~ x + C(k):x",
    ],
)
def test_level_left_out_as_asked_does_not_warn(levels, fml):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*leaves out the level")
        pf.feols(fml, data=levels)


def test_empty_bins_raise(data):
    with pytest.raises(FormulaSyntaxError, match=r"binning .* is empty"):
        pf.feols("Y ~ i(f1, bin={})", data=data)


def test_fixed_effect_with_a_quoted_name_predicts(data):
    quoted = pf.feols(
        "Y ~ X1 | `group id`", data=data.rename(columns={"f1": "group id"})
    )
    expected = pf.feols("Y ~ X1 | f1", data=data)

    np.testing.assert_allclose(
        quoted.predict(newdata=data.rename(columns={"f1": "group id"})),
        expected.predict(newdata=data),
    )


def test_level_that_reads_like_an_empty_bin(data):
    data = data.assign(group=np.where(data.X1 > 0, "bin={}", "other"))
    fit = pf.feols("Y ~ i(group, ref='bin={}')", data=data)

    assert list(fit.coef().index) == ["Intercept", "group::other"]


def test_space_before_the_arguments_of_a_call(data):
    fits = pf.feols("Y ~ sw (X1, X2)", data=data)
    assert [fit.model.formula for fit in fits.to_list()] == ["Y ~ 1 + X1", "Y ~ 1 + X2"]


def test_syntax_hints_leave_quoted_names_and_sums_in_brackets(data):
    data = data.assign(**{"np.log(Z1)": data["Z1"]})
    with pytest.raises(FormulaSyntaxError, match=re.escape("~ log(X2) + `np.log(Z1)`")):
        pf.feols("Y ~ np.log(X2) + `np.log(Z1)`", data=data)
    with pytest.raises(FormulaSyntaxError) as error:
        pf.feols("Y ~ X1 | (f1 + f2)/f3", data=data)
    assert "Use `" not in str(error.value)
    # Earlier versions took the call and the name for one column.
    with pytest.raises(FormulaSyntaxError) as error:
        pf.feols("Y ~ np.log(Z1) + `np.log(Z1)`", data=data)
    assert "Use `" not in str(error.value)


@pytest.fixture(scope="module")
def levels():
    k = np.arange(60) % 3
    return pd.DataFrame(
        {
            "y": np.arange(60) * 17 % 23,
            "x": np.arange(60) % 7 + 1.0,
            "k": k,
            "shifted": pd.Categorical(k - 1),
            "is_positive": k > 0,
            "is_positive_level": pd.Categorical(k > 0),
        }
    )


@pytest.mark.parametrize(
    ("fml", "expected"),
    [
        ("y ~ i(shifted, ref=-1)", "y ~ i(k, ref=0)"),
        ("y ~ C(shifted, ref=-1)", "y ~ i(k, ref=0)"),
        ("y ~ i(is_positive, ref=1)", "y ~ i(is_positive, ref=True)"),
        ("y ~ i(is_positive, ref=[True])", "y ~ i(is_positive, ref=True)"),
        ("y ~ i(is_positive_level, ref=True)", "y ~ i(is_positive, ref=True)"),
        ("y ~ i(is_positive_level, ref=1)", "y ~ i(is_positive, ref=True)"),
    ],
)
def test_levels_are_spelled_for_the_dtype_of_their_column(levels, fml, expected):
    fit = pf.feols(fml, data=levels)
    np.testing.assert_allclose(fit.coef(), pf.feols(expected, data=levels).coef())


@pytest.mark.parametrize(
    ("values", "ref"),
    [(2**53 + 2 * np.arange(3), "9007199254740993"), (["001", "002", "003"], "1")],
)
def test_number_that_only_resembles_a_level_raises(levels, values, ref):
    data = levels.assign(u=pd.Categorical(np.asarray(values)[levels.k]))
    with pytest.raises(FactorEvaluationError, match="not among the fitted levels"):
        pf.feols(f"y ~ i(u, ref={ref})", data=data)


@pytest.mark.parametrize(
    "shifted", [[-1.0, 0.0, 1.0], pd.Categorical([-1.0, 0.0, 1.0])]
)
def test_new_data_names_levels_with_another_dtype(levels, shifted):
    fit = pf.feols("y ~ C(shifted) + C(k) + C(is_positive)", data=levels)
    new = levels.head(3).assign(
        shifted=shifted, k=[0.0, 1.0, 2.0], is_positive=[0, 1, 1]
    )
    np.testing.assert_allclose(fit.predict(newdata=new), fit.predict()[:3])


@pytest.mark.parametrize("unseen", [1.5, 1e20])
def test_number_that_is_no_fitted_level_is_unseen(levels, unseen):
    fit = pf.feols("y ~ C(shifted) + C(k)", data=levels)
    new = levels.head(3)

    for variable in ["shifted", "k"]:
        with pytest.warns(UserWarning, match="unseen level"):
            predicted = fit.predict(
                newdata=new.assign(**{variable: [0.0, unseen, 1.0]})
            )
        assert np.isnan(predicted).tolist() == [False, True, False]


def test_fraction_for_a_number_that_another_model_reads_as_levels_raises(levels):
    linear, _ = pf.feols("y ~ sw(k, C(k))", data=levels).to_list()

    with pytest.raises(FactorEvaluationError, match="call of its own"):
        linear.predict(newdata=pd.DataFrame({"k": [0.5]}))


def test_new_value_that_only_rounds_to_a_level_is_unseen(levels):
    fit = pf.feols("y ~ C(k)", data=levels.astype({"k": "float32"}))

    with pytest.warns(UserWarning, match="unseen level"):
        predicted = fit.predict(newdata=pd.DataFrame({"k": [1.0, 1.00000001]}))
    assert np.isnan(predicted).tolist() == [False, True]


def test_levels_with_the_same_text_raise(levels):
    data = levels.assign(mixed=pd.Categorical([1, "1", 2] * 20))
    with pytest.raises(FactorEvaluationError, match="levels of different types"):
        pf.feols("y ~ k | mixed", data=data)


def test_unseen_level_of_a_factor_without_columns_is_not_predicted(levels):
    fit = pf.feols("y ~ C(g)", data=levels.assign(g="a"))
    with pytest.warns(UserWarning, match="unseen level"):
        predicted = fit.predict(newdata=pd.DataFrame({"g": ["a", "b", None]}))
    assert np.isnan(predicted).tolist() == [False, True, True]


def test_factor_of_a_transformed_variable_is_absorbed(levels):
    with pytest.warns(UserWarning, match=r"The terms .* already span them"):
        fit = pf.feols("y ~ x + C(log(k + 1)) | k", data=levels)
    assert list(fit.coef().index) == ["x"]


def test_row_that_no_model_can_use_is_not_reported_as_lost(levels):
    # The first row lacks `x`, and its logarithm is undefined.
    data = levels.assign(x=levels["x"].where(levels.index > 0), z=1.0)
    data.loc[0, "z"] = -1.0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="All models")
        pf.feols("y ~ sw(x, log(z) + k)", data=data)


def test_column_with_the_name_of_the_stored_weights_raises(levels):
    data = levels.assign(__pyfixest_weights__=1.0, w=1.0)
    with pytest.raises(ValueError, match="Rename the column"):
        pf.feols("y ~ k", data=data, weights="w")


def test_fit_does_not_keep_the_columns_of_the_engine():
    """Keep one copy of the data, the estimation sample, and not a second one.

    The columns the engine returns can share the memory of the copy it read, and
    that copy holds all columns of the data, also those the formula does not use.
    """
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(20_000, 40))).add_prefix("x")
    pf.feols("x0 ~ x1", data=data)
    tracemalloc.start()
    try:
        fit = pf.feols("x0 ~ x1", data=data)
        gc.collect()
        kept, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert fit.model_matrix is not None
    assert kept < 1.6 * data.memory_usage().sum()


@pytest.mark.parametrize(
    "fml",
    [
        "y ~ sw(C(g), 0 + C(g), C(g) + C(h), C(g):C(h), i(g, h)) | sw0(f)",
        "y ~ sw(C(g, ref='b'), i(g, ref='b'), i(g, ref='c'), h, C(h))",
        "y ~ sw(C(g):x, x + C(g):x, C(g) + C(g):x, i(g, x), x + i(g, x))",
        "y ~ sw(scale(x), x + scale(x), poly(x, 2), poly(x, 3), log(w)) | f[z]",
        "sw(y, w) ~ csw(z, C(g)) | sw(f, f[x], f[[x]], f:g)",
        "y ~ z | sw0(f) | x ~ sw(w, C(g), C(g) + w)",
    ],
)
def test_columns_with_one_engine_name_hold_the_same_values(fml):
    """The models of a batch share a column by the name the engine gives it.

    Factors are encoded with and without a reference level. `x` and `g` have
    missing values, so formulas fitted one by one would learn from different rows.
    """
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(200, 3)), columns=["y", "x", "z"])
    data["w"] = rng.uniform(1, 2, size=200)
    data["g"] = rng.choice(["a", "b", "c"], size=200)
    data["h"] = rng.integers(0, 3, size=200)
    data["f"] = rng.integers(0, 20, size=200)
    data.loc[:9, "x"] = np.nan
    data.loc[5:14, "g"] = None
    formulas = Formula.parse(fml)
    sample = FittedSample.fit(formulas, data, weights="w", offset=None)

    values_by_name: dict[str, np.ndarray] = {}
    n_repeated = 0
    for formula in formulas:
        design = sample.columns_of(formula)
        for role in (
            design.dependent,
            design.independent,
            design.endogenous,
            design.instruments,
            design.fixed_effects,
            design.weights,
        ):
            for column in role or []:
                values = sample.values(column.data, dtype=np.float64)
                n_repeated += column.name in values_by_name
                expected = values_by_name.setdefault(column.name, values)
                np.testing.assert_array_equal(values, expected, err_msg=column.name)
    assert n_repeated > 0


def test_models_with_the_same_fixed_effects_form_one_batch(data):
    """Drop zero-weight rows and singletons once, for all models of a batch.

    `X2` is missing in some rows, which the first model loses as well.
    """
    data = data.assign(w=np.arange(len(data)) % 3, f=np.arange(len(data)) // 2)
    data.loc[[3, 7], "X2"] = np.nan
    formulas = Formula.parse("Y ~ sw(X1, X2, C(f2)) | sw(f, f1)")
    batches = list(
        create_model_matrix_batches(
            formulas,
            data,
            weights="w",
            offset=None,
            drop_singletons=True,
            drop_intercept=False,
            naming_model=lambda formula: nullcontext(),
        )
    )

    assert len(batches) == 2
    for batch in batches:
        assert len(batch.model_positions) == 3
        for model_position in batch.model_positions:
            model_matrix = batch.model_matrix(model_position)
            assert model_matrix.dropped_row_index == batch.dropped_row_index
            assert (model_matrix.weights.to_numpy() > 0).all()
            codes = model_matrix.fixed_effects.iloc[:, 0]
            assert codes.value_counts().min() > 1


def test_column_with_two_names_is_demeaned_once(data, monkeypatch):
    """Share a column whose name depends on the other terms of the formula.

    Without `X1`, every level of `f3` has a slope, such as `C(f3)[b]:X1`. Next to
    `X1` the first level has none, and that slope is called `C(f3)[T.b]:X1`.
    """
    data = data.assign(f3=np.array(["a", "b", "c"])[np.arange(len(data)) % 3])
    demean = pf.MapDemeaner.demean
    n_demeaned_columns: list[int] = []

    def record(self, x, *args, **kwargs):
        n_demeaned_columns.append(x.shape[1])
        return demean(self, x, *args, **kwargs)

    monkeypatch.setattr(pf.MapDemeaner, "demean", record)
    fits = pf.feols(
        "Y ~ sw(C(f3):X1, X1 + C(f3):X1) | f2",
        data=data,
        demeaner=pf.MapDemeaner(),
    ).to_list()

    assert list(fits[0].coef().index) == [f"C(f3)[{level}]:X1" for level in "abc"]
    assert list(fits[1].coef().index) == ["X1", "C(f3)[T.b]:X1", "C(f3)[T.c]:X1"]
    # `Y`, `X1` and three slopes
    assert n_demeaned_columns == [5]


def test_batch_stores_only_the_new_columns_of_a_model():
    """Hold the union of the columns, not the whole matrix of every model."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(20_000, 11))).add_prefix("x")
    regressors = [f"x{i}" for i in range(1, 11)]
    formulas = Formula.parse(f"x0 ~ csw({', '.join(regressors)})")
    tracemalloc.start()
    try:
        (batch,) = create_model_matrix_batches(
            formulas,
            data,
            weights=None,
            offset=None,
            drop_singletons=True,
            drop_intercept=False,
            naming_model=lambda formula: nullcontext(),
        )
        gc.collect()
        kept, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _, columns = batch.regression_columns()
    assert columns.shape[1] == 12
    assert kept < 1.5 * columns.nbytes
