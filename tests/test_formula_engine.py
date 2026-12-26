"""Formula behavior that pyfixest adds to the formula engine."""

import gc
import tracemalloc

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


@pytest.mark.xfail(
    strict=True,
    reason="formulars reads a numeric variable with ref2 or bin2 as a factor",
)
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


@pytest.mark.xfail(strict=True, reason="formulars drops a repeated factor of a product")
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


@pytest.mark.xfail(strict=True, reason="formulars ignores an empty binning")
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

    assert list(fit.coef().index) == [
        "Intercept",
        "C(group, omit='bin={}')[`other`]",
    ]


def test_space_before_the_arguments_of_a_call(data):
    fits = pf.feols("Y ~ sw (X1, X2)", data=data)
    assert [fit.model.formula for fit in fits.to_list()] == ["Y ~ 1 + X1", "Y ~ 1 + X2"]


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
        ("y ~ i(shifted, ref='-1')", "y ~ i(k, ref=0)"),
        ("y ~ C(shifted, ref='-1')", "y ~ i(k, ref=0)"),
        ("y ~ i(is_positive, ref=[True])", "y ~ i(is_positive, ref=True)"),
        ("y ~ i(is_positive_level, ref='True')", "y ~ i(is_positive, ref=True)"),
    ],
)
def test_levels_of_a_categorical_are_text(levels, fml, expected):
    fit = pf.feols(fml, data=levels)
    np.testing.assert_allclose(fit.coef(), pf.feols(expected, data=levels).coef())


@pytest.mark.parametrize("fml", ["y ~ i(shifted, ref=-1)", "y ~ i(is_positive, ref=1)"])
def test_level_of_another_dtype_raises(levels, fml):
    with pytest.raises(FactorEvaluationError, match="incompatible with input dtype"):
        pf.feols(fml, data=levels)


def test_new_data_with_another_dtype(levels):
    """Convert to floats and to the text of levels, and nothing else."""
    fit = pf.feols("y ~ x + C(shifted)", data=levels)
    new = levels.head(3).assign(x=[1, 2, 3], shifted=[-1, 0, 1])
    np.testing.assert_allclose(fit.predict(newdata=new), fit.predict()[:3])

    fit = pf.feols("y ~ C(k)", data=levels)
    with pytest.raises(FactorEvaluationError, match="expected i64, received f64"):
        fit.predict(newdata=levels.astype({"k": "float64"}))


def test_unseen_level_predicts_nan(levels):
    fit = pf.feols("y ~ C(shifted) + C(k)", data=levels)

    for variable in ["shifted", "k"]:
        predicted = fit.predict(newdata=levels.head(3).assign(**{variable: [0, 9, 1]}))
        assert np.isnan(predicted).tolist() == [False, True, False]


def test_levels_with_the_same_text_raise(levels):
    data = levels.assign(mixed=pd.Categorical([1, "1", 2] * 20))
    with pytest.raises(FactorEvaluationError, match="must be unique"):
        pf.feols("y ~ k | mixed", data=data)


@pytest.mark.xfail(
    strict=True, reason="formulars does not check a factor without columns"
)
def test_unseen_level_of_a_factor_without_columns_is_not_predicted(levels):
    fit = pf.feols("y ~ C(g)", data=levels.assign(g="a"))
    predicted = fit.predict(newdata=pd.DataFrame({"g": ["a", "b", None]}))
    assert np.isnan(predicted).tolist() == [False, True, True]


def test_factor_of_a_transformed_variable_is_absorbed(levels):
    with pytest.warns(UserWarning, match="because others span them"):
        fit = pf.feols("y ~ x + C(log(k + 1)) | k", data=levels)
    assert list(fit.coef().index) == ["x"]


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
    sample = FittedSample(formulas, data, weights="w", offset=None)

    values_by_name: dict[str, np.ndarray] = {}
    n_repeated = 0
    for formula in formulas:
        _, column_by_name = sample.columns_of(formula)
        for name, column in column_by_name.items():
            values = sample.values(column, dtype=np.float64)
            n_repeated += name in values_by_name
            expected = values_by_name.setdefault(name, values)
            np.testing.assert_array_equal(values, expected, err_msg=name)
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


def test_column_of_two_models_is_demeaned_once(data, monkeypatch):
    """Without `X1`, every level of `f3` has a slope; next to it the first has none."""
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

    assert list(fits[0].coef().index) == [f"C(f3)[`{level}`]:X1" for level in "abc"]
    assert list(fits[1].coef().index) == [
        "X1",
        "C(f3)[`b`]:X1",
        "C(f3)[`c`]:X1",
    ]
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
        )
        gc.collect()
        kept, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _, columns = batch.regression_columns()
    assert columns.shape[1] == 12
    assert kept < 1.5 * columns.nbytes
