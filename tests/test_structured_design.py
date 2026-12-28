"""Fits with XtX equal those from the dense design."""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation.formula import structured_design
from pyfixest.estimation.internals.structured_matrix import stored

pytest.importorskip("XtX")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 800
    df = pd.DataFrame({"x": rng.normal(2, 1, n), "k": rng.integers(0, 6, n)})
    df["g"] = rng.choice(list("abcd"), n)
    df["h"] = pd.Categorical(rng.choice(list("uvw"), n))
    df["dup"] = 2 * df["x"]
    df["cl"] = rng.integers(0, 40, n)
    df["cl2"] = rng.integers(0, 15, n)
    df["w"] = rng.uniform(1, 2, n)
    df["fw"] = rng.integers(1, 4, n)
    df["y"] = df["x"] + (df["g"] == "a") + rng.normal(size=n)
    df["count"] = rng.poisson(np.exp(0.1 * df["x"] + 0.2 * (df["g"] == "a")))
    df["bin"] = (df["y"] > df["y"].median()).astype(int)
    # Rows that are dropped at different stages
    df.loc[3, "x"], df.loc[4, "y"], df.loc[5, "g"] = np.nan, np.nan, None
    df.loc[6, "x"], df.loc[7, "w"] = np.inf, 0.0
    df.loc[8, "count"], df.loc[9, "cl"] = np.nan, 39
    return df


@pytest.fixture
def no_limits(monkeypatch):
    monkeypatch.setattr(structured_design, "MIN_COLUMNS", 0)
    monkeypatch.setattr(structured_design, "MIN_OPERATIONS", 0)


@pytest.fixture
def compare(data, no_limits, monkeypatch):
    """Fit with and without XtX and compare everything a fit reports."""

    def _compare(estimator, fml, *, structured=True, dense=(), frame=data, **kwargs):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            actual = getattr(pf, estimator)(fml, frame, **kwargs)
        with (
            monkeypatch.context() as patch,
            warnings.catch_warnings(record=True) as expected_messages,
        ):
            warnings.simplefilter("always")
            patch.setattr(structured_design, "XtX", None)
            expected = getattr(pf, estimator)(fml, frame, **kwargs)
        assert (actual.model_matrix._design is not None) == structured
        assert expected.model_matrix._design is None
        if structured:
            assert built(actual) == set(dense)
        assert user_warnings(messages) == user_warnings(expected_messages)
        assert actual._coefnames == expected._coefnames
        assert actual.collinearity == expected.collinearity
        assert actual.sample_info == expected.sample_info
        for read in (
            lambda fit: fit.coef(),
            lambda fit: fit.variance_covariance.vcov,
            lambda fit: fit.resid(),
            lambda fit: fit.predict(),
            lambda fit: fit.sandwich.scores,
            lambda fit: fit.sandwich.hessian,
            lambda fit: fit.sandwich.bread,
            lambda fit: fit._prediction_design(),
        ):
            a, b = np.asarray(read(actual)), np.asarray(read(expected))
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9 * np.abs(b).max())
        pd.testing.assert_frame_equal(
            actual.model_matrix.independent, expected.model_matrix.independent
        )
        return actual

    return _compare


def user_warnings(messages):
    return [str(m.message) for m in messages if m.category is UserWarning]


def built(fit):
    """Name the dense arrays that a fit has built."""
    if hasattr(fit, "within_data"):
        design = stored(fit.within_data, "design")
    else:
        design = stored(fit.working_state, "design_within")
    scores = stored(fit.sandwich, "scores")
    names = {"design": design, "scores": scores}
    return {name for name, matrix in names.items() if matrix._dense is not None}


RHS = [
    "x + g",
    "x * g + h",
    "x + dup + g:h",
    "0 + g + x",
    "i(k, ref=2) + x",
    "i(k, x)",
    "g + I(x - np.mean(x[np.isfinite(x)]))",
]


@pytest.mark.parametrize("rhs", RHS)
def test_ols(compare, rhs):
    compare("feols", f"y ~ {rhs}")


@pytest.mark.parametrize(
    "weights", [{}, {"weights": "w"}, {"weights": "fw", "weights_type": "fweights"}]
)
def test_ols_weights(compare, weights):
    compare("feols", "y ~ x * g + h", **weights)


def test_design_is_built_from_all_rows(compare, data):
    """A transform sees the rows that another variable drops."""
    frame = data.copy()
    frame.loc[frame["x"] > 2.5, "y"] = np.nan
    compare("feols", "y ~ g + I(np.exp(x) / np.nanmax(x))", frame=frame.drop(index=6))


@pytest.mark.parametrize("fml", ["y ~ x", "y ~ x + g | h"])
def test_left_dense(compare, fml):
    compare("feols", fml, structured=False)


def test_small_designs_stay_dense(data):
    assert pf.feols("y ~ x * g + h", data).model_matrix._design is None


@pytest.mark.parametrize("estimator", ["feols", "fepois"])
def test_copies_and_pickles(data, no_limits, estimator):
    fit = getattr(pf, estimator)("count ~ x * g", data)
    assert built(fit) == set()
    state = fit.sandwich, fit.model_matrix
    for sandwich, model_matrix in (
        copy.deepcopy(state),
        pickle.loads(pickle.dumps(state)),
    ):
        assert isinstance(stored(sandwich, "scores"), np.ndarray)
        np.testing.assert_array_equal(sandwich.scores, fit.sandwich.scores)
        pd.testing.assert_frame_equal(
            model_matrix.independent, fit.model_matrix.independent
        )


def test_shallow_copies_keep_the_factor_codes(data, no_limits):
    model_matrix = pf.feols("y ~ x * g", data).model_matrix
    rows = list(model_matrix._data.index[[0, 5]])
    filtered = model_matrix.without_rows(rows, stage="separation")
    assert filtered._design is not None and model_matrix._design is not None
    pd.testing.assert_frame_equal(
        filtered.independent, model_matrix.independent.drop(index=rows)
    )


def test_design_does_not_follow_later_changes_to_the_data(data, no_limits):
    frame = data.copy()
    expected = pf.feols("y ~ x * g", data).within_data.design
    fit = pf.feols("y ~ x * g", frame, copy_data=False)
    frame["x"] = 0.0
    frame["g"] = "a"
    np.testing.assert_array_equal(fit.within_data.design, expected)


@pytest.mark.parametrize("options", [{"lean": True}, {"store_data": False}])
def test_retention(data, no_limits, options):
    fit = pf.feols("y ~ x * g", data, vcov="HC1", **options)
    expected = pf.feols("y ~ x * g", data, vcov="HC1")
    np.testing.assert_allclose(fit.se(), expected.se())
    assert not hasattr(fit, "model_matrix")


def test_errors_are_those_of_the_dense_design(data, no_limits):
    with pytest.raises(Exception, match="missing_column"):
        pf.feols("y ~ g + missing_column", data)


def test_split_samples_and_multiple_estimation(data, no_limits, monkeypatch):
    def fit():
        return pf.feols("y ~ csw(g, h, x)", data, split="k").to_list()

    actual = fit()
    assert all(a.model_matrix._design is not None for a in actual)
    monkeypatch.setattr(structured_design, "XtX", None)
    for a, b in zip(actual, fit(), strict=True):
        pd.testing.assert_series_equal(a.coef(), b.coef())
        pd.testing.assert_frame_equal(
            a.model_matrix.independent, b.model_matrix.independent
        )


@pytest.mark.parametrize("estimator", ["feols", "fepois"])
def test_batch_keeps_the_factor_codes_of_each_model(data, no_limits, estimator):
    """The first and the third model drop the same rows and form one batch."""
    fits = getattr(pf, estimator)("count ~ sw(g, x:g, g:h)", data).to_list()
    for fit, rhs in zip(fits, ["g", "x:g", "g:h"], strict=True):
        assert fit.model_matrix._design is not None
        alone = getattr(pf, estimator)(f"count ~ {rhs}", data)
        pd.testing.assert_series_equal(fit.coef(), alone.coef())
        pd.testing.assert_frame_equal(
            fit.model_matrix.independent, alone.model_matrix.independent
        )


VCOVS = [
    "iid",
    "HC1",
    "HC2",
    "HC3",
    {"CRV1": "cl"},
    {"CRV1": "cl + cl2"},
    {"CRV3": "cl"},
]


@pytest.mark.parametrize("weights", [{}, {"weights": "fw", "weights_type": "fweights"}])
@pytest.mark.parametrize("vcov", VCOVS, ids=str)
def test_ols_vcov(compare, vcov, weights):
    dense = set()
    if vcov in ("HC2", "HC3") or (vcov == "HC1" and weights):
        dense = {"design", "scores"}
    elif vcov == {"CRV3": "cl"}:
        dense = {"design"}
    fit = compare("feols", "y ~ x * g + h", vcov=vcov, dense=dense, **weights)
    # Updating the vcov of the fit gives the same matrix
    before = fit.variance_covariance.vcov
    after = fit.vcov(vcov).variance_covariance.vcov
    np.testing.assert_allclose(before, after, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("vcov", ["iid", "HC1", {"CRV1": "cl"}], ids=str)
@pytest.mark.parametrize("rhs", RHS)
def test_poisson(compare, rhs, vcov):
    compare("fepois", f"count ~ {rhs}", vcov=vcov)


@pytest.mark.parametrize("family", ["logit", "probit", "gaussian"])
def test_glm(compare, family):
    compare("feglm", "bin ~ x * g + h", family=family, vcov={"CRV1": "cl"})


def test_poisson_weights_and_offset(compare):
    compare("fepois", "count ~ x * g", weights="w", offset="I(0.1 * k)", vcov="HC1")
