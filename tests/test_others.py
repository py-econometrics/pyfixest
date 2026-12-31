from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pyfixest.errors import FeatureDeprecationError
from pyfixest.estimation import feglm, feols, fepois, quantreg
from pyfixest.utils.utils import get_data, ssc


def test_multicol_overdetermined_iv():
    data = get_data()
    with pytest.warns(UserWarning, match=r"\['f1'\] of .* have no coefficient"):
        fit = feols(
            fml="Y ~ X2 +  f1 + [X1 ~ Z1 + Z2] | f1",
            data=data,
            ssc=ssc(k_adj=False),
            vcov={"CRV1": "f1"},
        )

    assert fit.coef().index.tolist() == ["X2", "X1"]
    assert fit.first_stage.instruments == ("Z1", "Z2")

    np.testing.assert_allclose(
        fit._beta_hat, np.array([-0.174227, -0.993607], dtype=float), rtol=1e-5
    )
    np.testing.assert_allclose(
        fit.coeftable.se, np.array([0.018416, 0.104009]), rtol=1e-5
    )


def test_polars_input():
    data = get_data()
    data_pl = pl.from_pandas(data)
    fit = feols("Y ~ X1", data=data)
    fit.predict(newdata=data_pl)

    data = get_data(model="Fepois")
    data["offset"] = np.log(np.random.default_rng(0).uniform(0.5, 3.0, len(data)))
    data_pl = pl.from_pandas(data)
    fit = fepois("Y ~ X1", data=data_pl)
    fit_offset = fepois("Y ~ X1", data=data, offset="offset")
    fit_offset.predict(newdata=data_pl)


def test_integer_XY():
    # Create a random number generator
    rng = np.random.default_rng()

    N = 1000
    X = rng.normal(0, 1, N)
    f = rng.choice([0, 1], N)
    Y = 2 * X + rng.normal(0, 1, N) + f * 2
    Y = np.round(Y).astype(np.int64)
    X = np.round(X).astype(np.int64)

    df = pd.DataFrame({"Y": Y, "X": X, "f": f})

    fit1 = feols("Y ~ X | f", data=df, vcov="iid")
    fit2 = feols("Y ~ X + C(f)", data=df)

    np.testing.assert_allclose(fit1.coef().xs("X"), fit2.coef().xs("X"))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_log_nullable_dtype(dtype):
    # log() drops pd.NA rows like non-positive ones (#1807).
    data = get_data().dropna()
    data["X3"] = pd.array(np.arange(1, len(data) + 1), dtype=dtype)
    data.loc[data.index[:4], "X3"] = [pd.NA, pd.NA, 0, -1]
    x3 = data["X3"].to_numpy(dtype="float64", na_value=np.nan)
    data["log_X3"] = np.log(np.where(x3 > 0, x3, np.nan))

    fit = feols("Y ~ log(X3)", data=data)
    expected = feols("Y ~ log_X3", data=data)

    np.testing.assert_allclose(fit.coef().to_numpy(), expected.coef().to_numpy())
    assert fit.sample_info.n_obs == expected.sample_info.n_obs


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_log_drop_stages():
    # A row drops as missing only if an input is missing, and as infinite if
    # `log()` is infinite or undefined. `predict()` returns NaN for all of them.
    data = get_data().dropna(subset=["Y", "X2"]).reset_index(drop=True)
    data["Xp"] = data["X2"].abs() + 1
    data.loc[[0, 1, 2], "Xp"] = 0.0
    data.loc[[3, 4], "Xp"] = -1.0
    data.loc[5, "Xp"] = np.nan
    data.loc[6, "Xp"] = np.inf

    fit = feols("Y ~ log(Xp)", data=data)

    assert fit.sample_info.dropped_by_stage.missing == 1
    assert fit.sample_info.dropped_by_stage.infinite == 6
    assert fit.sample_info.n_obs == len(data) - 7

    with pytest.warns(UserWarning, match="6 of 7 predictions are NaN"):
        y_hat = fit.predict(newdata=data.head(7))
    assert np.isnan(y_hat).all()


def test_coef_update():
    rng = np.random.default_rng(1234)
    data = get_data().dropna(subset=["Y", "X1", "X2"])
    data_subsample = data.sample(frac=0.5, random_state=1234)
    m = feols("Y ~ X1 + X2", data=data_subsample)
    new_points_id = rng.choice(
        data.index.difference(data_subsample.index), 5, replace=False
    )
    X_new, y_new = (
        np.c_[
            np.ones(len(new_points_id)), data.loc[new_points_id][["X1", "X2"]].values
        ],
        data.loc[new_points_id]["Y"].values,
    )
    updated_coefs = m.update(X_new, y_new)
    full_coefs = (
        feols(
            "Y ~ X1 + X2",
            data=data.loc[data_subsample.index.append(pd.Index(new_points_id))],
        )
        .coef()
        .values
    )

    np.testing.assert_allclose(updated_coefs, full_coefs)


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f1) | f2",
        "Y ~ i(f1, ref=1.0) | f2",
        "Y ~ i(f1, X1) | f2",
        "Y ~ i(f1, X1) + X2 | f2",
    ],
)
def test_predict_newdata_i_transform(fml):
    """Test predict(newdata=...) works for models using the i() transform."""
    data = get_data(N=500, seed=42).dropna()
    newdata = data.iloc[:100]

    fit = feols(fml, data=data)
    pred_full = fit.predict()
    pred_new = fit.predict(newdata=newdata)

    assert pred_full.shape[0] == fit.sample_info.n_obs
    assert pred_new.shape[0] == len(newdata)


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ poly(X1, 2)",
        "Y ~ poly(X1, 2) | f1",
        "Y ~ poly(X1, 2) + X2 | f1 + f2",
    ],
)
def test_predict_newdata_poly_transform(fml):
    """Test predict(newdata=...) works for models using poly()."""
    data = get_data(N=500, seed=42).dropna()
    newdata = data.iloc[:100]

    fit = feols(fml, data=data)
    pred_full = fit.predict()
    pred_new = fit.predict(newdata=newdata)

    assert pred_full.shape[0] == fit.sample_info.n_obs
    assert pred_new.shape[0] == len(newdata)


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ X1 | f1:f2",
        "Y ~ X1 + X2 | f1:f2",
    ],
)
def test_predict_newdata_fe_interaction(fml):
    """Test predict(newdata=...) works for fixed-effect interactions."""
    data = get_data(N=500, seed=42).dropna()
    newdata = data.iloc[:100]

    fit = feols(fml, data=data)
    pred_full = fit.predict()
    pred_new = fit.predict(newdata=newdata)

    assert pred_full.shape[0] == fit.sample_info.n_obs
    assert pred_new.shape[0] == len(newdata)


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ X1 + C(f1)",
        "Y ~ X1 + i(f1)",
        "Y ~ X1 + i(f1, X2)",
        "Y ~ X1 + C(f1) | f2",
    ],
)
def test_predict_newdata_unseen_category(fml):
    """
    Rows whose categorical level was not seen during fitting must predict NaN.

    Otherwise `i()` would silently encode the unseen level as the reference
    level, yielding a finite-but-wrong prediction.
    """
    data = get_data(N=500, seed=42).dropna()
    newdata = data.iloc[:100].copy()
    newdata.iloc[0, newdata.columns.get_loc("f1")] = 999999.0  # unseen level

    fit = feols(fml, data=data)
    pred_new = fit.predict(newdata=newdata)

    assert np.isnan(pred_new[0]), "unseen categorical level should predict NaN"
    assert np.all(np.isfinite(pred_new[1:])), "seen rows should remain finite"


def test_i_bin_bin2_separate_state():
    """i(a, b, bin=..., bin2=...) must store separate bin mappings per variable.

    Regression test: previously _apply_binning used a single "bin_mapping" key
    in shared encoder state, so the second variable reused the first's mapping.
    """
    data = get_data(N=500, seed=42).dropna()
    data["f1"] = data["f1"].astype(int).astype(str)
    data["f2"] = data["f2"].astype(int).astype(str)

    fit = feols(
        "Y ~ i(f1, f2, bin={'low': ['0', '1']}, bin2={'hi': ['0', '1']})",
        data=data,
    )
    coefnames = [str(c) for c in fit._coefnames]
    f1_binned = any("low" in c for c in coefnames)
    f2_binned = any("hi" in c for c in coefnames)
    assert f1_binned, f"f1 should be binned to 'low', got: {coefnames}"
    assert f2_binned, f"f2 should be binned to 'hi', got: {coefnames}"


def test_predict_decoy_column_not_flagged_unseen():
    """A data column named like a contrast keyword arg must not cause NaN.

    Regression test: _categorical_levels used regex to extract identifiers from
    factor expressions, so with a formula like `C(f1, contr.treatment(base=1.0))`
    the keyword-arg name `base` was treated as a model variable. A continuous
    data column named `base` was then checked against f1's categories and
    flagged every row as unseen -> all predictions NaN. The formula must
    contain the keyword argument for this test to pin the bug.
    """
    data = get_data(N=500, seed=42).dropna()
    data["base"] = np.random.default_rng(99).normal(size=len(data))
    fit = feols("Y ~ X1 + C(f1, contr.treatment(base=1.0))", data=data)
    pred = fit.predict(newdata=data.iloc[:100])
    assert np.all(np.isfinite(pred)), "decoy column should not cause NaN predictions"


def test_predict_binned_i_not_flagged_unseen():
    """predict(newdata=...) with binned i() must not flag valid raw levels as unseen.

    Regression test: _rows_with_unseen_categories checked raw newdata values
    against post-binning categories, so a valid raw level like 'a' (binned to
    'low') was flagged unseen -> NaN prediction.
    """
    data = pd.DataFrame(
        {
            "Y": np.random.default_rng(0).normal(size=200),
            "f1": np.random.default_rng(2).choice(["a", "b", "c", "d"], size=200),
        }
    )
    fit = feols("Y ~ i(f1, bin={'low': ['a', 'b']})", data=data)
    pred = fit.predict(newdata=data.iloc[:50])
    assert np.all(np.isfinite(pred)), "valid binned levels should not be NaN"

    # Truly unseen level should still be NaN
    newdata = data.iloc[:10].copy()
    newdata.iloc[0, newdata.columns.get_loc("f1")] = "zzz"
    pred_unseen = fit.predict(newdata=newdata)
    assert np.isnan(pred_unseen[0]), "truly unseen level should predict NaN"
    assert np.all(np.isfinite(pred_unseen[1:])), "seen rows should remain finite"


@pytest.mark.parametrize(
    "estimator", [feols, partial(feglm, family="logit"), fepois, quantreg]
)
@pytest.mark.parametrize("context", [0, {}])
def test_context_is_rejected(estimator, context):
    with pytest.raises(FeatureDeprecationError, match="`context` argument"):
        estimator("Y ~ X1", get_data(), context=context)


def _fixef_test_data(n=500, with_nan=False, seed=11):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Y": rng.normal(size=n),
            "X1": rng.normal(size=n),
            "g": pd.Series(rng.choice(["north", "south", "east"], n), dtype="string"),
            "h": pd.Series(rng.choice(["u", "v", "w", "x"], n), dtype="string"),
        }
    )
    if with_nan:
        df.loc[df.index[:10], "g"] = np.nan
    return df


def test_fixef_returns_tidy_coefficients():
    """fixef() must return tidy coefficients with decoded labels.

    Regression test: the predict/fixef rewrite briefly returned internal
    encodings (keys like `__fixed_effect__(g)` with ngroup codes as levels).
    """
    df = _fixef_test_data()
    fit = feols("Y ~ X1 | g + h", data=df)
    coefficients = fit.fixef(atol=1e-12, btol=1e-12)

    assert list(coefficients.columns) == [
        "variable",
        "code",
        "level",
        "coefficient",
    ]
    assert set(coefficients["variable"]) == {"g", "h"}
    assert set(coefficients.loc[coefficients["variable"].eq("g"), "level"]) == {
        "north",
        "south",
        "east",
    }
    assert set(coefficients.loc[coefficients["variable"].eq("h"), "level"]) == {
        "u",
        "v",
        "w",
        "x",
    }
    assert not coefficients["code"].isna().any()

    # reference normalization: the second FE carries a zero reference level,
    # the first FE (spanning the intercept) does not
    assert (
        coefficients.loc[coefficients["variable"].eq("h"), "coefficient"].eq(0.0).any()
    )

    # The returned table cannot be used to mutate prediction state.
    coefficients.loc[:, "coefficient"] = np.nan

    # predict(newdata=fit data) must reproduce in-sample predictions,
    # exercising the internal tidy table used for FE mapping
    np.testing.assert_allclose(
        fit.predict(), fit.predict(newdata=df), rtol=1e-6, atol=1e-8
    )


def test_fixef_nan_fe_level_excluded():
    """NaN FE values in the fit data must not surface as a 'nan' level."""
    df = _fixef_test_data(with_nan=True)
    fit = feols("Y ~ X1 | g", data=df)
    coefficients = fit.fixef()

    assert set(coefficients["level"]) == {"north", "south", "east"}
    assert not coefficients["level"].str.lower().eq("nan").any()


def test_fixef_interacted_labels():
    """Interacted FEs decode to `g:h` keys with `val1,val2` level labels."""
    df = _fixef_test_data()
    fit = feols("Y ~ X1 | g:h", data=df)
    coefficients = fit.fixef(atol=1e-12, btol=1e-12)

    assert fit.model.formula == "Y ~ X1 | g:h"
    assert fit.model.fixef == "g:h"
    assert coefficients["variable"].unique().tolist() == ["g:h"]
    levels = set(coefficients["level"])
    assert all("," in level for level in levels)
    observed = {f"{g},{h}" for g, h in zip(df["g"], df["h"], strict=True)}
    assert levels == observed

    np.testing.assert_allclose(
        fit.predict(), fit.predict(newdata=df), rtol=1e-6, atol=1e-8
    )

    newdata = df.iloc[:2].copy()
    newdata.iloc[0, newdata.columns.get_loc("g")] = "unseen"
    with pytest.warns(UserWarning, match="1 of 2 predictions are NaN"):
        prediction = fit.predict(newdata=newdata)
    assert np.isnan(prediction[0])


def test_fixef_excludes_singleton_levels_from_prediction():
    """Singleton FE levels are unavailable, not zero-valued references."""
    df = pd.DataFrame(
        {
            "Y": [1.0, 2.0, 2.0, 4.0, 3.0],
            "X1": [0.0, 1.0, 0.0, 1.0, 2.0],
            "g": pd.Series(["a", "a", "b", "b", "c"], dtype="string"),
            "h": pd.Series(["u", "u", "v", "v", "w"], dtype="string"),
        }
    )

    with pytest.warns(
        UserWarning, match="Dropped 1 row in a singleton fixed-effect level"
    ):
        fit = feols("Y ~ X1 | g:h", data=df)

    prediction = fit.predict(newdata=df)
    fixed_effects = fit.fixef()

    assert np.isfinite(prediction[:-1]).all()
    assert np.isnan(prediction[-1])
    assert set(fixed_effects["level"]) == {"a,u", "b,v"}
