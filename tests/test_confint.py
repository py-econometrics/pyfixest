import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.estimation import feols
from pyfixest.utils.utils import get_data


def test_confint():
    """Test the confint method of the feols class."""
    data = get_data()
    fit = feols("Y ~ X1 + X2 + C(f1)", data=data)
    confint = fit.confint()

    np.testing.assert_allclose(confint, fit.confint(alpha=0.05))
    assert np.all(confint.loc[:, "2.5%"] == fit.confint(alpha=0.05).loc[:, "2.5%"])
    assert np.all(confint.loc[:, "97.5%"] == fit.confint(alpha=0.05).loc[:, "97.5%"])
    assert np.all(confint.loc[:, "2.5%"] < fit.confint(alpha=0.10).loc[:, "5.0%"])
    assert np.all(confint.loc[:, "97.5%"] > fit.confint(alpha=0.10).loc[:, "95.0%"])

    # test keep, drop, and exact_match
    assert fit.confint(keep="X1", exact_match=True).shape[0] == 1
    assert (
        fit.confint(drop=["X2"], exact_match=True).shape[0] == len(fit._coefnames) - 1
    )
    assert fit.confint(keep="X").shape[0] == 2

    # simultaneous CIs: simultaneous CIs always wider
    for _ in range(5):
        simult = fit.confint(alpha=0.05, inference_type="simult")
        assert np.all(confint.loc[:, "2.5%"] > simult.loc[:, "2.5%"])
        assert np.all(confint.loc[:, "97.5%"] < simult.loc[:, "97.5%"])

    # test seeds
    confint1 = fit.confint(inference_type="simult", seed=1)
    confint2 = fit.confint(inference_type="simult", seed=1)
    confint3 = fit.confint(inference_type="simult", seed=2)

    assert np.all(confint1 == confint2)
    assert np.all(confint1 != confint3)

    # Preserve the legacy positional seed and reps arguments.
    with pytest.warns(PyfixestDeprecationWarning, match="joint.*deprecated"):
        legacy_positional = fit.confint(0.05, None, None, False, True, 1, 100)
    keyword_args = fit.confint(
        alpha=0.05,
        inference_type="simult",
        seed=1,
        reps=100,
    )
    pd.testing.assert_frame_equal(legacy_positional, keyword_args)


def test_joint_confint_preserves_keep_order():
    fit = feols("Y ~ X1 + X2", data=get_data())
    regular = fit.confint(keep=["X2", "X1"], exact_match=True)
    confint = fit.confint(
        keep=["X2", "X1"],
        exact_match=True,
        inference_type="simult",
        seed=1,
        reps=100,
    )

    assert regular.index.tolist() == ["X2", "X1"]
    assert confint.index.tolist() == ["X2", "X1"]
    np.testing.assert_allclose(
        confint.mean(axis=1).to_numpy(),
        fit.coef().loc[["X2", "X1"]].to_numpy(),
    )


def test_confint_joint_maps_to_simult():
    """The deprecated `joint=True` path matches `inference_type="simult"`."""
    fit = feols("Y ~ X1 + X2 + C(f1)", data=get_data())

    with pytest.warns(PyfixestDeprecationWarning, match="joint.*deprecated"):
        deprecated = fit.confint(joint=True, seed=1)
    simult = fit.confint(inference_type="simult", seed=1)
    pd.testing.assert_frame_equal(deprecated, simult)

    # The new spellings emit no PyfixestDeprecationWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", PyfixestDeprecationWarning)
        fit.confint(inference_type="simult", seed=1)
        fit.confint(inference_type="regular")


def test_tidy_inference_type_regular():
    """`tidy(inference_type="regular")` matches the default `tidy()` output."""
    fit = feols("Y ~ X1 + X2 + C(f1)", data=get_data())
    pd.testing.assert_frame_equal(fit.tidy(), fit.tidy(inference_type="regular"))


def test_tidy_at_another_significance_level_leaves_coeftable_unchanged():
    fit = feols("Y ~ X1 + X2", data=get_data())
    coeftable = fit.coeftable

    tidy = fit.tidy(alpha=0.10)

    assert fit.coeftable is coeftable
    np.testing.assert_allclose(tidy[["5.0%", "95.0%"]], fit.confint(alpha=0.10))


def test_get_inference_warns_and_returns_the_table_without_storing_it():
    fit = feols("Y ~ X1 + X2", data=get_data())
    coeftable = fit.coeftable

    with pytest.warns(PyfixestDeprecationWarning, match="get_inference"):
        table = fit.get_inference(alpha=0.10)

    assert fit.coeftable is coeftable
    np.testing.assert_allclose(table.conf_int.T, fit.confint(alpha=0.10))


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="requires python3.11 or lower.")
def test_against_doubleml():
    """Test joint CIs against DoubleML."""
    import doubleml as dml
    from sklearn.base import clone
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(2002)
    n_obs = 5_000
    n_vars = 100
    X = rng.normal(size=(n_obs, n_vars))
    theta = np.array([3.0, 3.0, 3.0])
    y = np.dot(X[:, :3], theta) + rng.standard_normal(size=(n_obs,))

    dml_data = dml.DoubleMLData.from_arrays(X[:, 10:], y, X[:, :10])
    learner = LinearRegression()
    ml_l = clone(learner)
    ml_m = clone(learner)
    dml_plr = dml.DoubleMLPLR(dml_data, ml_l, ml_m)
    dml_res = dml_plr.fit().bootstrap(n_rep_boot=10_000).confint(joint=True)

    df = pd.DataFrame(
        np.c_[y, X], columns=["y"] + ["X_" + str(x) for x in range(n_vars)]
    )
    m = feols(
        f"y ~ -1 + {'+'.join(['X_' + str(x) for x in range(n_vars)])}",
        df,
        vcov="hetero",
    )
    pyfixest_res = m.confint(keep="X_.$", reps=10_000, inference_type="simult")

    assert np.all(np.abs(dml_res.values - pyfixest_res.values) < 1e-2)


@pytest.mark.parametrize(
    ("vcov", "ci_low", "ci_high"),
    [
        ("hetero", [-3.2249750251, -4.5681804434], [5.0025333229, 3.6544977352]),
        (
            {"CRV1": "group_id"},
            [-3.5156148775, -4.8581745625],
            [5.2931731753, 3.9444918543],
        ),
        (
            {"CRV1": "group_id+f2"},
            [-3.5283301286, -4.8732780118],
            [5.3058884264, 3.9595953037],
        ),
    ],
)
def test_prediction_interval_uses_df_t(vcov, ci_low, ci_high):
    """Prediction intervals use the degrees of freedom of the variance estimator.

    Reference values are from R fixest 0.14.2:
    predict(feols(Y ~ X1 + X2, data, vcov), newdata, interval = "prediction")
    """
    fit = feols("Y ~ X1 + X2", data=get_data(), vcov=vcov)
    newdata = pd.DataFrame({"X1": [0.0, 1.0], "X2": [0.0, 2.0]})
    prediction = fit.predict(newdata=newdata, interval="prediction")

    np.testing.assert_allclose(prediction["ci_low"], ci_low, rtol=1e-7)
    np.testing.assert_allclose(prediction["ci_high"], ci_high, rtol=1e-7)


def test_prediction_interval_without_coefficients():
    """A fit without coefficients has no df_t but keeps finite intervals."""
    fit = feols("Y ~ 0", data=get_data(), vcov={"CRV1": "group_id"})
    assert np.isfinite(fit.predict(interval="prediction")).all(axis=None)
