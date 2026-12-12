"""`fit.vcov(V)` after fitting must match fitting with `vcov=V`.

The update matrix is a fit-versus-update consistency check. Both paths compute
the covariance with the same code, so it catches state that an update keeps
from the earlier variance estimator or fails to refresh, not wrong numbers;
the external comparison suites check those.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import (
    MissingModelDataError,
    NanInClusterVarError,
    VcovTypeNotSupportedError,
)

Vcov = str | dict[str, str]
VcovKwargs = dict[str, str | int] | None

HAC_KWARGS: dict[str, str | int] = {"time_id": "period", "panel_id": "unit", "lag": 2}
VCOVS: dict[str, tuple[Vcov, VcovKwargs]] = {
    "iid": ("iid", None),
    "HC1": ("HC1", None),
    "HC3": ("HC3", None),
    "CRV1": ({"CRV1": "group"}, None),
    "two-way CRV1": ({"CRV1": "group + period"}, None),
    "CRV3": ({"CRV3": "group"}, None),
    "NW": ("NW", HAC_KWARGS),
    "DK": ("DK", HAC_KWARGS),
    "nid": ("nid", None),
}

NO_NID = "Only models of type Quantreg"
NO_HC3 = "HC2 and HC3 variance estimators are not supported"
NO_CRV3 = "CRV3 inference is not supported"
NO_MULTIWAY = "Multiway clustering is not supported"
NO_HAC = "HAC inference is not supported"
# Heteroskedasticity-robust quantile regression is left out until #1744 is fixed.
QUANTREG_UNSUPPORTED = {
    "two-way CRV1": NO_MULTIWAY,
    "CRV3": NO_CRV3,
    "NW": NO_HAC,
    "DK": NO_HAC,
}
QUANTREG_SKIPPED = {"HC1", "HC3"}


def _feols(formula: str) -> Callable[..., Any]:
    return lambda data, **kwargs: pf.feols(formula, data, **kwargs)


def _feglm(formula: str, family: str) -> Callable[..., Any]:
    return lambda data, **kwargs: pf.feglm(formula, data, family=family, **kwargs)


def _quantreg(quantile: float | list[float]) -> Callable[..., Any]:
    return lambda data, **kwargs: pf.quantreg(
        "y ~ x1 + x2", data, quantile=quantile, **kwargs
    )


# estimator -> (fit function, variance estimators it rejects and why)
ESTIMATORS: dict[str, tuple[Callable[..., Any], dict[str, str]]] = {
    "OLS": (_feols("y ~ x1 + x2"), {"nid": NO_NID}),
    "OLS with fixed effects": (
        _feols("y ~ x1 + x2 | group"),
        {"HC3": NO_HC3, "nid": NO_NID},
    ),
    "IV": (
        _feols("y ~ x1 + [endog ~ z] | group"),
        {"HC3": NO_HC3, "CRV3": NO_CRV3, "nid": NO_NID},
    ),
    "Poisson": (
        lambda data, **kwargs: pf.fepois("count ~ x1 + x2 | group", data, **kwargs),
        {"HC3": NO_HC3, "nid": NO_NID},
    ),
    # every observation in the second half is separated, which leaves `half`
    # with one level
    "Poisson with separation": (
        lambda data, **kwargs: pf.fepois(
            "count_first_half ~ x1 + x2 | group + half", data, **kwargs
        ),
        {"HC3": NO_HC3, "nid": NO_NID},
    ),
    "logit": (
        _feglm("binary ~ x1 + x2 | group", "logit"),
        {"HC3": NO_HC3, "CRV3": NO_CRV3, "nid": NO_NID},
    ),
    "Gaussian GLM": (
        _feglm("y ~ x1 + x2 | group", "gaussian"),
        {"HC3": NO_HC3, "CRV3": NO_CRV3, "nid": NO_NID},
    ),
    "quantile regression": (_quantreg(0.5), QUANTREG_UNSUPPORTED),
    "multiple estimation": (
        _feols("y ~ csw(x1, x2) | group"),
        {"HC3": NO_HC3, "nid": NO_NID},
    ),
    "quantile process": (_quantreg([0.25, 0.75]), QUANTREG_UNSUPPORTED),
}

SUPPORTED = [
    pytest.param(estimator, vcov, id=f"{estimator}-{vcov}")
    for estimator, (_, unsupported) in ESTIMATORS.items()
    for vcov in VCOVS
    if vcov not in unsupported
    and not ("quantile" in estimator and vcov in QUANTREG_SKIPPED)
]
# Variance estimators that read no column of the estimation sample, so a fit
# made with `store_data=False` can switch to them.
COLUMN_FREE = {
    name
    for name, (vcov, vcov_kwargs) in VCOVS.items()
    if isinstance(vcov, str) and vcov_kwargs is None
}
SUPPORTED_WITHOUT_STORED_DATA = [
    param for param in SUPPORTED if param.values[1] in COLUMN_FREE
]
UNSUPPORTED = [
    pytest.param(estimator, vcov, message, id=f"{estimator}-{vcov}")
    for estimator, (_, unsupported) in ESTIMATORS.items()
    for vcov, message in unsupported.items()
]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Return a balanced panel of 30 units in 10 groups over 10 periods."""
    rng = np.random.default_rng(8)
    unit = np.repeat(np.arange(30), 10)
    period = np.tile(np.arange(10), 30)
    group = unit // 3
    n = unit.size
    x1, x2, z = rng.normal(size=(3, n))
    group_effect = rng.normal(size=10)[group]
    endog = 0.8 * z + 0.3 * group_effect + rng.normal(size=n)
    y = 1 + x1 - 0.5 * x2 + 0.7 * endog + group_effect + rng.normal(size=n)
    latent = 0.5 * x1 - 0.3 * x2 + 0.5 * group_effect + rng.logistic(size=n)
    return pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "group": group,
            "x1": x1,
            "x2": x2,
            "z": z,
            "endog": endog,
            "y": y,
            "count": rng.poisson(np.exp(0.2 + 0.3 * x1 + 0.2 * group_effect)),
            "binary": (latent > 0).astype(int),
        }
    ).assign(
        half=lambda d: d["unit"] // 15,
        count_first_half=lambda d: d["count"] * (d["half"] == 0),
    )


def _fits(result: Any) -> list[Any]:
    """List the fitted models of a single fit or a multiple estimation."""
    if isinstance(result, pf.estimation.FixestMulti_.FixestMulti):
        return result.to_list()
    return [result]


def _assert_same_inference(updated: Any, fitted: Any) -> None:
    """Compare the inference components `vcov()` publishes."""
    actual, expected = updated.variance_covariance, fitted.variance_covariance
    assert actual.spec == expected.spec
    assert actual.G == expected.G
    assert actual.df_k == expected.df_k
    assert actual.df_t == expected.df_t
    assert (actual.meat is None) == (expected.meat is None)
    for name in ("ssc", "vcov", "meat"):
        if getattr(expected, name) is not None:
            np.testing.assert_array_equal(
                getattr(actual, name), getattr(expected, name), err_msg=name
            )
    for column in ("se", "tstat", "pvalue", "conf_int"):
        np.testing.assert_array_equal(
            getattr(updated.coeftable, column),
            getattr(fitted.coeftable, column),
            err_msg=column,
        )
    # only OLS fits run the joint Wald test at fit time
    assert getattr(updated, "wald", None) == getattr(fitted, "wald", None)
    if hasattr(fitted, "first_stage"):
        assert updated.first_stage.diagnostics == fitted.first_stage.diagnostics
        _assert_same_inference(updated.first_stage.model, fitted.first_stage.model)


def _inference_components(model: Any) -> tuple[Any, ...]:
    """List the components `vcov()` replaces; absent ones are `None`."""
    return (
        model.variance_covariance,
        model.coeftable,
        getattr(model, "wald", None),
        getattr(model, "first_stage", None),
    )


@pytest.mark.parametrize("estimator, vcov_name", SUPPORTED)
def test_vcov_update_matches_fitting_with_that_vcov(
    panel: pd.DataFrame, estimator: str, vcov_name: str
) -> None:
    fit, _ = ESTIMATORS[estimator]
    vcov, vcov_kwargs = VCOVS[vcov_name]
    kwargs = {} if vcov_kwargs is None else {"vcov_kwargs": vcov_kwargs}
    # Every target differs from this clustering, so an update that reuses the
    # starting cluster state gives different inference.
    start: Vcov = {"CRV1": "period"}

    fitted = fit(panel, vcov=vcov, **kwargs)
    updated = fit(panel, vcov=start).vcov(vcov, vcov_kwargs=vcov_kwargs)

    _assert_same_inference_of_each_fit(updated, fitted)


@pytest.mark.parametrize("estimator, vcov_name", SUPPORTED_WITHOUT_STORED_DATA)
def test_vcov_update_without_stored_data_matches_fitting_with_that_vcov(
    panel: pd.DataFrame, estimator: str, vcov_name: str
) -> None:
    fit, _ = ESTIMATORS[estimator]
    vcov, _ = VCOVS[vcov_name]

    fitted = fit(panel, vcov=vcov)
    updated = fit(panel, vcov={"CRV1": "period"}, store_data=False).vcov(vcov)

    _assert_same_inference_of_each_fit(updated, fitted)


@pytest.mark.parametrize(
    "fit, vcov",
    [
        # `single` marks one row, whose leverage is then one: HC3 divides by zero.
        (_feols("y ~ x1 + single"), "HC3"),
        (_feglm("count ~ x1 + single", "poisson"), "HC3"),
        # the Hall-Sheather bandwidth of this quantile extends below zero
        (_quantreg(0.01), "iid"),
    ],
    ids=["OLS", "Poisson", "quantile regression"],
)
def test_vcov_with_non_finite_entries_leaves_no_joint_wald_test(
    panel: pd.DataFrame, fit: Callable[..., Any], vcov: str
) -> None:
    data = panel.assign(single=lambda d: (d.index == d["count"].gt(0).idxmax()) * 1.0)

    fitted = fit(data, vcov=vcov)
    updated = fit(data, vcov="hetero").vcov(vcov)

    for model in (fitted, updated):
        assert not np.isfinite(model.variance_covariance.vcov).all()
        assert not hasattr(model, "wald")


@pytest.mark.parametrize(
    "storage, vcov_name, remedy",
    [
        ({"store_data": False}, "CRV1", "store_data=True and lean=False"),
        ({"store_data": False}, "NW", "store_data=True and lean=False"),
        ({"lean": True}, "iid", "lean=False"),
        ({"lean": True, "store_data": False}, "iid", "lean=False"),
    ],
    ids=["store_data=False-CRV1", "store_data=False-NW", "lean-iid", "both-iid"],
)
@pytest.mark.parametrize(
    "estimator", ["OLS", "IV", "Poisson", "Gaussian GLM", "quantile regression"]
)
def test_vcov_update_without_the_state_it_reads_raises(
    panel: pd.DataFrame,
    estimator: str,
    storage: dict[str, bool],
    vcov_name: str,
    remedy: str,
) -> None:
    fit, unsupported = ESTIMATORS[estimator]
    if vcov_name in unsupported:
        pytest.skip(f"{estimator} rejects {vcov_name} whatever it retained")
    vcov, vcov_kwargs = VCOVS[vcov_name]

    result = fit(panel, **storage)
    before = [_inference_components(model) for model in _fits(result)]
    with pytest.raises(
        MissingModelDataError,
        match=rf"`vcov` needs .*did not retain\. Refit with {remedy}\.$",
    ):
        result.vcov(vcov, vcov_kwargs=vcov_kwargs)
    _assert_unchanged(result, before)


def _assert_same_inference_of_each_fit(updated: Any, fitted: Any) -> None:
    updated_fits, fitted_fits = _fits(updated), _fits(fitted)
    assert len(updated_fits) == len(fitted_fits)
    for updated_fit, fitted_fit in zip(updated_fits, fitted_fits, strict=True):
        _assert_same_inference(updated_fit, fitted_fit)


@pytest.mark.parametrize("estimator, vcov_name, message", UNSUPPORTED)
def test_unsupported_vcov_raises_and_leaves_the_fit_unchanged(
    panel: pd.DataFrame, estimator: str, vcov_name: str, message: str
) -> None:
    fit, _ = ESTIMATORS[estimator]
    vcov, vcov_kwargs = VCOVS[vcov_name]
    unsupported = (NotImplementedError, VcovTypeNotSupportedError)

    result = fit(panel, vcov="iid")
    before = [_inference_components(model) for model in _fits(result)]
    with pytest.raises(unsupported, match=message):
        result.vcov(vcov, vcov_kwargs=vcov_kwargs)
    _assert_unchanged(result, before)

    # Fitting with the variance estimator fails the same way. quantreg() has
    # no `vcov_kwargs`, so its HAC rejection is reachable through vcov() only.
    if vcov_kwargs is None:
        with pytest.raises(unsupported, match=message):
            fit(panel, vcov=vcov)


def _assert_unchanged(result: Any, before: list[tuple[Any, ...]]) -> None:
    after = [_inference_components(model) for model in _fits(result)]
    assert all(
        new is old
        for new_components, old_components in zip(after, before, strict=True)
        for new, old in zip(new_components, old_components, strict=True)
    )


def test_multiple_estimation_rejecting_the_vcov_for_a_later_model_changes_none(
    panel: pd.DataFrame,
) -> None:
    # HC3 is supported for the first model, which has no fixed effects.
    multi = pf.feols("y ~ x1 | csw0(group)", panel, vcov="iid")
    before = [_inference_components(model) for model in multi.to_list()]

    with pytest.raises(VcovTypeNotSupportedError, match=NO_HC3):
        multi.vcov("HC3")

    _assert_unchanged(multi, before)


def test_multiple_estimation_failing_to_compute_a_later_model_changes_none(
    panel: pd.DataFrame,
) -> None:
    # The cluster variable is missing in one row, which only the second model uses.
    data = panel.assign(y2=panel["y"], cluster=panel["group"].astype(float))
    data.loc[0, ["y", "cluster"]] = np.nan
    multi = pf.feols("y + y2 ~ x1", data, vcov="iid")
    before = [_inference_components(model) for model in multi.to_list()]

    with pytest.raises(NanInClusterVarError, match="'cluster'"):
        multi.vcov({"CRV1": "cluster"})

    _assert_unchanged(multi, before)


@pytest.mark.hac
@pytest.mark.parametrize(
    "vcov, vcov_kwargs, rows",
    [
        ("NW", HAC_KWARGS, slice(None)),
        ("DK", HAC_KWARGS, slice(None)),
        # one unit is a single time series
        ("NW", {"time_id": "period", "lag": 2}, slice(0, 10)),
    ],
    ids=["panel NW", "DK", "time-series NW"],
)
def test_hac_is_invariant_to_row_order(
    panel: pd.DataFrame, vcov: str, vcov_kwargs: dict[str, str | int], rows: slice
) -> None:
    data = panel.iloc[rows]
    shuffled = data.sample(frac=1, random_state=3)

    fit = pf.feols("y ~ x1", data, vcov=vcov, vcov_kwargs=vcov_kwargs)
    fit_shuffled = pf.feols("y ~ x1", shuffled, vcov=vcov, vcov_kwargs=vcov_kwargs)

    np.testing.assert_allclose(
        fit_shuffled.variance_covariance.vcov,
        fit.variance_covariance.vcov,
        rtol=1e-10,
        err_msg="vcov",
    )


@pytest.mark.hac
def test_hac_without_lags_on_an_unbalanced_panel(panel: pd.DataFrame) -> None:
    """With `lag=0`, Newey-West and Driscoll-Kraay reduce to simpler meats.

    Without lags, no score is paired with a score from another period:

    - Newey-West keeps each observation's own outer product, so its meat is
      `scores.T @ scores`, the heteroskedasticity-robust meat.
    - Driscoll-Kraay sums the scores within each period and keeps each period
      total's own outer product, which is the meat of clustering on the period.

    Both expected meats come from code outside the HAC path, so the test
    checks how the HAC code groups observations by unit and by period. Units
    of different lengths make a wrong grouping change the result.
    """
    # units keep their first 4 to 10 periods
    unbalanced = panel[panel["period"] < 4 + panel["unit"] % 7]
    kwargs: dict[str, str | int] = {"time_id": "period", "panel_id": "unit", "lag": 0}

    newey_west = pf.feols("y ~ x1 + x2", unbalanced, vcov="NW", vcov_kwargs=kwargs)
    driscoll_kraay = pf.feols("y ~ x1 + x2", unbalanced, vcov="DK", vcov_kwargs=kwargs)
    by_period = pf.feols("y ~ x1 + x2", unbalanced, vcov={"CRV1": "period"})

    def unadjusted_meat(fit: Any) -> np.ndarray:
        # the published meat carries the small-sample adjustment factor
        covariance = fit.variance_covariance
        return covariance.meat / covariance.ssc[0]

    scores = newey_west.sandwich.scores
    np.testing.assert_allclose(
        unadjusted_meat(newey_west),
        scores.T @ scores,
        rtol=1e-12,
        err_msg="Newey-West meat",
    )
    np.testing.assert_allclose(
        unadjusted_meat(driscoll_kraay),
        unadjusted_meat(by_period),
        rtol=1e-12,
        err_msg="Driscoll-Kraay meat",
    )
