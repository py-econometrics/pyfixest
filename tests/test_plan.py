"""Tests for estimation planning.

Covers the model registry, `fit_spec`, and the order and model classes of
fitted models returned by estimation functions.
"""

from __future__ import annotations

import re
from functools import partial

import numpy as np
import pandas as pd
import pytest
from formulaic.utils.stateful_transforms import stateful_transform

import pyfixest as pf
from pyfixest.demeaners import MapDemeaner
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import EstimationBatch
from pyfixest.estimation.internals.model_state import (
    EstimationOptions,
    GlmEstimationOptions,
    QuantregEstimationOptions,
    VcovSpec,
)
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.plan_ import MODEL_REGISTRY, ModelSpec, fit_spec
from pyfixest.utils.utils import Ssc

_SHARED_OPTIONS = dict(
    ssc=Ssc(),
    drop_singletons=True,
    drop_intercept=False,
    weights=None,
    weights_type="aweights",
    offset=None,
    collin_tol=1e-9,
    solver="scipy.linalg.solve",
    demeaner=MapDemeaner(),
    store_data=True,
    copy_data=True,
    lean=False,
    context={},
)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


def test_registry_covers_every_supported_method():
    expected = {
        "feols",
        "fepois",
        "feglm-logit",
        "feglm-probit",
        "feglm-gaussian",
        "quantreg",
    }
    assert set(MODEL_REGISTRY.keys()) == expected


# ---------------------------------------------------------------------------
# Fit order and model dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_option, samples",
    [
        ("fsplit", ["all", "'a'", "'b'", "'c'"]),
        ("split", ["'a'", "'b'", "'c'"]),
    ],
)
def test_multiple_estimation_fits_by_sample_then_fixed_effects(sample_option, samples):
    """Order fitted models by sample split, then by fixed effects.

    Within each fixed-effect block, models keep their formula order. For
    `fsplit`, the full sample comes first, followed by sorted split values.
    """
    data = pf.get_data(N=200, seed=17).dropna()
    data["group"] = np.resize(["b", "c", "a"], len(data))
    multi = pf.feols(
        "sw(Y, Y2) ~ X1 | csw0(f1, f2)", data=data, **{sample_option: "group"}
    )
    models = [
        "Y ~ 1 + X1",
        "Y2 ~ 1 + X1",
        "Y ~ X1 | f1",
        "Y2 ~ X1 | f1",
        "Y ~ X1 | f1 + f2",
        "Y2 ~ X1 | f1 + f2",
    ]
    assert list(multi.all_fitted_models) == [
        f"{model} (Sample: group = {sample})" for sample in samples for model in models
    ]


def test_feols_fits_iv_formulas_with_feiv():
    data = pf.get_data()
    assert type(pf.feols("Y ~ X2 | f1 | X1 ~ Z1", data=data)) is Feiv
    multi = pf.feols("sw(Y, Y2) ~ X2 | csw0(f1) | X1 ~ Z1", data=data)
    assert [type(fit) for fit in multi.to_list()] == [Feiv] * 4


@pytest.mark.parametrize(
    "estimate, estimator",
    [
        pytest.param(partial(pf.feglm, family="logit"), "logit regression", id="logit"),
        pytest.param(
            partial(pf.feglm, family="probit"), "probit regression", id="probit"
        ),
        pytest.param(
            partial(pf.feglm, family="gaussian"),
            "Gaussian GLM regression",
            id="gaussian",
        ),
        pytest.param(
            partial(pf.feglm, family="poisson"), "Poisson regression", id="poisson"
        ),
        pytest.param(pf.fepois, "Poisson regression", id="fepois"),
        pytest.param(pf.quantreg, "quantile regression", id="quantreg"),
        pytest.param(
            partial(pf.quantreg, quantile=[0.25, 0.75]),
            "quantile regression",
            id="quantile_process",
        ),
    ],
)
def test_estimators_without_iv_reject_iv_formulas(estimate, estimator):
    message = (
        f"IV estimation is not supported for {estimator}. "
        "Use feols() if the intended model is linear IV. "
        "See https://pyfixest.org/tutorials/instrumental-variables.html"
    )
    with pytest.raises(NotImplementedError, match=f"^{re.escape(message)}$"):
        estimate("Y ~ 1 | X1 ~ Z1", data=pf.get_data())


# ---------------------------------------------------------------------------
# Method-specific estimation options
# ---------------------------------------------------------------------------

_GLM_KWARGS = {
    "demeaner": MapDemeaner(fixef_tol=1e-3),
    "iwls_tol": 1e-7,
    "iwls_maxiter": 13,
    "separation_check": ["fe"],
    "accelerate": False,
}
_GLM_OPTIONS = {
    "demeaner": MapDemeaner(fixef_tol=1e-3),
    "tol": 1e-7,
    "maxiter": 13,
    "separation_check": ["fe"],
    "accelerate": False,
}


@pytest.mark.parametrize(
    "estimate,options_cls,expected",
    [
        # feols: the shared options only, with the configured demeaner
        (
            lambda data: pf.feols(
                "Y ~ X1 | f1",
                data,
                demeaner=MapDemeaner(fixef_tol=1e-3),
                fixef_rm="none",
                weights="weights",
                collin_tol=1e-8,
            ),
            EstimationOptions,
            {
                "demeaner": MapDemeaner(fixef_tol=1e-3),
                "drop_singletons": False,
                "weights": "weights",
                "collin_tol": 1e-8,
                "offset": None,
            },
        ),
        # fepois: the IRLS options, the offset, and the user's `accelerate`
        (
            lambda data: pf.fepois(
                "Y ~ X1 | f1", data.assign(Y=data.Y.abs()), offset="X2", **_GLM_KWARGS
            ),
            GlmEstimationOptions,
            {**_GLM_OPTIONS, "offset": "X2"},
        ),
        # feglm-logit: the IRLS options; only Poisson takes an offset
        (
            lambda data: pf.feglm(
                "Y ~ X1 | f1",
                data.assign(Y=(data.Y > 0).astype(int)),
                family="logit",
                **_GLM_KWARGS,
            ),
            GlmEstimationOptions,
            {**_GLM_OPTIONS, "offset": None},
        ),
        # quantreg: the solver options of the quantile fit
        (
            lambda data: pf.quantreg(
                "Y ~ X1",
                data,
                quantile=0.5,
                method="pfn",
                tol=1e-5,
                maxiter=7,
                seed=42,
            ),
            QuantregEstimationOptions,
            {
                "quantile": 0.5,
                "method": "pfn",
                "quantile_tol": 1e-5,
                "quantile_maxiter": 7,
                "seed": 42,
            },
        ),
    ],
)
def test_estimation_functions_build_the_options_of_the_method(
    estimate, options_cls, expected
):
    """Each estimation function builds the options value its model class takes."""
    data = pf.get_data().dropna()
    options = estimate(data).options
    assert type(options) is options_cls
    for name, value in expected.items():
        assert getattr(options, name) == value, name


def test_fepois_and_feglm_poisson_honor_accelerate():
    """`accelerate=False` must reach the fitted model, not just `fepois()`'s default.

    Regression test: the `fepois` and `feglm-poisson` calls share the
    `"fepois"` planner entry, which used to hard-code `accelerate=True` for
    that entry regardless of what the caller asked for — silently ignoring
    an explicit `accelerate=False` passed through either `fepois()` or
    `feglm(family="poisson")`.
    """
    data = pf.get_data(model="Fepois")

    fit_default = pf.fepois("Y ~ X1 + X2 | f1", data)
    assert fit_default.options.accelerate is True

    fit_fepois = pf.fepois("Y ~ X1 + X2 | f1", data, accelerate=False)
    assert fit_fepois.options.accelerate is False

    fit_feglm = pf.feglm("Y ~ X1 + X2 | f1", data, family="poisson", accelerate=False)
    assert fit_feglm.options.accelerate is False


def test_multiple_estimation_models_share_the_estimation_options():
    """Fitted models in a multiple estimation share one `EstimationOptions`."""
    multi = pf.feols(
        "sw(Y, Y2) ~ csw(X1, X2) | f1", data=pf.get_data(), collin_tol=1e-8
    )
    options = [fit.options for fit in multi.to_list()]
    assert len(options) == 4
    assert all(option is options[0] for option in options)
    assert options[0].collin_tol == 1e-8


def test_quantile_process_children_get_distinct_quantiles_shared_options():
    """Each child `Quantreg` in `QuantregMulti` carries its own quantile but
    shares every other option, notably `seed`, so bootstrap-style draws stay
    reproducible across the quantiles fit within one process.
    """
    fits = pf.quantreg(
        "Y ~ X1", pf.get_data(), quantile=[0.25, 0.5, 0.75], method="pfn", seed=7
    )
    children = fits.all_fitted_models.values()
    assert sorted(child.options.quantile for child in children) == [0.25, 0.5, 0.75]
    for child in children:
        assert child.options.seed == 7
        assert child.options.method == "pfn"


# ---------------------------------------------------------------------------
# End-to-end smoke: planner output matches the public API
# ---------------------------------------------------------------------------


def test_multiple_estimation_keeps_formula_order_across_batches():
    """Return models in formula order when a batch's models are not adjacent.

    `X2` has missing values, so the first and the third model share an
    estimation sample and the second has its own.
    """
    data = pf.get_data(N=200, seed=17).dropna()
    data.loc[data.index[::4], "X2"] = np.nan
    multi = pf.feols("Y ~ sw(X1, X2, Z1) | f1", data=data)
    assert list(multi.all_fitted_models) == [
        "Y ~ X1 | f1",
        "Y ~ X2 | f1",
        "Y ~ Z1 | f1",
    ]
    assert [fit.sample_info.n_rows for fit in multi.to_list()] == [
        pf.feols(f"Y ~ {regressor} | f1", data=data).sample_info.n_rows
        for regressor in ["X1", "X2", "Z1"]
    ]


def test_multiple_estimation_keeps_preconditioners_of_fixed_effects_apart():
    """Give each set of fixed effects its own preconditioner on one sample.

    Both models use the same rows, but their fixed effects differ in their
    number of levels, so the preconditioner of one does not fit the other.
    """
    data = pf.get_data(N=500, seed=17).dropna()
    data["few"] = np.arange(len(data)) % 5
    multi = pf.feols("Y ~ X1 | sw(f1 + f2, f1 + few)", data=data)
    alone = pf.feols("Y ~ X1 | f1 + few", data=data)
    np.testing.assert_allclose(multi.to_list()[1].coef(), alone.coef(), rtol=1e-10)


def test_multiple_estimation_keeps_columns_of_mixed_dtypes_apart():
    """Give a later model of a batch its own columns when their dtypes differ.

    The second model adds a float, an integer and a float column to the
    batch, in this order.
    """
    data = pf.get_data(N=200, seed=17).dropna()
    data["k"] = np.arange(len(data)) % 7
    multi = pf.feols("Y ~ sw(X1, X2 + k + Z1) | f1", data=data)
    alone = pf.feols("Y ~ X2 + k + Z1 | f1", data=data)
    np.testing.assert_allclose(multi.to_list()[1].coef(), alone.coef(), rtol=1e-10)


@pytest.mark.parametrize(
    "fixed_effects", ["", " | f"], ids=["no fixed effects", "fixed effects"]
)
@pytest.mark.filterwarnings("ignore:Dropped 1 row", "ignore:1 collinear regressor")
def test_multiple_estimation_keeps_equally_named_columns_of_other_values_apart(
    fixed_effects,
):
    """Give a model of a batch its own column when another model's has its name.

    Both models drop the last row: `y` is infinite there and `v` is missing.
    A contrast is encoded on the rows without missing values, so only the
    model of `v` encodes it without the level of the last row. With fixed
    effects, the model of `v` also demeans its own column.
    """
    data = pd.DataFrame(
        {
            "y": [1, 4, 3, 6, 2, 7, 5, 9, 4, 6, 8, 13, np.inf],
            "v": [1, 4, 3, 6, 2, 7, 5, 9, 4, 6, 8, 13, np.nan],
            "g": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2],
            "f": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0],
        }
    )
    multi = pf.feols(f"sw(y, v) ~ C(g, contr.sum){fixed_effects}", data=data)
    alone = pf.feols(f"v ~ C(g, contr.sum){fixed_effects}", data=data)
    np.testing.assert_allclose(multi.to_list()[1].coef(), alone.coef(), rtol=1e-10)


@pytest.mark.parametrize(
    "regressor",
    [
        pytest.param("x", id="regressor of both models"),
        pytest.param("times(x)", id="columns of the second model only"),
    ],
)
def test_multiple_estimation_keeps_models_with_other_slope_values_apart(regressor):
    """Fit a model on its own fixed effects when its slope has other values.

    Both models render the fixed effects `f[change(z)]`, but `change()`
    returns `z` for the first model and `z**2` for the second. `times()`
    doubles the regressor of the second model, so that model shares no
    column with the first.
    """
    rng = np.random.default_rng(7)
    n = 600
    z = rng.normal(size=n)
    x = rng.normal(size=n) + 0.5 * z + 0.5 * z**2
    data = pd.DataFrame(
        {
            "y": x + rng.normal(size=n) + z,
            "v": x + rng.normal(size=n) + z**2,
            "x": x,
            "z": z,
            "f": np.repeat(np.arange(20), 30),
        }
    )
    powers, factors = iter([1, 2]), iter([1, 2])
    multi = pf.feols(
        f"sw(y, v) ~ {regressor} | f[change(z)]",
        data,
        context={
            "change": lambda z: z ** next(powers),
            "times": lambda x: x * next(factors),
        },
    )
    alone = pf.feols(
        f"v ~ {regressor} | f[change(z)]",
        data,
        context={"change": lambda z: z**2, "times": lambda x: 2 * x},
    )
    second = multi.to_list()[1]
    assert second.sample_info.n_rows == n
    np.testing.assert_allclose(second.coef(), alone.coef(), rtol=1e-10)
    np.testing.assert_allclose(second.se(), alone.se(), rtol=1e-10)


@pytest.mark.parametrize(
    "fml, n_demeaned_columns",
    [
        pytest.param("Y ~ csw(X1, X2) | f1", [3], id="regressor of two models"),
        pytest.param(
            "Y + Y2 ~ X2 | f1 | X1 ~ Z1",
            [4, 1, 3, 3],
            id="regressor, endogenous variable and instrument",
        ),
    ],
)
def test_models_of_a_batch_demean_a_shared_column_once(
    fml, n_demeaned_columns, monkeypatch
):
    """Demean a column once for all models and roles of a batch that hold it.

    `X1` is a regressor and the endogenous variable of both IV models, `X2`
    a regressor and an instrument. One call demeans the dependent variables
    and regressors of both, `Y`, `Y2`, `X1` and `X2`; the first model then
    demeans the instrument `Z1`. The first stage of each is a fit of its own
    and demeans its three columns again.
    """
    demean = MapDemeaner.demean
    demeaned: list[int] = []

    def record(self, x, *args, **kwargs):
        demeaned.append(x.shape[1])
        return demean(self, x, *args, **kwargs)

    monkeypatch.setattr(MapDemeaner, "demean", record)
    data = pf.get_data(N=200, seed=17).dropna()
    pf.feols(fml, data=data, demeaner=MapDemeaner())
    assert demeaned == n_demeaned_columns


@pytest.mark.filterwarnings("ignore:The Quantile Regression implementation")
def test_quantile_process_models_keep_their_own_transform_state():
    """Predict from one quantile's model without changing another's predictions.

    `change()` stores the last value it saw, so a prediction changes the
    state it reads. The model of each quantile has a model matrix of its own
    and with it a state of its own.
    """

    @stateful_transform
    def change(x, _state=None):
        previous = _state.get("previous", 0)
        _state["previous"] = x.iloc[-1]
        return x - x.shift(1, fill_value=previous)

    data = pf.get_data(N=200, seed=17).dropna()
    newdata = pd.DataFrame({"X1": [1.0, 2.0]})

    def predict_upper(*, lower_first: bool) -> np.ndarray:
        lower, upper = pf.quantreg(
            "Y ~ change(X1)",
            data,
            quantile=[0.25, 0.75],
            vcov="iid",
            seed=1,
            context={"change": change},
        ).to_list()
        if lower_first:
            lower.predict(newdata=newdata)
        return upper.predict(newdata=newdata)

    np.testing.assert_array_equal(
        predict_upper(lower_first=True), predict_upper(lower_first=False)
    )


def test_public_feols_matches_legacy_behavior():
    """Sanity check: the planner doesn't change end-to-end results."""
    data = pf.get_data()
    fit = pf.feols("Y ~ X1 + X2 | f1 + f2", data)
    # If the planner regressed anything, coefficients would shift.
    assert abs(fit.coef().iloc[0] - (-0.9240461507764969)) < 1e-10


def test_fit_spec_uses_the_structural_lifecycle_contract():
    """The generic pipeline delegates estimator-specific work through hooks."""
    events: list[str] = []

    class StubModel:
        _X_is_empty = False

        def __init__(self, **kwargs):
            self.events = events

        def _validate_response(self):
            self.events.append("validate")

        def get_fit(self):
            self.events.append("fit")

        def _publish_fit_statistics(self):
            self.events.append("fit statistics")

        def _check_vcov_support(self, spec):
            assert spec == iid
            self.events.append("check vcov")

        def _vcov_from_spec(self, spec):
            assert spec == iid
            self.events.append("vcov")

        def _finalize_fit(self):
            self.events.append("finalize")

        def _clear_attributes(self):
            self.events.append("clear")

        def _iter_models(self):
            return ()

    iid = VcovSpec.from_user_input("iid")
    formula = Formula.parse("Y ~ X1")[0]
    spec = ModelSpec(
        method="quantreg",
        model_cls=StubModel,
        formula=formula,
        data=pf.get_data(),
        options=EstimationOptions(**_SHARED_OPTIONS),
        sample_split=None,
    )
    fit_spec(
        spec,
        model_matrices=(),
        batch=EstimationBatch(),
        vcov=iid,
    )

    assert events == [
        "validate",
        "check vcov",
        "fit",
        "fit statistics",
        "vcov",
        "finalize",
    ], "fit_spec returns complete models; the estimation functions apply retention"


@pytest.mark.parametrize("weights", [None, "weights"])
def test_distinct_structures_with_same_display_survive(weights):
    """#1776: model identity and demean-cache scopes use parsed semantics."""
    data = pf.get_data(N=400, seed=123).dropna()
    references = ["Y ~ {X1 + X2} | f1", "Y ~ X1 + X2 | f1"]
    multi = pf.feols(
        "Y ~ sw({X1 + X2}, X1 + X2) | f1",
        data=data,
        weights=weights,
        fixef_rm="none",
    )
    fits = multi.to_list()
    assert list(multi.all_fitted_models) == [fit.model.model_name for fit in fits]
    assert all(multi.all_fitted_models[fit.model.model_name] is fit for fit in fits)
    assert len(fits) == len(references)
    for fit, reference_formula in zip(fits, references, strict=True):
        reference = pf.feols(
            reference_formula, data=data, weights=weights, fixef_rm="none"
        )
        assert list(fit.coef().index) == list(reference.coef().index)
        np.testing.assert_allclose(
            fit.coef(), reference.coef(), rtol=1e-10, err_msg="stepwise coefficients"
        )
        np.testing.assert_allclose(
            fit.se(), reference.se(), rtol=1e-10, err_msg="stepwise standard errors"
        )


@pytest.mark.parametrize(
    "first_term, second_term",
    [
        pytest.param("`X1 ** 2`", "{X1 ** 2}", id="literal_vs_expression"),
        pytest.param("i(f3, X2)", "i(f3, np.exp(X2 / 5))", id="transformed_i"),
        pytest.param("i(f3, log(X2 + 10))", "i(f3, log(X2 + 20))", id="shifted_log_i"),
    ],
)
@pytest.mark.parametrize("reverse_order", [False, True], ids=["forward", "reversed"])
def test_demean_cache_distinguishes_colliding_columns(
    first_term, second_term, reverse_order
):
    """Sharing a demeaning cache must not change either model's results.

    Here, "colliding" means equal encoded column names but different values,
    e.g. a literal ``X1 ** 2`` column versus the evaluated square of ``X1``.
    Each model in ``sw(...)`` must match its own separate fit in coefficients,
    standard errors, and predictions, whichever model populates the cache first.
    """
    data = pf.get_data(N=1000, seed=7).dropna().reset_index(drop=True)
    # The literal column must differ from the calculated square.
    data["X1 ** 2"] = 3 * np.sin(data.X1)
    if reverse_order:
        first_term, second_term = second_term, first_term

    # Separate calls cannot reuse each other's demeaned columns.
    first_alone = pf.feols(f"Y ~ {first_term} | f1", data=data, fixef_rm="none")
    second_alone = pf.feols(f"Y ~ {second_term} | f1", data=data, fixef_rm="none")

    # These models share a cache because they use the same fixed effects.
    stepwise_fits = pf.feols(
        f"Y ~ sw({first_term}, {second_term}) | f1", data=data, fixef_rm="none"
    ).to_list()

    for separate_fit, stepwise_fit in zip(
        (first_alone, second_alone), stepwise_fits, strict=True
    ):
        np.testing.assert_allclose(
            stepwise_fit.coef(), separate_fit.coef(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            stepwise_fit.se(), separate_fit.se(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            stepwise_fit.predict(), separate_fit.predict(), rtol=1e-10, atol=1e-10
        )


def test_full_sample_and_group_named_all_have_distinct_identity():
    data = pf.get_data(N=300).dropna()
    data["group"] = np.resize(["all", "'all'", "rest"], len(data))
    multi = pf.feols("Y ~ X1 | f1", data=data, fsplit="group")
    fits = multi.to_list()
    assert [fit.model.sample_split.value for fit in fits] == [
        None,
        "'all'",
        "all",
        "rest",
    ]
    assert all(multi.all_fitted_models[fit.model.model_name] is fit for fit in fits)


@pytest.mark.parametrize("fml", ["Y ~ sw(X1, X2)", "Y ~ sw(X1, X2) | f1"])
@pytest.mark.parametrize("split", [False, True])
def test_multiple_models_support_name_lookup(fml, split):
    data = pf.get_data(N=200, seed=17).dropna()
    data["group"] = data.f1 % 2
    multi = pf.feols(fml, data=data, fsplit="group" if split else None)
    models = multi.to_list()
    assert list(multi.all_fitted_models) == [fit.model.model_name for fit in models]
    for fit in models:
        assert multi.all_fitted_models[fit.model.model_name] is fit
        reference = pf.feols(fit.model.formula, data=data)
        suffix = ""
        if fit.model.sample_split is not None:
            value = fit.model.sample_split.value
            suffix = f" (Sample: group = {'all' if value is None else value})"
        assert fit.model.model_name == reference.model.model_name + suffix


def test_quantile_models_support_name_lookup():
    multi = pf.quantreg(
        "Y ~ X1",
        pf.get_data(N=100, seed=17).dropna(),
        quantile=[0.25, 0.75],
        method="pfn",
        seed=7,
    )
    models = multi.to_list()
    assert len(models) == 2
    assert list(multi.all_fitted_models) == [fit.model.model_name for fit in models]
    for fit in models:
        assert multi.all_fitted_models[fit.model.model_name] is fit
        assert fit.model.model_name.endswith(f"(q = {fit.options.quantile})")


def test_expanded_models_have_unambiguous_string_keys():
    data = pf.get_data(N=200, seed=17).dropna()
    names = ["Y ~ {X1 + X2} | f1", "Y ~ X1 + X2 | f1"]
    multi = pf.feols("Y ~ sw({X1 + X2}, X1 + X2) | f1", data=data, fixef_rm="none")
    assert list(multi.all_fitted_models) == names
    for fit, name in zip(multi.to_list(), names, strict=True):
        assert fit.model.model_name == name
        assert multi.all_fitted_models[name] is fit


@pytest.mark.parametrize(
    "estimator, fml, preserved",
    [
        (pf.feols, "Y ~ X1 - 1", "0 + X1"),
        (pf.fepois, "Y ~ X1 - 1", "0 + X1"),
        (pf.feglm, "Y ~ X1 - 1", "0 + X1"),
        (pf.quantreg, "Y ~ X1 - 1", "0 + X1"),
        (pf.feols, "Y ~ {X1 + X2}", "{X1 + X2}"),
        (pf.feols, "`out come` ~ `X1 + X2`", "`out come` ~ 1 + `X1 + X2`"),
        (pf.feols, "Y ~ X1 - 1 | X2 ~ Z1 - 1", "0 + X1 + [X2 ~ Z1]"),
        (pf.feols, "Y ~ {X1 + X1 ** 2} | f1 | X2 ~ {Z1 + Z2}", "{Z1 + Z2}"),
    ],
)
def test_public_formula_roundtrip_preserves_estimation(estimator, fml, preserved):
    """#1735/#1759: a public formula must replay the expanded specification."""
    data = pf.get_data(N=400, seed=8123).dropna()
    data["out come"] = data.Y
    data["X1 + X2"] = data.X1
    options = {"fixef_rm": "none"}
    if estimator is pf.quantreg:
        options = {}
    elif estimator is pf.fepois:
        data["Y"] = np.round(np.abs(data.Y))
    elif estimator is pf.feglm:
        options["family"] = "gaussian"
    fit = estimator(fml, data=data, **options)
    assert preserved in fit.model.formula
    replay = estimator(fit.model.formula, data=data, **options)
    assert list(replay.coef().index) == list(fit.coef().index)
    np.testing.assert_allclose(replay.coef(), fit.coef(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(replay.se(), fit.se(), rtol=1e-10, atol=1e-10)
