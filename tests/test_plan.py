"""Tests for estimation planning.

Covers the model registry, and the order and model classes of fitted models
returned by estimation functions.
"""

from __future__ import annotations

import re
from functools import partial

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.demeaners import MapDemeaner
from pyfixest.errors import VcovTypeNotSupportedError
from pyfixest.estimation.internals.model_state import (
    EstimationOptions,
    GlmEstimationOptions,
    QuantregEstimationOptions,
)
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.plan_ import MODEL_REGISTRY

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
    assert type(pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", data=data)) is Feiv
    multi = pf.feols("sw(Y, Y2) ~ X2 + [X1 ~ Z1] | csw0(f1)", data=data)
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
        estimate("Y ~ 1 + [X1 ~ Z1]", data=pf.get_data())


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
    """Each child `Quantreg` of a quantile process carries its own quantile but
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


@pytest.mark.parametrize("fml", ["Y ~ 0 + X1", "Y ~ 1 | f1"])
def test_changing_the_data_does_not_change_a_fitted_model(fml):
    """The model matrix is a copy of the data, also if it has a single column."""
    response = np.arange(12.0)
    data = pd.DataFrame(
        {"Y": response, "X1": response**2, "f1": np.repeat([0, 1, 2], 4)}, copy=False
    )
    fit = pf.feols(fml, data=data)
    expected = fit.model_matrix.dependent
    response[:] = -1.0
    data["Y"] = -1.0
    pd.testing.assert_frame_equal(fit.model_matrix.dependent, expected)


@pytest.mark.parametrize("fixed_effects", ["", " | f1"])
def test_models_of_a_batch_share_read_only_columns(fixed_effects):
    """A change to the tables of one model reaches neither the model nor another."""
    data = pf.get_data(N=100, seed=17).dropna()
    first, second = pf.feols(f"Y ~ csw(X1, X2){fixed_effects}", data=data).to_list()
    values = [fit.model_matrix.values("independent") for fit in (first, second)]
    assert np.shares_memory(*values)
    assert not any(array.flags.writeable for array in values)

    expected = second.model_matrix.independent
    table = first.model_matrix.independent
    table["X1"] = 0.0
    table.iloc[0, 0] = 1.0
    pd.testing.assert_frame_equal(second.model_matrix.independent, expected)
    assert not first.model_matrix.independent["X1"].eq(table["X1"]).all()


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


@pytest.fixture
def contrast_data() -> pd.DataFrame:
    """Return data whose last row a model of `y` and a model of `v` both drop."""
    return pd.DataFrame(
        {
            "y": [1, 4, 3, 6, 2, 7, 5, 9, np.inf],
            "v": [1, 4, 3, 6, 2, 7, 5, 9, np.nan],
            "g": [0, 1, 0, 1, 0, 1, 0, 1, 2],
            "f": [0, 0, 0, 0, 1, 1, 1, 1, 0],
            "x": [2, 3, 1, 7, 3, 5, 4, 8, 1],
            "z": [1, 2, 0, 4, 1, 1, 3, 5, 2],
            "w": [1, 2, 1, 3, 2, 1, 2, 1, 1],
        }
    )


@pytest.mark.parametrize("fixed_effects", ["", " | f"])
@pytest.mark.filterwarnings("ignore:Dropped 1 row", "ignore:1 collinear regressor")
def test_multiple_estimation_keeps_equally_named_columns_of_other_values_apart(
    contrast_data, fixed_effects
):
    """Give a model of a batch its own column when another model's has its name.

    Both models drop the last row: `y` is infinite there and `v` is missing.
    A contrast is encoded on the rows without missing values, so only the
    model of `v` encodes it without the level of the last row. With fixed
    effects, the model of `v` must also demean its own column.
    """
    multi = pf.feols(f"sw(y, v) ~ C(g, contr.sum){fixed_effects}", data=contrast_data)
    alone = pf.feols(f"v ~ C(g, contr.sum){fixed_effects}", data=contrast_data)
    np.testing.assert_allclose(multi.to_list()[1].coef(), alone.coef(), rtol=1e-10)


@pytest.mark.filterwarnings("ignore:Dropped 1 row", "ignore:1 column of the instrument")
def test_multiple_iv_estimation_keeps_equally_named_instruments_apart(contrast_data):
    """Give an IV model its own instruments when another model's have their names.

    The contrast of `g` differs between the models as in the test above. The
    test compares the demeaned instruments because the coefficient of `x` would
    not show a mix-up: after demeaning, the other model's contrast column is a
    multiple of the right one.
    """
    formula = "{} ~ 1 + [x ~ C(g, contr.sum) + z] | f"
    multi = pf.feols(formula.format("sw(y, v)"), data=contrast_data, weights="w")
    alone = pf.feols(formula.format("v"), data=contrast_data, weights="w")
    np.testing.assert_allclose(
        multi.to_list()[1].within_data.instruments,
        alone.within_data.instruments,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "fml, expected",
    [
        pytest.param("sw(Y, Y2) ~ X1 + X2 | f1", [4], id="ols"),
        # The columns of both models, then the first stage of each model.
        pytest.param("sw(Y, Y2) ~ X2 + [X1 ~ Z1] | f1", [5, 3, 3], id="iv"),
    ],
)
def test_models_of_a_batch_demean_their_columns_in_one_call(monkeypatch, fml, expected):
    """Demean every column of the batch once, in one call before the first model."""
    demean = MapDemeaner.demean
    n_demeaned_columns: list[int] = []

    def count_columns(self, x, *args, **kwargs):
        n_demeaned_columns.append(x.shape[1])
        return demean(self, x, *args, **kwargs)

    monkeypatch.setattr(MapDemeaner, "demean", count_columns)
    data = pf.get_data(N=200, seed=17).dropna()
    pf.feols(fml, data=data, demeaner=MapDemeaner())
    assert n_demeaned_columns == expected


@pytest.mark.parametrize(
    "fml, vcov",
    [("Y ~ sw(X1, X2) | f1", "HC3"), ("Y ~ X2 + [X1 ~ Z1] | f1", {"CRV3": "f1"})],
    ids=["ols", "iv"],
)
def test_unsupported_vcov_is_rejected_before_demeaning(monkeypatch, fml, vcov):
    """Do not let the user wait for the demeaning, which can take long."""

    def fail(self, x, *args, **kwargs):
        pytest.fail("The columns were demeaned first.")

    monkeypatch.setattr(MapDemeaner, "demean", fail)
    data = pf.get_data(N=200, seed=17).dropna()
    with pytest.raises(VcovTypeNotSupportedError):
        pf.feols(fml, data=data, vcov=vcov, demeaner=MapDemeaner())


def test_public_feols_matches_legacy_behavior():
    """Sanity check: the planner doesn't change end-to-end results."""
    data = pf.get_data()
    fit = pf.feols("Y ~ X1 + X2 | f1 + f2", data)
    # If the planner regressed anything, coefficients would shift.
    assert abs(fit.coef().iloc[0] - (-0.9240461507764969)) < 1e-10


@pytest.mark.parametrize("weights", [None, "weights"])
def test_distinct_structures_with_same_display_survive(weights):
    """#1776: model identity and shared demeaned columns use parsed semantics."""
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
        pytest.param("i(f3, X2)", "i(f3, exp(X2 / 5))", id="transformed_i"),
        pytest.param("i(f3, log(X2 + 10))", "i(f3, log(X2 + 20))", id="shifted_log_i"),
        pytest.param(
            "i(f3, bin={'low': [0, 1]})", "i(f3, bin={'low': [0, 2]})", id="other_bins"
        ),
        pytest.param("i(f3, ref=0)", "i(f3, ref=1)", id="other_reference"),
        pytest.param("poly(X2, 2)", "poly(X2, 2, raw=True)", id="other_polynomial"),
    ],
)
@pytest.mark.parametrize("reverse_order", [False, True], ids=["forward", "reversed"])
def test_a_batch_distinguishes_colliding_columns(
    first_term, second_term, reverse_order
):
    """Sharing demeaned columns must not change either model's results.

    Here, "colliding" means equal encoded column names but different values,
    e.g. a literal ``X1 ** 2`` column versus the evaluated square of ``X1``.
    Each model in ``sw(...)`` must match its own separate fit in coefficients,
    standard errors, and predictions, whichever model comes first.
    """
    data = pf.get_data(N=1000, seed=7).dropna().reset_index(drop=True)
    # The literal column must differ from the calculated square.
    data["X1 ** 2"] = 3 * np.sin(data.X1)
    if reverse_order:
        first_term, second_term = second_term, first_term

    # Separate calls cannot reuse each other's demeaned columns.
    first_alone = pf.feols(f"Y ~ {first_term} | f1", data=data, fixef_rm="none")
    second_alone = pf.feols(f"Y ~ {second_term} | f1", data=data, fixef_rm="none")

    # These models share a batch because they use the same fixed effects.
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


def test_models_whose_second_stages_differ_in_order():
    """`formulars` evaluates `Y ~ X1 + f1` and `Y ~ f1 + X1` only once."""
    data = pf.get_data(N=500, seed=7).dropna()
    formulas = ["X1 + f1 + [X2 ~ Z1]", "f1 + X1 + [X2 ~ Z2]"]

    fits = pf.feols(f"Y ~ sw({', '.join(formulas)})", data=data).to_list()

    for fit, formula in zip(fits, formulas, strict=True):
        separate_fit = pf.feols(f"Y ~ {formula}", data=data)
        np.testing.assert_allclose(
            fit.coef(), separate_fit.coef()[fit.coef().index], rtol=1e-10
        )


@pytest.mark.parametrize(
    "models, second_model, weights",
    [
        pytest.param(
            "Y ~ sw(exp(X1), X2) | f1", "Y ~ X2 | f1", "exp(X1)", id="weights"
        ),
        pytest.param(
            "sw(`exp(X1)`, Y) ~ X2 | f1[exp(X1)]",
            "Y ~ X2 | f1[exp(X1)]",
            None,
            id="varying_slopes",
        ),
    ],
)
def test_models_with_other_weights_or_slopes_are_not_demeaned_together(
    models, second_model, weights
):
    """The column `exp(X1)` is named like the expression, with other values.

    Only the first model uses both, so its weights or slopes differ from those of
    the second model.
    """
    data = pf.get_data(N=1000, seed=7).dropna().reset_index(drop=True)
    data["exp(X1)"] = 2 + np.sin(data.X2)
    fit = partial(pf.feols, data=data, weights=weights, vcov="iid")

    second_fit = fit(models).to_list()[1]
    separate_fit = fit(second_model)

    np.testing.assert_allclose(second_fit.coef(), separate_fit.coef(), rtol=1e-8)
    np.testing.assert_allclose(second_fit.se(), separate_fit.se(), rtol=1e-8)
    np.testing.assert_allclose(
        second_fit.resid(), separate_fit.resid(), rtol=1e-8, atol=1e-8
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
    names = ["Y ~ add(X1, X2) | f1", "Y ~ X1 + X2 | f1"]
    multi = pf.feols("Y ~ sw({X1 + X2}, X1 + X2) | f1", data=data, fixef_rm="none")
    assert list(multi.all_fitted_models) == names
    for fit, name in zip(multi.to_list(), names, strict=True):
        assert fit.model.model_name == name
        assert multi.all_fitted_models[name] is fit
    without_regressors = pf.feols("Y ~ sw0(X1) | f1", data=data)
    assert list(without_regressors.all_fitted_models) == ["Y ~ 1 | f1", "Y ~ X1 | f1"]


@pytest.mark.parametrize(
    "estimator, fml",
    [
        (pf.feols, "Y ~ X1 - 1"),
        (pf.fepois, "Y ~ X1 - 1"),
        (pf.feglm, "Y ~ X1 - 1"),
        (pf.quantreg, "Y ~ X1 - 1"),
        (pf.feols, "Y ~ {X1 + X2}"),
        (pf.feols, "`out come` ~ `X1 + X2`"),
        (pf.feols, "Y ~ X1 - 1 + [X2 ~ Z1 - 1]"),
        (pf.feols, "Y ~ {X1 + X1 ** 2} + [X2 ~ {Z1 + Z2}] | f1"),
        # The name leaves out the `- 1` only where it does not matter.
        (pf.feols, "Y ~ X1 | f1"),
        (pf.feols, "Y ~ X1 - 1 | f1[[X2]]"),
    ],
)
def test_public_formula_roundtrip_preserves_estimation(estimator, fml):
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
    replay = estimator(fit.model.formula, data=data, **options)
    assert list(replay.coef().index) == list(fit.coef().index)
    np.testing.assert_allclose(replay.coef(), fit.coef(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(replay.se(), fit.se(), rtol=1e-10, atol=1e-10)
