from __future__ import annotations

import re
import sys
import warnings
from contextlib import nullcontext
from functools import partial

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import (
    EmptyEstimationSampleError,
    FactorEvaluationError,
    FeatureDeprecationError,
    FixedEffectEvaluationError,
    FormulaSyntaxError,
    IVIdentificationError,
    MissingModelDataError,
    NanInClusterVarError,
    PyfixestDeprecationWarning,
    UnderDeterminedIVError,
    VcovTypeNotSupportedError,
)
from pyfixest.estimation import feols, fepois
from pyfixest.estimation.post_estimation.multcomp import rwolf
from pyfixest.report.summarize import etable, summary
from pyfixest.utils.dgps import gelbach_data
from pyfixest.utils.utils import get_data, ssc
from tests._capability_fits import capability_fit


@pytest.fixture
def data():
    return pf.get_data()


def test_cluster_na():
    """Test if a nan value in a cluster variable raises an error."""
    data = get_data()
    data = data.dropna()
    data["f3"] = data["f3"].astype("int64")
    data.loc[5, "f3"] = np.nan

    with pytest.raises(NanInClusterVarError):
        feols(fml="Y ~ X1", data=data, vcov={"CRV1": "f3"})


@pytest.mark.parametrize(
    "estimator,fml,estimator_kwargs,storage,operation,match",
    [
        (feols, "Y ~ X1", {}, {"lean": True}, lambda fit, data: fit.resid(), "resid"),
        (
            fepois,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.resid(),
            "resid",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.predict(),
            "predict",
        ),
        (
            fepois,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.predict(),
            "predict",
        ),
        (
            feols,
            "Y ~ X1 | f1",
            {},
            {"store_data": False},
            lambda fit, data: fit.predict(newdata=data.head()),
            "predict",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.predict(newdata=data.head(), interval="prediction"),
            "resid",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"store_data": False},
            lambda fit, data: fit.vcov({"CRV1": "f1"}),
            "vcov",
        ),
        (
            feols,
            "Y ~ X1 | f1",
            {},
            {"store_data": False},
            lambda fit, data: fit.fixef(),
            "fixef",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"store_data": False},
            lambda fit, data: fit.wildboottest(param="X1", cluster="f1", reps=2),
            "wildboottest",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.wildboottest(param="X1", reps=2),
            "wildboottest",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"store_data": False},
            lambda fit, data: fit.ritest("X1", reps=2),
            "ritest",
        ),
        (
            feols,
            "Y ~ X1",
            {},
            {"store_data": False},
            lambda fit, data: fit.ccv(treatment="X1", cluster="f1"),
            "ccv",
        ),
        (
            feols,
            "Y ~ X1 + X2",
            {},
            {"lean": True},
            lambda fit, data: fit.decompose(decomp_var="X1", only_coef=True),
            "decompose",
        ),
        (
            feols,
            "Y ~ X1 + X2 | f1",
            {},
            {"store_data": False},
            lambda fit, data: fit.decompose(decomp_var="X1", only_coef=True),
            "decompose",
        ),
        (
            feols,
            "Y ~ X1 + X2",
            {},
            {"lean": True},
            lambda fit, data: fit.update(np.ones((1, 3)), np.ones(1)),
            "update",
        ),
        (
            feols,
            "Y ~ X1 + [X2 ~ Z1]",
            {"vcov": "hetero"},
            {"lean": True},
            lambda fit, data: fit.eff_F(),
            "eff_F",
        ),
        (
            pf.quantreg,
            "Y ~ X1",
            {},
            {"lean": True},
            lambda fit, data: fit.objective_value,
            "objective_value",
        ),
    ],
)
def test_missing_model_data_errors(
    estimator, fml, estimator_kwargs, storage, operation, match
):
    """Public operations identify state deliberately omitted after estimation."""
    data = get_data(model="Fepois") if estimator is fepois else get_data()
    fit = estimator(fml, data=data, **estimator_kwargs, **storage)
    remedy = (
        "Refit with lean=False"
        if storage.get("lean") and storage.get("store_data", True)
        else "Refit with store_data=True and lean=False"
    )
    with pytest.raises(
        MissingModelDataError,
        match=rf"`{match}` needs .*did not retain.*{remedy}",
    ):
        operation(fit, data)


def test_missing_unrelated_to_retention_remains_attribute_error():
    """The retention guard does not relabel independently corrupted model state."""
    fit = feols("Y ~ X1", data=get_data())
    del fit._data
    with pytest.raises(AttributeError, match="_data"):
        fit.vcov({"CRV1": "f1"})


def test_vcov_rejects_data():
    """`vcov(data=...)` raises instead of pairing rows by position (#1825)."""
    data = get_data().dropna()
    fit = feols("Y ~ X1 + X2", data=data)
    with pytest.raises(ValueError, match=r"`data` argument of `vcov\(\)`"):
        fit.vcov({"CRV1": "f1"}, data=data)


def test_error_hc23_fe():
    """
    Test if HC2 & HC3 inference with fixed effects regressions raises an error.

    Notes
    -----
    Currently not supported.
    """
    data = get_data().dropna()

    with pytest.raises(
        VcovTypeNotSupportedError,
        match=r"HC2 and HC3 variance estimators.*variance estimator such as HC1",
    ):
        feols(fml="Y ~ X1 | f2", data=data, vcov="HC2")

    with pytest.raises(
        VcovTypeNotSupportedError,
        match=r"HC2 and HC3 variance estimators.*variance estimator such as HC1",
    ):
        feols(fml="Y ~ X1 | f2", data=data, vcov="HC3")


@pytest.mark.parametrize("fixed_effects", ["id", "id:f1"])
def test_missing_fixed_effect_column_is_named(fixed_effects):
    """Name a missing column, also when Python has a builtin of its name."""
    data = get_data()
    message = r"uses the columns \['id'\], which are not in the data"
    with pytest.raises(FactorEvaluationError, match=message):
        feols(f"Y ~ X1 | {fixed_effects}", data=data)

    fit = feols(f"Y ~ X1 | {fixed_effects}", data=data.assign(id=data["f2"]))
    with pytest.raises(FactorEvaluationError, match=message):
        fit.predict(newdata=data)


def test_depvar_numeric():
    """Test if feols() throws an error when the dependent variable is not numeric."""
    data = get_data()
    data["Y"] = data["Y"].astype("str")
    data["Y"] = pd.Categorical(data["Y"])

    with pytest.raises(TypeError):
        feols(fml="Y ~ X1", data=data)


@pytest.mark.parametrize(
    "fml,categorical_endogenous,error_message",
    [
        (
            "poly(Y, 2) ~ X1",
            False,
            "dependent variable must be one numeric column",
        ),
        (
            "Y ~ X1 + [X2 ~ Z1]",
            True,
            "endogenous regressor must be one numeric column",
        ),
        (
            "Y ~ X1 + [poly(X1, 2) ~ Z1]",
            False,
            "endogenous regressor must be one numeric column",
        ),
    ],
)
def test_dependent_and_endogenous_model_matrix_errors(
    fml, categorical_endogenous, error_message
):
    data = get_data().dropna().copy()
    if categorical_endogenous:
        data["X2"] = pd.Categorical(data["X2"] > 0)

    with pytest.raises(TypeError, match=error_message):
        feols(fml=fml, data=data)


@pytest.mark.parametrize(
    "fml, message",
    [
        ("Y ~ center(X1) + [X1 ~ Z1]", "fully explained"),
        ("Y ~ poly(X1, 2) + [X1 ~ Z1]", "fully explained"),
        ("Y ~ I(X1 + 0) + [X1 ~ Z1]", "fully explained"),
        ("Y ~ X1 + [center(X1) ~ Z1]", "fully explained"),
        ("Y ~ X1 + [center(X1) ~ Z1] | f1", "fully explained"),
        (
            "Y ~ center(X1) + [X2 ~ X1]",
            "no explanatory power for the endogenous regressor",
        ),
    ],
)
def test_iv_rejects_invalid_transformed_specifications(fml, message):
    """Distinct transformed terms are parsed but invalid numerical models fail."""
    with pytest.raises(IVIdentificationError, match=message):
        feols(fml=fml, data=get_data().dropna())


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ X1 + [X2 ~ X1]",
        "Y ~ center(X1) + [X2 ~ center(X1)]",
        "Y ~ I(X1**2) + [X2 ~ I(X1**2)]",
        "Y ~ X1:Z1 + [X2 ~ X1:Z1]",
        "Y ~ center(X1) + [X2 ~ center(X1)] | f1",
    ],
)
def test_iv_requires_instrument_before_materialization(fml):
    """Missing formula columns must not mask the instrument specification error."""
    with pytest.raises(
        IVIdentificationError, match="contains only exogenous regressors"
    ):
        feols(fml=fml, data=pd.DataFrame({"unused": [1.0, 2.0]}))


@pytest.mark.parametrize(
    "rhs",
    [
        "X1 * [X2 ~ Z1]",
        "[X2 ~ Z1] * X1",
        "X1 * (X3 + [X2 ~ Z1])",
        "X1 : [X2 ~ Z1]",
        "(X1 + [X2 ~ Z1]) : X3 + X2",
        "[X2 ~ Z1] / X1",
        "(X1 + [X2 ~ Z1])^2",
        "(X1 + [X2 ~ Z1])**2",
    ],
)
def test_iv_rejects_implicit_endogenous_interactions(rhs):
    """IV-block algebra must not silently make an endogenous interaction exogenous."""
    with pytest.raises(FormulaSyntaxError, match=r"Add the instrument block with `\+`"):
        feols(fml=f"Y ~ {rhs}", data=pd.DataFrame({"unused": [1.0, 2.0]}))


@pytest.mark.parametrize("block", ["0", "1", "-1", "0 + 1", "1 - 1"])
@pytest.mark.parametrize("main", ["X2", "0 + X2", "X2 - 1"])
def test_iv_block_of_intercepts_has_no_instrument(main, block):
    with pytest.raises(
        UnderDeterminedIVError,
        match="Supply at least one instrument for the endogenous regressor",
    ):
        feols(f"Y ~ {main} + [X1 ~ {block}]", data=get_data())


@pytest.mark.parametrize("endogenous", ["1 + X1", "X1 + 1"])
def test_iv_endogenous_side_rejects_intercept(endogenous):
    with pytest.raises(FormulaSyntaxError, match="with one endogenous regressor"):
        feols(f"Y ~ X2 + [{endogenous} ~ Z1]", data=get_data())


def test_iv_errors():
    data = get_data()

    # under determined
    with pytest.raises(FormulaSyntaxError):
        feols(fml="Y ~ X1 + [Z1 + Z2 ~ X2]", data=data)
    with pytest.raises(UnderDeterminedIVError):
        feols(fml="Y ~ X1 + [Z1 ~ 1]", data=data)

    # instrument specified as covariate
    # with pytest.raises(InstrumentsAsCovarsError):
    #    fixest.feols('Y ~ X1 | Z1 + Z2 ~ X3 + X4')
    # underdetermined IV
    # with pytest.raises(UnderDeterminedIVError):
    #    fixest.feols('Y ~ X1 + X2 | X1 + X2 ~ X4 ')
    # with pytest.raises(UnderDeterminedIVError):
    #    fixest.feols('Y ~ X1 | Z1 + Z2 ~ X2 + X3 ')
    # CRV3 inference
    with pytest.raises(VcovTypeNotSupportedError):
        feols(fml="Y ~ 1 + [Z1 ~ X1]", vcov={"CRV3": "group_id"}, data=data)
    # wild bootstrap
    with pytest.raises(NotImplementedError):
        feols(fml="Y ~ 1 + [Z1 ~ X1]", data=data).wildboottest(param="Z1", reps=999)
    # unsupported HC vcov
    with pytest.raises(
        VcovTypeNotSupportedError,
        match=r"HC2 and HC3 variance estimators.*variance estimator such as HC1",
    ):
        feols(fml="Y  ~ 1 + [Z1 ~ X1]", vcov="HC2", data=data)
    with pytest.raises(
        VcovTypeNotSupportedError,
        match=r"HC2 and HC3 variance estimators.*variance estimator such as HC1",
    ):
        feols(fml="Y  ~ 1 + [Z1 ~ X1]", vcov="HC3", data=data)


@pytest.fixture
def iv_identification_data():
    data = pf.get_data().dropna()
    return data.assign(D=data.X1, C=data.X2, Z=data.Z1)


@pytest.mark.parametrize(
    "weights, fixed_effects",
    [
        pytest.param(None, "", id="unweighted"),
        pytest.param("weights", "", id="weighted"),
        pytest.param("weights", "f1", id="weighted-fe"),
    ],
)
@pytest.mark.parametrize(
    "case, covariates",
    [
        pytest.param("perfect-control", "C", id="perfect-control"),
        pytest.param("perfect-instrument", "C", id="perfect-instrument"),
        pytest.param("perfect-instrument", "0", id="perfect-instrument-no-controls"),
        pytest.param("irrelevant-instrument", "C", id="irrelevant-instrument"),
        pytest.param(
            "irrelevant-instrument", "0", id="irrelevant-instrument-no-controls"
        ),
        pytest.param("dropped-instrument", "C", id="dropped-instrument"),
        pytest.param("dropped-control", "C + C_small", id="dropped-control"),
    ],
)
def test_iv_identification_errors(
    iv_identification_data, weights, fixed_effects, case, covariates
):
    """IV estimation rejects perfect first stages and irrelevant instruments."""
    data = iv_identification_data
    fe_suffix = f" | {fixed_effects}" if fixed_effects else ""
    if case == "perfect-control":
        data["C"] = data.D - data.D.mean()
    elif case == "perfect-instrument":
        data["Z"] = data.D
    elif case == "dropped-instrument":
        data["Z"] *= 1e-9  # Too small to survive collinearity removal.
    else:
        # Construct D with no remaining projection onto the controls or instruments.
        data["D"] = pf.feols(
            f"D ~ C + Z{fe_suffix}", data=data, weights=weights
        ).resid()
        if case == "dropped-control":
            data["C_small"] = 1e-9 * data.D

    if case in ("perfect-control", "perfect-instrument"):
        message = "regressor 'D' is fully explained"
    else:
        message = "no explanatory power for the endogenous regressor 'D'"

    with pytest.raises(IVIdentificationError, match=message):
        pf.feols(f"Y ~ {covariates} + [D ~ Z]{fe_suffix}", data=data, weights=weights)


@pytest.mark.parametrize("weights", [None, "weights"])
@pytest.mark.parametrize(
    "control_scale, covariates, fixed_effects, expected_names",
    [
        pytest.param(1.0, "C", "", {"Intercept", "C", "D"}, id="original"),
        pytest.param(1e14, "C", "", {"Intercept", "C", "D"}, id="rescaled"),
        pytest.param(1.0, "C", "f1", {"D"}, id="all-controls-absorbed"),
        pytest.param(1.0, "C + X2", "f1", {"X2", "D"}, id="one-control-retained"),
    ],
)
def test_iv_identification_valid_designs(
    iv_identification_data,
    weights,
    control_scale,
    covariates,
    fixed_effects,
    expected_names,
):
    """Valid IV models still estimate when controls are rescaled or absorbed."""
    data = iv_identification_data
    if fixed_effects:
        data["C"] = data.f1  # The fixed effects absorb C completely.
    else:
        data["C"] *= control_scale
    fe_suffix = f" | {fixed_effects}" if fixed_effects else ""
    expected_warning = (
        pytest.warns(UserWarning, match="collinear regressors? (was|were) dropped")
        if fixed_effects
        else nullcontext()
    )
    with expected_warning:
        fit = pf.feols(
            f"Y ~ {covariates} + [D ~ Z]{fe_suffix}", data=data, weights=weights
        )

    assert set(fit.coef().index) == expected_names
    assert np.isfinite(fit.coef()).all()
    assert np.isfinite(fit.se()).all()


def test_iv_constant_instrument_without_intercept(iv_identification_data):
    """A constant instrument is accepted when the IV formula has no intercept."""
    data = iv_identification_data.assign(K=1.0)
    fit = pf.feols("Y ~ 0 + [D ~ K]", data=data)

    assert list(fit.coef().index) == ["D"]
    # The just-identified IV estimator sum(K * Y) / sum(K * D) with K = 1.
    np.testing.assert_allclose(
        fit.coef()["D"], data.Y.sum() / data.D.sum(), rtol=1e-10, atol=0
    )
    assert np.isfinite(fit.se()).all()


@pytest.mark.parametrize("estimator", [feols, fepois])
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ X1 | X2 ~ Z1",
        "Y ~ X1 | f1 | X2 ~ Z1",
        "Y ~ X1 | X2 ~ Z1 | f1",
        "Y ~ X1 | f1 + [X2 ~ Z1]",
        "Y ~ X1 | sw(f1, [X2 ~ Z1])",
    ],
)
def test_instruments_after_the_first_part_raise(estimator, fml):
    # Missing formula columns ensure validation precedes materialization.
    data = pd.DataFrame({"unused": [1.0, 2.0]})
    with pytest.raises(
        FormulaSyntaxError, match=r"`Y ~ X1 \+ \[X2 ~ Z1\] \| f1` instead of"
    ):
        estimator(fml=fml, data=data)


@pytest.mark.parametrize(
    "fml, solution",
    [
        ("Y + Y2 ~ X1", r"`sw\(y1, y2\) ~ x`"),
        ("Y ~ X1 | f1^f2", "`f1:f2` instead of"),
        ("Y ~ X1 | sw(f1, f1^f2)", "`f1:f2` instead of"),
        ("Y ~ X1 | f1 ^ f2 + f3", "`f1:f2` instead of"),
        ("Y ~ X1 | f1*f2", r"`f1 \+ f2 \+ f1:f2` instead of"),
        ("Y ~ X1 | log(f1)", "add a transformed variable to the data"),
        ("Y ~ sw (X1, X2)", r"Remove the space before `\("),
        ("Y ~ X1 | f1 | f2", r"as in `Y ~ X1 \| f1 \+ f2`"),
        ("Y ~ X1 | 0", r"Leave out `\| 0`"),
        ("Y ~ X1 | sw(0, f1)", r"write `sw0\(f1\)`"),
        ("Y ~ np.log(X2)", r"Write `log\(\.\.\.\)` without `np\.`"),
        ("Y ~ X1 +\n    np.log(X2)", r"Write `log\(\.\.\.\)` without `np\.`"),
        ("Y\n~ X1\n| f1\n| X2\n~ Z1", "Write instruments in brackets"),
        ("Y ~ np.log10(X2)", r"Write `log10\(\.\.\.\)` without `np\.`"),
        ("Y ~ np.square(X2)", r"`np\.square\(\)` is not available"),
        ("Y ~ np.linalg.norm(X2)", r"`np\.linalg\.norm\(\)` is not available"),
        ("Y ~ bs(X2)", r"`bs\(\)` is not available"),
        ("Y ~ X1:I(X1)", r"use `I\(X1\*\*2\)` for its square"),
        ("Y ~ i(f1, X2):X2", r"use `I\(X2\*\*2\)` for its square"),
        ("Y ~ (X1 + I(X1))^2", r"use `I\(X1\*\*2\)` for its square"),
        ("Y ~ C(f1, contr.sum)", r"`C\(f1, ref=\.\.\.\)` to choose the reference"),
        ("Y ~ C(f1, Treatment(1))", r"`C\(f1, ref=\.\.\.\)` to choose the reference"),
        ("Y ~ C(f1, levels=[3, 2, 1])", "make the column a pandas `Categorical`"),
        ("Y ~ i(f1, X1, ref=a)", r"quoted text, as in `i\(f1, X1, ref='a'\)`"),
        ("Y ~ I(X1 > 0)", "a column that keeps missing values"),
        ("Y ~ X1 % 2", "This operator is not available"),
        ("Y ~ my.x", "column name with a dot in backticks: `` `my.x` ``"),
        ("Y ~ my.old.x", "column name with a dot in backticks: `` `my.old.x` ``"),
        ("Y ~ log (X2)", r"Remove the space before `\(`"),
        ("Y ~ X2 * [X2 ~ Z1]", r"Add the instrument block with `\+`"),
        ("Y ~ X1 * X2 + [X2 ~ Z1]", r"writing `X2 \+ X1:X2` instead of `X1\*X2`"),
        ("Y ~ X1 + [X2 ~ Z1] + [X1 ~ Z2]", "must have a single block"),
        ("Y ~ X1 + [X2 ~ Z1 | f1]", r"as in `Y ~ X1 \+ \[X2 ~ Z1\] \| f1`"),
        ("Y ~ X1 + [X2 ~ Z1 | f1] | f2", "Write fixed effects after the regressors"),
        ("Y ~ X1 + [X2 ~ Z1 + [Y2 ~ Z2]]", "do not nest blocks"),
        ("Y ~ [X2 + [nope ~ nada] ~ Z1]", "do not nest blocks"),
        ("Y + [nope ~ nada] ~ [X2 ~ Z1]", "Write it among the regressors"),
        ("Y + [X2 ~ Z1] ~ X2 + Z1", "Write it among the regressors"),
        ("Y ~ X1 + sw([X2 ~ Z1], Z2)", "Fit the IV and non-IV models in separate"),
    ],
)
def test_rejected_formulas_name_a_solution(fml, solution):
    with pytest.raises(FormulaSyntaxError, match=solution):
        feols(fml, data=get_data())


@pytest.mark.parametrize("formula", ["Y ~ X1:I(X1) | f1", "Y ~ X1 + | f1"])
def test_one_part_of_fixed_effects_gives_no_hint_about_them(formula):
    with pytest.raises(FormulaSyntaxError) as error:
        feols(formula, data=get_data())
    assert "fixed effects" not in str(error.value)


def test_a_number_is_not_taken_for_a_column_with_a_dot():
    with pytest.raises(FormulaSyntaxError) as error:
        feols("Y ~ X1 + 1.5", data=get_data())
    assert "backticks" not in str(error.value)


def test_column_of_mixed_types_is_named():
    data = get_data()
    data["f1"] = data["f1"].astype(str).astype(object)
    data.loc[0, "f1"] = True
    with pytest.raises(
        FactorEvaluationError,
        match=r"column `f1` with dtype object.*astype\('string'\)",
    ):
        feols("Y ~ X1 | f1", data)


@pytest.mark.skip("Not yet implemented.")
def test_poisson_devpar_count():
    """Check that the dependent variable is a count variable."""
    data = get_data()
    # under determined
    with pytest.raises(AssertionError):
        fepois(fml="Y ~ X1 | X4", data=data)


def test_feols_errors():
    data = pf.get_data()

    with pytest.raises(TypeError):
        pf.feols(fml=1, data=data)

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=1)

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=data, vcov=1)

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=data, fixef_rm=1)

    with pytest.raises(ValueError):
        pf.feols(fml="Y ~ X1", data=data, fixef_rm="f1")

    # fixest's fixef.rm = "perfect" is rejected; GLMs drop separated observations
    # through separation_check instead.
    with pytest.raises(
        ValueError, match="fixef_rm must be either 'none' or 'singleton'"
    ):
        pf.feols(fml="Y ~ X1", data=data, fixef_rm="perfect")

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=data, collin_tol=2)

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=data, collin_tol="2")

    with pytest.raises(ValueError):
        pf.feols(fml="Y ~ X1", data=data, collin_tol=-1.0)

    with pytest.raises(TypeError):
        pf.feols(fml="Y ~ X1", data=data, lean=1)

    with pytest.raises(ValueError):
        pf.feols(fml="Y ~ X1", data=data, weights_type="qweights", weights="weights")


def test_poisson_errors():
    data = pf.get_data(model="Fepois")
    # iv not supported
    with pytest.raises(NotImplementedError):
        pf.fepois("Y ~ 1 + [X1 ~ Z1]", data=data)


def test_poisson_offset_errors():
    data = pf.get_data(model="Fepois").dropna()

    # offset expression references a variable not present in the data
    with pytest.raises(FactorEvaluationError, match="does_not_exist"):
        pf.fepois("Y ~ X1", data=data, offset="does_not_exist")

    # offset expression is not numeric
    data_str = data.copy()
    data_str["offset_str"] = "a"
    with pytest.raises(TypeError, match="offset must be one numeric column"):
        pf.fepois("Y ~ X1", data=data_str, offset="offset_str")

    # offset expression must evaluate to one column
    for offset, solution in [
        ("X1 + X2", r"write a sum as `I\(x1 \+ x2\)`"),
        # Not the column `X1`
        ("X1 - X2", "must be one numeric expression"),
        ("I(1)", "must be one numeric expression"),
        ("my offset", "in backticks"),
        ("np.log(X1)", r"Write `log\(...\)` without `np.`"),
    ]:
        with pytest.raises(FormulaSyntaxError, match=solution):
            pf.fepois("Y ~ X1", data=data, offset=offset)

    # predict(newdata=...) with offset variable missing in newdata
    data = data.copy()
    data["off"] = np.log(np.random.default_rng(0).uniform(0.5, 3.0, len(data)))
    mod = pf.fepois("Y ~ X1", data=data, offset="off")
    with pytest.raises(FactorEvaluationError, match="off"):
        mod.predict(newdata=data.drop(columns=["off"]))

    # predict(newdata=...) with NaN in the offset variable
    nd_nan = data.copy()
    nd_nan.loc[nd_nan.index[0], "off"] = np.nan
    with pytest.raises(ValueError, match="evaluates to missing values"):
        mod.predict(newdata=nd_nan)


def test_all_variables_multicollinear():
    data = get_data()
    with pytest.raises(
        ValueError,
        match=r"All regressors of .* are collinear with its fixed effects: \['f1'\]",
    ):
        feols("Y ~ f1 | f1", data=data)


def test_no_regressor_left_without_fixed_effects():
    data = get_data().assign(constant="only")
    with pytest.raises(ValueError, match="All regressors") as error:
        feols("Y ~ C(constant)", data=data, drop_intercept=True)
    assert "fixed effects" not in str(error.value)


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("empty", "0 input rows"),
        ("missing", "missing values=4"),
        ("zero_weight", "zero weights=4"),
        ("singleton", "singleton fixed-effect levels=4"),
        ("separation", "separation=4"),
    ],
)
def test_empty_estimation_sample_reports_filtering(stage, message):
    data = pd.DataFrame(
        {
            "y": [2.0, 1.0, 3.0, 2.0],
            "x": [1.0, 2.0, 3.0, 1.0],
            "g": [1, 2, 3, 4],
            "w": 1.0,
        }
    )
    estimator, formula, kwargs = pf.feols, "y ~ x", {}
    if stage == "empty":
        data = data.iloc[:0]
    elif stage == "missing":
        data["y"] = np.nan
    elif stage == "zero_weight":
        data["w"] = 0.0
        kwargs["weights"] = "w"
    elif stage == "singleton":
        formula = "y ~ x | g"
    else:
        data["y"] = 0.0
        data["g"] = [1, 1, 2, 2]
        formula, estimator = "y ~ x | g", pf.fepois

    with pytest.raises(ValueError, match=f"No observations.*{message}"):
        estimator(formula, data=data, **kwargs)


def test_fetch_model_reports_index_bounds():
    fit = pf.feols("Y ~ sw(X1, X2)", data=pf.get_data(N=100))
    for invalid in [-3, 2]:
        with pytest.raises(IndexError, match=r"outside the bounds.*from -2 to 1"):
            fit.fetch_model(invalid)


def test_wls_errors():
    data = get_data()

    with pytest.raises(
        FactorEvaluationError, match=r"\['weights2'\].* not in the data"
    ):
        feols(fml="Y ~ X1", data=data, weights="weights2")

    with pytest.raises(ValueError):
        feols("Y ~ X1", data=data, weights=[1, 2])

    data.loc[0, "weights"] = np.nan
    with pytest.raises(NotImplementedError):
        feols("Y ~ X1", data=data, weights="weights").wildboottest(
            cluster="f1", param="X1", reps=999, seed=12
        )

    # test for ValueError when weights are not positive
    data.loc[10, "weights"] = -1
    with pytest.raises(ValueError):
        feols("Y ~ X1", data=data, weights="weights", vcov="iid")

    # numbers stored as text are not converted
    data["weights"] = data["weights"].astype("str")
    with pytest.raises(TypeError, match="weights must be one numeric column"):
        feols("Y ~ X1", data=data, weights="weights", vcov="iid")

    data = get_data()
    with pytest.raises(NotImplementedError):
        feols("Y ~ X1", data=data, weights="weights", vcov="iid").wildboottest(reps=999)


def test_multcomp_errors():
    data = get_data().dropna()

    # param not in model
    fit1 = feols("sw(Y, Y2) ~ X1 | f1", data=data)
    with pytest.raises(ValueError):
        rwolf(fit1.to_list(), param="X2", reps=999, seed=92)


def test_multcomp_sampling_errors():
    data = get_data().dropna()
    # Sampling method not supported in "rwolf"
    fit1 = feols("sw(Y, Y2) ~ X1 | f1", data=data)
    with pytest.raises(ValueError):
        rwolf(fit1.to_list(), param="X1", reps=999, seed=92, sampling_method="abc")


def test_rwolf_error():
    rng = np.random.default_rng(123)

    data = get_data()
    data["f1"] = rng.choice(range(5), len(data), True)
    fit = feols("sw(Y, Y2) ~ X1 | f1", data=data, vcov={"CRV1": "f1"})

    # test for full enumeration warning
    with pytest.warns(UserWarning):
        pf.rwolf(fit.to_list(), "X1", reps=9999, seed=123)


@pytest.mark.parametrize(
    ("multcomp", "pval_row"),
    [(pf.rwolf, "RW Pr(>|t|)"), (pf.wyoung, "WY Pr(>|t|)")],
)
def test_multcomp_ri_does_not_enumerate(multcomp, pval_row):
    data = get_data().dropna()
    data["g"] = data["f1"] % 4
    fit1 = feols("Y ~ X1", data=data, vcov={"CRV1": "g"})
    fit2 = feols("Y ~ X1 + X2", data=data, vcov={"CRV1": "g"})

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="(?s).*full_enumeration")
        res = multcomp([fit1, fit2], "X1", reps=100, seed=1, sampling_method="ri")

    assert len(fit1.ritest_statistics.statistics) == 100
    assert len(fit2.ritest_statistics.statistics) == 100
    pvals = res.loc[pval_row].to_numpy(dtype=float)
    assert pvals.shape == (2,)
    assert np.all((pvals >= 0) & (pvals <= 1))


def test_predict_fe_dtype_mismatch():
    """Prediction requires the fitted FE dtype; unseen labels still warn."""
    data = get_data()
    fit = feols("Y ~ X1 | f1", data=data)

    # Equal numeric labels still require the fitted dtype.
    newdata = data.dropna(subset=["f1"]).iloc[0:100].copy()
    newdata["f1"] = newdata["f1"].astype(int)
    with pytest.raises(
        FixedEffectEvaluationError, match=r"`f1` has dtype .* fitted on dtype"
    ):
        fit.predict(newdata=newdata)

    # Explicit string dtype is also a mismatch.
    newdata_str = data.dropna(subset=["f1"]).iloc[0:100].copy()
    newdata_str["f1"] = newdata_str["f1"].astype("string")
    with pytest.raises(
        FixedEffectEvaluationError,
        match=r"`f1` has dtype .* fitted on dtype",
    ):
        fit.predict(newdata=newdata_str)

    # no matching FE level at all: warning + all-NaN predictions
    newdata_shift = data.dropna(subset=["f1"]).iloc[0:100].copy()
    newdata_shift["f1"] = newdata_shift["f1"] + 1000
    with pytest.warns(
        UserWarning,
        match=f"{newdata_shift['f1'].dropna().nunique()} unseen level",
    ):
        pred_shift = fit.predict(newdata=newdata_shift)
    assert np.all(np.isnan(pred_shift))


def test_wildboottest_errors():
    data = get_data()
    fit = feols("Y ~ X1", data=data)
    with pytest.raises(ValueError):
        fit.wildboottest(param="X2", reps=999, seed=213)
    with pytest.raises(
        ValueError,
        match="cluster='absent' is absent from the model's estimation sample",
    ):
        fit.wildboottest(param="X1", cluster="absent", reps=2)


def test_summary_errors():
    "Test for appropriate errors when providing objects of type FixestMulti."
    data = get_data()
    fit1 = feols("sw(Y, Y2) ~ X1 | f1", data=data)
    fit2 = feols("Y ~ X1 + X2 | f1", data=data)

    with pytest.raises(TypeError):
        etable([fit1, fit2])
    with pytest.raises(TypeError):
        summary([fit1, fit2])


def test_errors_etable():
    data = get_data()
    fit1 = feols("Y ~ X1", data=data)
    fit2 = feols("Y ~ X1 + X2 | f1", data=data)

    with pytest.raises(ValueError):
        etable([fit1, fit2], signif_code=[0.01, 0.05])

    with pytest.raises(ValueError):
        etable([fit1, fit2], signif_code=[0.2, 0.05, 0.1])

    with pytest.raises(ValueError):
        etable([fit1, fit2], signif_code=[0.1, 0.5, 1.5])

    # maketables raises AssertionError before 0.2.0 and ValueError from 0.2.0.
    with pytest.raises((AssertionError, ValueError)):
        etable(
            models=[fit1, fit2],
            custom_stats={
                "conf_int_lb": [
                    fit2.coeftable.conf_int[0]
                ],  # length of customized statistics not equal to the number of models
                "conf_int_ub": [fit2.coeftable.conf_int[1]],
            },
            coef_fmt="b se\n[conf_int_lb, conf_int_ub]",
        )

    with pytest.raises((AssertionError, ValueError)):
        etable(
            models=[fit1, fit2],
            custom_stats={
                "conf_int_lb": [
                    [0.1, 0.1, 0.1],
                    fit2.coeftable.conf_int[0],
                ],  # length of customized statistics not equal to length of model
                "conf_int_ub": [fit1.coeftable.conf_int[1], fit2.coeftable.conf_int[1]],
            },
            coef_fmt="b [conf_int_lb, conf_int_ub]",
        )

    with pytest.raises(ValueError):
        etable(
            models=[fit1, fit2],
            custom_stats={
                "b": [
                    fit2.coeftable.conf_int[0],
                    fit2.coeftable.conf_int[0],
                ],  # preserved keyword cannot be used as a custom statistic
            },
            coef_fmt="b [se]",
        )


def test_errors_ccv():
    data = get_data().dropna()
    data["D"] = np.random.choice([0, 1], size=len(data))

    # error when D is not binary
    fit = feols("Y ~ X1", data=data, vcov={"CRV1": "f1"})
    with pytest.raises(ValueError, match="must be binary with values 0 and 1"):
        fit.ccv(treatment="X1", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # error when fixed effects in estimation
    fit = feols("Y ~ D | f1", data=data)
    with pytest.raises(NotImplementedError, match=r"not supported.*fixed effects"):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # weighted CCV needs a separately defined estimating equation
    data["observation_weight"] = np.linspace(0.5, 2.0, len(data))
    fit = feols("Y ~ D", data=data, weights="observation_weight")
    with pytest.raises(NotImplementedError, match=r"not supported.*weights"):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # error when treatment not found
    fit = feols("Y ~ D", data=data)
    with pytest.raises(ValueError):
        fit.ccv(treatment="X2", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # error when no cluster variable found
    fit = feols("Y ~ D", data=data)
    with pytest.raises(ValueError):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # error when cluster variable not in data.frame
    with pytest.raises(
        ValueError, match="cluster='e8' is absent from the model's estimation sample"
    ):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929, cluster="e8")

    # error when two-way clustering
    fit = feols("Y ~ D", data=data, vcov={"CRV1": "f1+f2"})
    with pytest.raises(ValueError):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # error when ccv is attempted on fepois
    pois_data = get_data(model="Fepois").dropna()
    pois_data["D"] = np.random.choice([0, 1], size=len(pois_data))
    fit = fepois("Y ~ D", data=pois_data)
    with pytest.raises(NotImplementedError, match=r"not supported for 'fepois' fits"):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)

    # same for IV
    fit = feols("Y ~ 1 + [D ~ Z1]", data=data)
    with pytest.raises(
        NotImplementedError, match=r"not supported for 'feols' fits with instruments"
    ):
        fit.ccv(treatment="D", pk=0.05, qk=0.5, n_splits=10, seed=929)


def _clustered_fit(data):
    data = data.dropna().copy()
    data["cluster"] = data["f1"] % 3
    return feols("Y ~ X1", data=data, vcov={"CRV1": "cluster"})


def _binary_treatment_fit(data):
    data = data.dropna().copy()
    data["D"] = np.random.default_rng(929).integers(0, 2, len(data)).astype(float)
    return feols("Y ~ D", data=data)


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        ({"treatment": 1}, TypeError, "treatment must be a string"),
        ({"cluster": 1}, TypeError, "cluster must be a string or None"),
        ({"seed": 1.5}, TypeError, "seed must be an integer or None"),
        ({"n_splits": 2.0}, TypeError, "n_splits must be an integer"),
        ({"n_splits": 0}, ValueError, "n_splits must be a positive integer"),
        ({"pk": "a"}, TypeError, "pk must be a number"),
        ({"pk": 1.5}, ValueError, "pk must be between 0 and 1"),
        ({"qk": -0.1}, ValueError, "qk must be between 0 and 1"),
    ],
)
def test_ccv_argument_validation(data, kwargs, error, match):
    fit = _binary_treatment_fit(data)
    with pytest.raises(error, match=match):
        fit.ccv(**{"treatment": "D", "cluster": "f1", "seed": 1, **kwargs})


def test_weighted_update_is_explicitly_unsupported():
    data = get_data().dropna(subset=["Y", "X1", "weights"])
    fit = feols("Y ~ X1", data=data, weights="weights")

    with pytest.raises(NotImplementedError, match=r"update.*not supported.*weights"):
        fit.update(X_new=np.ones((1, 2)), y_new=np.ones(1))


def _call_predict(fit):
    return fit.predict()


def _call_fixef(fit):
    return fit.fixef()


def _call_ritest(fit):
    resampvar = "X1" if "X1" in fit._coefnames else fit._coefnames[-1]
    return fit.ritest(resampvar=resampvar, reps=2)


def _call_update(fit):
    return fit.update(X_new=np.ones((1, fit._k)), y_new=np.ones(1))


def _call_decompose(fit):
    return fit.decompose(decomp_var=fit._coefnames[-1], reps=2)


_NO_FE = {"fixed_effects": False}


@pytest.mark.parametrize(
    "model,operation,capability,fit_kwargs",
    [
        ("feols-iv", _call_predict, "prediction", {}),
        ("feols-iv", _call_predict, "prediction", {"lean": True}),
        ("feols-iv", _call_fixef, "fixed_effect_recovery", {}),
        ("feols-iv", _call_fixef, "fixed_effect_recovery", {"store_data": False}),
        ("feols-iv", _call_ritest, "randomization_inference", {}),
        ("feols-iv", _call_update, "sherman_morrison_update", _NO_FE),
        ("feglm-gaussian", _call_ritest, "randomization_inference", {}),
        ("feglm-logit", _call_ritest, "randomization_inference", {}),
        ("feglm-probit", _call_ritest, "randomization_inference", {}),
        ("quantreg", _call_ritest, "randomization_inference", {}),
        ("did2s", _call_predict, "prediction", {}),
        ("did2s", _call_ritest, "randomization_inference", {}),
        ("twfe", _call_ritest, "randomization_inference", {}),
        ("saturated", _call_ritest, "randomization_inference", {}),
        ("fepois", _call_update, "sherman_morrison_update", _NO_FE),
        ("feglm-logit", _call_update, "sherman_morrison_update", _NO_FE),
        ("quantreg", _call_update, "sherman_morrison_update", {}),
        ("did2s", _call_update, "sherman_morrison_update", {}),
        ("did2s", _call_decompose, "decomposition", {}),
    ],
)
def test_capability_rejections(model, operation, capability, fit_kwargs):
    """Disabled capabilities reject the method before it reads estimation state."""
    fit = capability_fit(model, **fit_kwargs)
    assert getattr(fit.capabilities, capability) is False
    with pytest.raises(
        NotImplementedError, match=rf"fit\.capabilities\.{capability} is False"
    ):
        operation(fit)


@pytest.mark.parametrize(
    "model,estimator",
    [
        ("feols-iv", "'feols' fits with instruments"),
        ("did2s", "'did2s' fits"),
    ],
)
def test_capability_rejection_names_estimator(model, estimator):
    fit = capability_fit(model)
    with pytest.raises(
        NotImplementedError, match=rf"^predict\(\) is not supported for {estimator}:"
    ):
        fit.predict()


def test_coef_update_inplace_is_explicitly_unsupported():
    rng = np.random.default_rng(1234)
    data = get_data().dropna(subset=["Y", "X1", "X2"])
    data_subsample = data.sample(frac=0.3, random_state=1234)
    m = feols("Y ~ X1 + X2", data=data_subsample)
    original_coef = m.coef().copy()
    new_points_id = rng.choice(
        data.index.difference(data_subsample.index), 5, replace=False
    )
    X_new, y_new = (
        np.c_[
            data.loc[new_points_id][
                ["X1", "X2"]
            ].values  # only pass columns; let `update` add the intercept
        ],
        data.loc[new_points_id]["Y"].values,
    )
    with pytest.raises(NotImplementedError, match=r"inplace=True.*not supported"):
        m.update(X_new, y_new, inplace=True)

    pd.testing.assert_series_equal(m.coef(), original_coef)


def test_errors_confint():
    data = get_data()
    fit = feols("Y ~ X1", data=data)
    with pytest.raises(ValueError):
        fit.confint(alpha=0.5, keep=["abababa"])


def test_i_error():
    data = get_data()
    data["f2"] = pd.Categorical(data["f2"])

    with pytest.raises(FactorEvaluationError):
        # Incorrectly specified reference (a instead of 'a')
        feols("Y ~ i(f1, X1, ref=a)", data)

    with pytest.raises(ValueError):
        # Reference level not in data
        feols("Y ~ i(f1, X1, ref='a')", data)


@pytest.mark.parametrize(
    "fml,match",
    [
        # Mistyped level, alone or next to a valid one.
        ("Y ~ i(f_str, bin={'ax': 'a12'})", r"No match was found for \['a12'\]"),
        (
            "Y ~ i(f_str, bin={'ax': ['a1', 'a12', 'a99']})",
            r"No match was found for \['a12', 'a99'\]",
        ),
        # String levels do not match a numeric variable.
        ("Y ~ i(f1, bin={'pre': ['-5', '-4']})", r"No match was found for \['-5', "),
        # The same level in two bins.
        (
            "Y ~ i(f_str, bin={'ax': ['a1', 'a2'], 'ay': 'a1'})",
            r"assigns the values \['a1'\] of the variable `f_str` to more than one",
        ),
        # Empty mappings and empty bins.
        ("Y ~ i(f_str, bin={})", r"for the variable `f_str` is empty"),
        (
            "Y ~ i(f_str, bin={'ax': []})",
            r"assigns no values of the variable `f_str` to the bin 'ax'",
        ),
        # Mistyped level of the second variable.
        (
            "Y ~ i(f1, f_str, bin2={'ax': 'a12'})",
            r"do not occur in the variable `f_str`. No match was found for \['a12'\]",
        ),
        # A numeric second variable gives slopes; factor options need C().
        ("Y ~ i(f_str, f1, ref2=1)", r"`f1` is numeric.*`i\(f_str, C\(f1\), ref2"),
        ("Y ~ i(f_str, X1, bin2={'lo': [1]})", r"`X1` is numeric.*C\(X1\)"),
    ],
)
def test_i_bin_invalid_values(fml, match):
    """Invalid i() bins and references raise instead of fitting another model."""
    data = get_data()
    data["f_str"] = np.random.default_rng(1).choice(["a1", "a2", "a3"], len(data))
    with pytest.raises(ValueError, match=match):
        feols(fml, data)


def test_plot_error():
    df = get_data()
    fit = feols("Y ~ X1", data=df)
    with pytest.raises(
        ValueError,
        match=r"plot_backend must be either 'lets_plot' or 'matplotlib'; got 'plotnine'\.",
    ):
        fit.coefplot(plot_backend="plotnine")

    fit_multi = feols("sw(Y, Y2) ~ i(f1)", data=df)
    with pytest.raises(ValueError):
        fit_multi.coefplot(joint=True)

    with pytest.raises(ValueError):
        fit_multi.iplot(joint="both")


def test_ritest_error(data):
    fit = pf.feols("Y ~ X1", data=data)

    with pytest.raises(
        ValueError, match=r"resampvar='X2' is absent from the fitted coefficients"
    ):
        fit.ritest(resampvar="X2", reps=1000)

    with pytest.raises(ValueError, match=r"resampvar='no\.col' is absent"):
        fit.ritest(resampvar="no.col", reps=1000)

    fit_terms = pf.feols("Y ~ X2:Z2 + log(f1 + 1) + C(f2)", data=data)
    for name in ["X2:Z2", "Intercept", fit_terms.coef().index[-1]]:
        with pytest.raises(ValueError, match="is not a single column of the data"):
            fit_terms.ritest(resampvar=name, reps=10)
        with pytest.raises(ValueError, match="is not a single column of the data"):
            fit_terms.ccv(treatment=name, cluster="f1")

    with pytest.raises(
        ValueError, match="cluster='CLUST' is absent from the model's estimation sample"
    ):
        fit.ritest(resampvar="X1", reps=1000, cluster="CLUST")

    with pytest.raises(
        ValueError, match=r"type must be 'randomization-t' or 'randomization-c'"
    ):
        fit.ritest(resampvar="X1", reps=1000, type="a")

    with pytest.raises(TypeError, match="reps must be an integer"):
        fit.ritest(resampvar="X1", reps=100.4)

    with pytest.raises(ValueError, match="reps must be a positive integer"):
        fit.ritest(resampvar="X1", reps=0)

    with pytest.raises(ValueError):
        fit.ritest(resampvar="X1", cluster="f1", reps=100)

    fit_clustered = pf.feols("Y ~ X1", data=data.dropna())
    with pytest.raises(ValueError, match="`X1` varies within clusters of `f1`"):
        fit_clustered.ritest(resampvar="X1", cluster="f1", reps=100)

    fit_iv = pf.feols("Y ~ 1 + [X1 ~ Z1]", data=data)
    with pytest.raises(NotImplementedError, match=r"randomization_inference is False"):
        fit_iv.ritest(resampvar="X1", reps=100)

    fit_wls = pf.feols("Y ~ X1", data=data, weights="weights", store_data=False)
    with pytest.raises(
        NotImplementedError, match=r"ritest\(\) does not support observation weights"
    ):
        fit_wls.ritest(resampvar="X1", reps=100)

    with pytest.raises(ValueError):
        "Incorrect plot backend."
        fit.ritest(resampvar="X1", reps=100, store_ritest_statistics=True)
        fit.plot_ritest(plot_backend="a")

    with pytest.raises(ValueError):
        "No test_statistics found in the model."
        fit = pf.feols("Y ~ X1", data=data)
        fit.ritest(resampvar="X1", reps=100)
        fit.plot_ritest()


def test_optional_dependency_fallbacks(data, monkeypatch):
    """Missing optional plotting and bootstrap packages warn or raise, not print."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    fit = pf.feols("Y ~ X1", data=data.dropna())

    monkeypatch.setitem(sys.modules, "lets_plot", None)
    fit.ritest(resampvar="X1", reps=20, store_ritest_statistics=True)
    with pytest.warns(UserWarning, match="lets-plot is not installed") as record:
        fit.plot_ritest()
    assert record[0].filename == __file__

    monkeypatch.setitem(sys.modules, "wildboottest.wildboottest", None)
    with pytest.raises(ImportError, match="pip install wildboottest"):
        fit.wildboottest(param="X1", reps=999, seed=1)


@pytest.mark.parametrize(
    "trigger,category,match",
    [
        (
            lambda d: feols("Y ~ X1 + X2", data=d).wald_test(
                R=np.array([[1, -1, 0]]), q=np.array([0.0])
            ),
            UserWarning,
            "Distribution changed to chi2",
        ),
        (
            lambda d: _clustered_fit(d).wildboottest(param="X1", reps=999, seed=1),
            UserWarning,
            "setting full_enumeration to True",
        ),
        (
            lambda d: rwolf([_clustered_fit(d)], param="X1", reps=999, seed=1),
            UserWarning,
            "setting full_enumeration to True",
        ),
        (
            lambda d: feols("Y ~ X1 + I(2 * X1)", data=d),
            UserWarning,
            "collinear regressors? (was|were) dropped",
        ),
        (
            lambda d: fepois("Y ~ X1 + I(2 * X1)", data=get_data(model="Fepois")),
            UserWarning,
            "collinear regressors? (was|were) dropped",
        ),
        (
            lambda d: fepois(
                "Y ~ X | f",
                data=pd.DataFrame(
                    {
                        "Y": [0, 0, 0, 1, 2, 3, 0, 4, 1, 2],
                        "X": [1, 2, 3, 4, 5, 6, 7, 8, 3, 1],
                        "f": [0, 0, 0, 1, 1, 1, 2, 2, 2, 1],
                    }
                ),
            ),
            UserWarning,
            "rows? because of separation",
        ),
        (
            lambda d: pf.quantreg("Y ~ X1", data=d.dropna(), quantile=0.5),
            FutureWarning,
            "Quantile Regression implementation is experimental",
        ),
        (
            lambda d: feols("Y ~ csw(X1, X2)", data=d).FixestFormulaDict,
            PyfixestDeprecationWarning,
            "`FixestFormulaDict` is deprecated",
        ),
        (
            lambda d: feols("Y ~ X1 + X2", data=d.dropna()).decompose(
                param="X1", only_coef=True
            ),
            PyfixestDeprecationWarning,
            "The 'param' argument is deprecated",
        ),
        (
            lambda d: feols("Y ~ 1 | f1", data=d.dropna()).tidy(),
            UserWarning,
            "Empty variance-covariance matrix detected",
        ),
        (
            lambda d: pf.coefplot(
                [feols("Y ~ X1", data=d)],
                labels={"not_a_coef": "label"},
                plot_backend="matplotlib",
            ),
            UserWarning,
            "The `labels` key 'not_a_coef' is not part of the name of a plotted",
        ),
        (
            lambda d: pf.coefplot(
                [feols("Y ~ X1", data=d)],
                rename_models={"not_a_model": "label"},
                plot_backend="matplotlib",
            ),
            UserWarning,
            "model names specified in rename_models are not found",
        ),
    ],
)
def test_warnings_category_and_call_site(data, trigger, category, match):
    """Warnings carry an explicit category and name the caller's line."""
    with pytest.warns(category, match=match) as record:
        trigger(data)
    matched = [
        w
        for w in record
        if issubclass(w.category, category) and re.search(match, str(w.message))
    ]
    assert matched
    assert {w.filename for w in matched} == {__file__}


@pytest.mark.parametrize("estimator", ["feglm", "quantreg"])
def test_wildboottest_rejects_non_ols_working_domains(estimator):
    """Wild bootstrap must reject estimator-specific non-OLS array domains."""
    data = pd.DataFrame(
        {
            "y": [0, 1, 0, 1, 1, 0, 1, 0],
            "x": np.linspace(-1.0, 1.0, 8),
        }
    )
    if estimator == "feglm":
        fit = pf.feglm("y ~ x", data=data, family="logit")
    else:
        with pytest.warns(FutureWarning, match="experimental"):
            fit = pf.quantreg("y ~ x", data=data, maxiter=100)

    with pytest.raises(NotImplementedError, match=r"only supported for unweighted OLS"):
        fit.wildboottest(param="x", reps=1)


def test_wald_test_invalid_distribution():
    data = pd.read_csv("pyfixest/did/data/df_het.csv")
    data = data.iloc[1:3000]

    fml = "dep_var ~ treat"
    fit = feols(fml, data, vcov={"CRV1": "year"}, ssc=ssc(k_adj=False))

    with pytest.raises(ValueError):
        fit.wald_test(R=np.array([[1, -1]]), distribution="abc")


def test_wald_test_R_q_column_consistency():
    data = pd.read_csv("pyfixest/did/data/df_het.csv")
    data = data.iloc[1:3000]
    fml = "dep_var ~ treat"
    fit = feols(fml, data, vcov={"CRV1": "year"}, ssc=ssc(k_adj=False))

    # Test with R.size[1] == number of coefficients
    with pytest.raises(ValueError):
        fit.wald_test(R=np.array([[1, 0, 0]]))

    # Test with q type
    with pytest.raises(ValueError):
        fit.wald_test(R=np.array([[1, 0]]), q="invalid type q")

    with pytest.raises(ValueError, match="q must be a numeric scalar or array"):
        fit.wald_test(R=np.eye(2), q="0")

    # Test with q being a one-dimensional array or a scalar.
    with pytest.raises(ValueError):
        fit.wald_test(R=np.array([[1, 0], [0, 1]]), q=np.array([[0, 1]]))

    # q must have the same number of rows as R
    with pytest.raises(ValueError):
        fit.wald_test(
            R=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), q=np.array([[0, 1]])
        )


def test_wald_test_rejects_rank_deficient_restrictions():
    data = pf.get_data()
    fit = feols("Y ~ X1 + X2", data)

    with pytest.raises(ValueError, match="full row rank"):
        fit.wald_test(R=np.array([[0, 1, 0], [0, 2, 0]]))


def setup_feiv_instance():
    # Setup necessary data for Feiv

    data = pf.get_data()
    return pf.feols("Y ~ 1 + [X1 ~ Z1]", data=data)


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("IV_Diag", {}),
        ("IV_Diag", {"statistics": ["effective_f"]}),
        ("IV_weakness_test", {"iv_diag_statistics": ["f_stat"]}),
    ],
)
def test_removed_iv_diagnostic_methods_name_the_replacement(method, kwargs):
    fit = setup_feiv_instance()

    with pytest.raises(FeatureDeprecationError, match=r"first_stage\.diagnostics"):
        getattr(fit, method)(**kwargs)


@pytest.mark.parametrize(
    ("fixef_rm", "error", "message"),
    [
        (1, TypeError, "fixef_rm must be a string; got 1."),
        ("f1", ValueError, "fixef_rm must be either 'none' or 'singleton'; got 'f1'."),
    ],
)
def test_feglm_rejects_invalid_fixef_rm(fixef_rm, error, message):
    data = pf.get_data(model="Fepois")
    with pytest.raises(error, match=re.escape(message)):
        pf.feglm("Y ~ X1 | f1", data=data, family="poisson", fixef_rm=fixef_rm)


@pytest.mark.parametrize(
    ("function", "argument", "value"),
    [
        ("quantreg", "separation_check", ["fe"]),
    ],
)
def test_argument_without_effect_is_deprecated(function, argument, value):
    with pytest.warns(PyfixestDeprecationWarning, match=f"`{argument}` argument"):
        getattr(pf, function)("Y ~ X1", pf.get_data(N=100), **{argument: value})


def test_errors_panelview():
    """Test all ValueError conditions in panelview."""
    sample_df = pd.DataFrame(
        {
            "unit": [1, 2, 3, 4],
            "year": [2001, 2002, 2003, 2004],
            "treat": [0, 1, 1, 0],
            "dep_var": [10, 20, 30, 40],
        }
    )

    # 1. Test for missing 'unit' column
    with pytest.raises(ValueError, match=r"unit='unit' is absent from data"):
        pf.panelview(sample_df.drop(columns=["unit"]), "unit", "year", "treat")

    # 2. Test for missing 'year' column (time)
    with pytest.raises(ValueError, match=r"time='year' is absent from data"):
        pf.panelview(sample_df.drop(columns=["year"]), "unit", "year", "treat")

    # 3. Test for missing 'treat' column
    with pytest.raises(ValueError, match=r"treat='treat' is absent from data"):
        pf.panelview(sample_df.drop(columns=["treat"]), "unit", "year", "treat")

    # 4. Test for missing outcome column
    with pytest.raises(
        ValueError, match=r"outcome='nonexistent_col' is absent from data"
    ):
        pf.panelview(sample_df, "unit", "year", "treat", outcome="nonexistent_col")

    # 5. Test for 'collapse_to_cohort' and 'subsamp' used together
    with pytest.raises(
        ValueError,
        match=r"Cannot use 'collapse_to_cohort' together with 'subsamp' or 'units_to_plot'\.",
    ):
        pf.panelview(
            sample_df, "unit", "year", "treat", collapse_to_cohort=True, subsamp=10
        )

    # 6. Test for 'collapse_to_cohort' and 'units_to_plot' used together
    with pytest.raises(
        ValueError,
        match=r"Cannot use 'collapse_to_cohort' together with 'subsamp' or 'units_to_plot'\.",
    ):
        pf.panelview(
            sample_df,
            "unit",
            "year",
            "treat",
            collapse_to_cohort=True,
            units_to_plot=[1, 2],
        )


@pytest.mark.parametrize(
    "split, fsplit, expected_exception, error_message",
    [
        # Test TypeError for non-string 'split'
        (123, None, TypeError, "split must be a string or None; got 123."),
        # Test TypeError for non-string 'fsplit'
        (None, 456, TypeError, "fsplit must be a string or None; got 456."),
        # Test ValueError for split and fsplit not being identical
        (
            "split_column",
            "different_column",
            ValueError,
            r"Arguments split and fsplit are both specified, but not identical",
        ),
        # Test KeyError for invalid 'split' column
        (
            "invalid_column",
            None,
            KeyError,
            "Column 'invalid_column' not found in data.",
        ),
        # Test KeyError for invalid 'fsplit' column
        (
            None,
            "invalid_column",
            KeyError,
            "Column 'invalid_column' not found in data.",
        ),
    ],
)
def test_split_fsplit_errors(data, split, fsplit, expected_exception, error_message):
    with pytest.raises(expected_exception, match=error_message):
        pf.feols("Y~X1", data=data, split=split, fsplit=fsplit)


def test_models_without_common_complete_rows_raise():
    data = get_data().dropna().reset_index(drop=True)
    is_even = data.index % 2 == 0
    data["even"] = data["X1"].where(is_even)
    data["odd"] = data["X1"].where(~is_even)
    with (
        pytest.warns(UserWarning, match="at least one of the 2 models"),
        pytest.raises(
            EmptyEstimationSampleError,
            match=rf"the 2 models of this call\. .*missing values={len(data)}\b",
        ),
    ):
        feols("Y ~ sw(even, odd)", data=data)


def test_models_without_common_defined_rows_raise():
    data = get_data().dropna().assign(negative=-1.0)
    with (
        pytest.warns(UserWarning, match="infinite or undefined"),
        pytest.raises(
            EmptyEstimationSampleError,
            match=rf"the 2 models of this call\. .*infinite values={len(data)}\b",
        ),
    ):
        feols("Y ~ sw(X1, log(negative))", data=data)


@pytest.mark.parametrize(
    "split_arg, dropped, sample_label",
    [("split", 2, "'east'"), ("fsplit", 3, "all nonmissing rows")],
)
@pytest.mark.parametrize("formula", ["y ~ 1 + x", "y ~ x | f + g"])
def test_split_fit_error_note(formula, split_arg, dropped, sample_label):
    data = pd.DataFrame(
        {
            "y": [np.nan, np.nan, np.nan, 1.0],
            "x": [1.0, 2.0, 3.0, 4.0],
            "group": ["east", "east", "west", None],
            "f": [1, 1, 2, 2],
            "g": [1, 2, 1, 2],
        }
    )

    with pytest.raises(
        EmptyEstimationSampleError, match=rf"No observations.*missing values={dropped}"
    ) as error:
        pf.feols(formula, data=data, **{split_arg: "group"})

    note = f"While fitting {formula!r} for 'group' = {sample_label}."
    assert note in getattr(error.value, "__notes__", ())


def test_separation_check_validations():
    data = pd.DataFrame(
        {
            "Y": [1, 2, 3],
            "X1": [4, 5, 6],
        }
    )

    with pytest.raises(
        ValueError,
        match=r"separation_check must be a list of strings containing 'fe' and/or 'ir'; got \['a'\]\.",
    ):
        pf.fepois("Y ~ X1", data=data, separation_check=["a"])

    with pytest.raises(
        TypeError,
        match=r"separation_check must be a list; got 'fe'\.",
    ):
        pf.fepois("Y ~ X1", data=data, separation_check="fe")

    with pytest.raises(
        ValueError,
        match=r"separation_check must be a list of strings containing 'fe' and/or 'ir'; got \['fe', 'invalid'\]\.",
    ):
        pf.fepois("Y ~ X1", data=data, separation_check=["fe", "invalid"])


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (pf.feglm, {"family": "logit", "separation_check": ("fe", "ir")}),
        (pf.quantreg, {"separation_check": "fe"}),
    ],
)
def test_separation_check_must_be_a_list(function, kwargs):
    data = pf.get_data()
    data["Y"] = (data["Y"] > 0).astype(int)
    with pytest.raises(TypeError, match="separation_check must be a list"):
        function("Y ~ X1", data=data, **kwargs)


@pytest.mark.parametrize("family", ["logit", "probit"])
def test_feglm_binomial_ignores_ir_separation_check(family):
    data = pf.get_data()
    data["Y"] = (data["Y"] > 0).astype(int)
    with pytest.warns(UserWarning, match="separation_check='ir' is not applied"):
        pf.feglm("Y ~ X1 | f1", data=data, family=family, separation_check=["ir"])


def test_fepois_rejects_negative_fe_group():
    """A fixed-effect group with only negative outcomes is not separated away."""
    data = pd.DataFrame(
        {
            "Y": [-1, -2, 0, 1, 2, 3, 0, 4, 1, 2],
            "X": [1, 2, 3, 4, 5, 6, 7, 8, 3, 1],
            "f": [0, 0, 0, 1, 1, 1, 2, 2, 2, 1],
        }
    )
    with pytest.raises(ValueError, match="must be non-negative"):
        pf.fepois("Y ~ X | f", data=data)


def test_gelbach_errors():
    rng = np.random.default_rng(123)

    data = gelbach_data(nobs=100)
    data["f1"] = rng.choice(range(5), len(data), True)
    data["weights"] = rng.uniform(0.5, 1.5, len(data))

    fit = pf.feols("y ~ x1 + x21 + x22 + x23", data=data)

    with pytest.raises(
        ValueError, match=r"The variable 'x32'.*is not in the mediator names"
    ):
        fit.decompose(param="x1", combine_covariates={"g1": ["x32"]})

    with pytest.raises(
        ValueError, match=r"Variables {'x21'} are in both 'g1' and 'g2' groups."
    ):
        fit.decompose(param="x1", combine_covariates={"g1": ["x21"], "g2": ["x21"]})

    with pytest.raises(TypeError, match=r"combine_covariates\['g1'\] must be a list"):
        fit.decompose(param="x1", combine_covariates={"g1": "x21"})

    with pytest.raises(ValueError, match=r"x99.*is not in the coefficient names"):
        fit.decompose(param="x99")

    with pytest.raises(ValueError, match=r"cannot be included in the x1_vars argument"):
        fit.decompose(decomp_var="x1", x1_vars=["x1"])

    with pytest.raises(
        ValueError, match=r"cannot be in both x1_vars and combine_covariates groups"
    ):
        fit.decompose(
            decomp_var="x1", x1_vars=["x21"], combine_covariates={"g1": ["x21"]}
        )

    med = fit.decompose(param="x1", only_coef=True)
    with pytest.raises(ValueError, match=r"relative_to must be None"):
        med.results.to_dict(relative_to="bogus")

    with pytest.raises(NotImplementedError):
        pf.feols("y ~ 1 + [x1 ~ x21]", data=data).decompose(
            param="x1", combine_covariates={"g1": ["x21"]}
        )

    with pytest.raises(NotImplementedError):
        pf.feols("y ~ x1", data=data, weights="weights").decompose(
            param="x1", combine_covariates={"g1": ["x21"]}
        )

    with pytest.raises(NotImplementedError):
        dt = pf.get_data(model="Fepois")
        pf.fepois("Y ~ X1", data=dt).decompose(
            param="X1", combine_covariates={"g1": ["x21"]}
        )

    with pytest.raises(
        ValueError, match=r"Either 'param' or 'decomp_var' must be provided\."
    ):
        fit.decompose()

    with pytest.raises(
        ValueError,
        match=r"The 'param' and 'decomp_var' arguments cannot be provided at the same time\.",
    ):
        fit.decompose(param="x1", decomp_var="x1")

    with pytest.warns(
        PyfixestDeprecationWarning,
        match=r"The 'param' argument is deprecated. Please use 'decomp_var' instead.",
    ):
        fit.decompose(param="x1")

    with pytest.warns(
        UserWarning,
        match=r"You have provided combine_covariates, but agg_first is False. We recommend setting agg_first=True as this might massively decrease the computation time \(in particular when bootstrapping CIs\)\.",
    ):
        fit.decompose(
            decomp_var="x1", combine_covariates={"g1": ["x21"]}, agg_first=False
        )

    # error for WLS and aweights
    with pytest.raises(
        NotImplementedError,
        match=r"Decomposition is currently only supported for models with frequency weights.",
    ):
        fit = pf.feols(
            "y ~ x1 + x21", data=data, weights="weights", weights_type="aweights"
        )
        fit.decompose(decomp_var="x1", combine_covariates={"g1": ["x21"]})

    # error with fweights and only_coef=False
    with pytest.raises(
        NotImplementedError,
        match=r"Decomposition inference is unavailable with frequency weights.*Use only_coef=True",
    ):
        fit = pf.feols(
            "y ~ x1 + x21", data=data, weights="weights", weights_type="fweights"
        )
        fit.decompose(
            decomp_var="x1", combine_covariates={"g1": ["x21"]}, only_coef=False
        )


@pytest.mark.parametrize("model_type", ["feglm", "quantreg"])
def test_decomposition_rejects_unsupported_models(model_type):
    data = gelbach_data(nobs=100)

    if model_type == "feglm":
        data["binary_y"] = (data["y"] > data["y"].median()).astype(int)
        fit = pf.feglm("binary_y ~ x1 + x21", data=data, family="logit")
    else:
        fit = pf.quantreg("y ~ x1 + x21", data=data, quantile=0.5)

    with pytest.raises(
        NotImplementedError,
        match=r"fit\.capabilities\.decomposition is False",
    ):
        fit.decompose(decomp_var="x1", only_coef=True)


def test_glm_errors():
    "Test that dependent variable must be binary for probit and logit models."
    data = pf.get_data()
    with pytest.raises(
        ValueError, match=r"The dependent variable must have two unique values\."
    ):
        pf.feglm("Y ~ X1", data=data, family="probit")
    with pytest.raises(
        ValueError, match=r"The dependent variable must have two unique values\."
    ):
        pf.feglm("Y ~ X1", data=data, family="logit")

    data_one_outcome = pf.get_data().assign(Y=1.0)
    with pytest.raises(
        ValueError,
        match=(
            r"found only \[1\.0\].*`split` or `fsplit`.*"
            r"the dependent variable contains both 0 and 1 after filtering"
        ),
    ):
        pf.feglm("Y ~ X1", data=data_one_outcome, family="logit")

    data["Y"] = np.where(data["Y"] > 0, 2, 0)
    with pytest.raises(
        ValueError, match=r"The dependent variable must be binary \(0 or 1\)."
    ):
        pf.feglm("Y ~ X1", data=data, family="probit")
    with pytest.raises(
        ValueError, match=r"The dependent variable must be binary \(0 or 1\)."
    ):
        pf.feglm("Y ~ X1", data=data, family="logit")


def test_feglm_offset_requires_poisson():
    "Test that passing `offset` to feglm() with a non-Poisson family raises."
    data = pf.get_data()
    data["Y_bin"] = np.where(data["Y"] > 0, 1, 0)
    data["off"] = 0.1

    msg = r"The `offset` argument is only supported with `family='poisson'`\."
    for family in ("logit", "probit", "gaussian"):
        with pytest.raises(ValueError, match=msg):
            pf.feglm("Y_bin ~ X1", data=data, family=family, offset="off")

    # offset with poisson must work (does not raise).
    data["Y_p"] = np.where(data["Y"] > 0, 1, 0)
    pf.feglm("Y_p ~ X1", data=data.dropna(), family="poisson", offset="off")


@pytest.mark.parametrize(
    "model",
    ["quantreg", "feglm-gaussian", "feglm-probit", "feglm-logit", "fepois"],
)
@pytest.mark.parametrize("storage", [{}, {"lean": True}, {"store_data": False}])
def test_prediction_inference_unsupported(model, storage):
    """Unsupported inference fails before accessing retained prediction state."""
    fit = capability_fit(model, fixed_effects=False, **storage)
    for newdata in [None, pf.get_data().head()]:
        for inference in [
            {"se_fit": True},
            {"interval": "prediction"},
            {"se_fit": True, "interval": "prediction"},
        ]:
            with pytest.raises(
                NotImplementedError,
                match=r"fit\.capabilities\.prediction_inference is False",
            ):
                fit.predict(newdata=newdata, **inference)
        if not storage.get("lean") or newdata is not None:
            assert isinstance(fit.predict(newdata=newdata), np.ndarray)
    with pytest.raises(ValueError, match=r"interval must be one of"):
        fit.predict(interval="invalid")


def test_glm_resid_rejects_invalid_type():
    fit = fepois("Y ~ X1", data=get_data(model="Fepois"), lean=True)
    with pytest.raises(ValueError, match="type must be one of"):
        fit.resid(type="invalid")


@pytest.mark.parametrize("family", ["gaussian", "logit", "probit"])
def test_glm_crv3_is_explicitly_unsupported(family):
    """Do not silently run Poisson jackknife refits for other GLM families."""
    data = pf.get_data(model="Fepois").dropna().copy()
    if family in ("logit", "probit"):
        data["Y"] = (data["Y"] > data["Y"].median()).astype(int)

    with pytest.raises(VcovTypeNotSupportedError, match="CRV3 inference"):
        pf.feglm(
            "Y ~ X1",
            data=data,
            family=family,
            vcov={"CRV3": "f1"},
        )


def test_poisson_crv3_remains_supported():
    """Keep the longstanding Poisson jackknife path across both public APIs."""
    data = pf.get_data(model="Fepois").dropna().iloc[:120].copy()
    data["cluster"] = np.arange(len(data)) % 6

    direct_fit = pf.fepois("Y ~ X1", data=data, vcov={"CRV3": "cluster"})
    glm_fit = pf.feglm(
        "Y ~ X1",
        data=data,
        family="poisson",
        vcov={"CRV3": "cluster"},
    )

    np.testing.assert_allclose(direct_fit.coef(), glm_fit.coef())
    np.testing.assert_allclose(
        direct_fit.variance_covariance.vcov, glm_fit.variance_covariance.vcov
    )


def test_empty_vcov_error():
    data = pf.get_data()
    fit = pf.feols("Y ~ 1 | f1", data=data)

    with pytest.warns(UserWarning):
        fit.tidy()


WITHOUT_COEFFICIENTS = {
    "OLS with fixed effects": lambda data, **kwargs: feols(
        "Y ~ 1 | f1", data, **kwargs
    ),
    "OLS": lambda data, **kwargs: feols("Y ~ 0", data, **kwargs),
    "Poisson": lambda data, **kwargs: fepois("count ~ 1 | f1", data, **kwargs),
    "logit": lambda data, **kwargs: pf.feglm(
        "positive ~ 1 | f1", data, family="logit", **kwargs
    ),
}


@pytest.mark.filterwarnings("ignore:Empty variance-covariance matrix:UserWarning")
@pytest.mark.parametrize("estimator", WITHOUT_COEFFICIENTS)
def test_fit_without_coefficients_has_empty_inference(data, capsys, estimator):
    data = data.assign(positive=data["Y"] > 0, count=data["Y"].abs().round())
    fit = WITHOUT_COEFFICIENTS[estimator](data, vcov={"CRV1": "f2"})

    assert fit.variance_covariance.vcov.shape == (0, 0)
    assert fit.variance_covariance.spec.clustervar == ("f2",)
    assert fit.coeftable.conf_int.shape == (2, 0)
    for wald in (fit.wald, fit.wald_test(), fit.wald_test(R=np.eye(2))):
        assert np.isnan([wald.stat, wald.pvalue]).all()
        assert (wald.df1, wald.vcov_type) == (0, "CRV1")

    for table in (fit.tidy(), fit.confint(), fit.confint(inference_type="simult")):
        assert table.empty
        assert {"2.5%", "97.5%"} <= set(table.columns)
    with pytest.raises(ValueError, match="No coefficients match the keep/drop"):
        fit.confint(keep="X1")

    fit.summary()
    assert "Inference:  CRV1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "operation, match",
    [
        (lambda fit: fit.wildboottest(param="X1", reps=9), "absent from the model's"),
        (lambda fit: fit.ritest("X1", reps=9), "absent from the fitted"),
        (lambda fit: fit.ccv("X1", cluster="f2"), "absent from the fitted"),
        (lambda fit: fit.decompose(decomp_var="X1"), "not in the coefficient names"),
        (lambda fit: fit.update(np.ones((1, 1)), np.ones(1)), "has no regressors"),
    ],
)
def test_operation_on_a_coefficient_rejects_a_fit_without_any(data, operation, match):
    with pytest.raises(ValueError, match=match):
        operation(feols("Y ~ 0", data))


def test_errors_quantreg(data):
    data = data.dropna()

    # error for CRV3
    with pytest.raises(VcovTypeNotSupportedError):
        pf.quantreg("Y ~ X1", data=data, vcov={"CRV3": "f1"})

    # error for multiway clustering
    for cluster in ("f1+f2", "f1+f2+group_id"):
        with pytest.raises(NotImplementedError, match="Multiway clustering"):
            pf.quantreg("Y ~ X1", data=data, vcov={"CRV1": cluster})

    # error for quantile outside [0, 1]
    with pytest.raises(ValueError, match=r"quantile(?:\[0\])? must be between 0 and 1"):
        pf.quantreg("Y ~ X1", data=data, quantile=1.1)
    with pytest.raises(ValueError, match=r"quantile(?:\[0\])? must be between 0 and 1"):
        pf.quantreg("Y ~ X1", data=data, quantile=-0.1)

    # error if list provided and quantile is 0, 1, or outside
    with pytest.raises(ValueError, match=r"quantile\[0\] must be a float"):
        pf.quantreg("Y ~ X1", data=data, quantile=["0.1", "0.2"])

    # error when fixed effects in formula
    with pytest.raises(
        NotImplementedError,
        match="Fixed effects are not yet supported for Quantile Regression",
    ):
        pf.quantreg("Y ~ X1 | f1", data=data)

    # error for invalid method
    with pytest.raises(ValueError, match=r"`method` must be one of {fn, pfn}"):
        pf.quantreg("Y ~ X1", data=data, method="invalid_method")

    # error for invalid tolerance
    @pytest.mark.parametrize("tol", [0, 1, -0.1, 1.1])
    def test_invalid_tolerance(tol):
        with pytest.raises(ValueError, match=r"tol must be in \(0, 1\)"):
            pf.quantreg("Y ~ X1", data=data, tol=tol)


@pytest.mark.parametrize(
    ("vcov_kwargs", "match"),
    [
        ({"invalid_key": 5}, r"vcov_kwargs accepts the keys"),
        ({"wrong1": 1, "wrong2": 2}, r"vcov_kwargs accepts the keys"),
        ({"lag": 5, "invalid_key": "test"}, r"vcov_kwargs accepts the keys"),
        ({"time_id": "time_id", "lag": "5"}, r"'lag' must be a non-negative integer"),
        ({"time_id": "time_id", "lag": 5.5}, r"'lag' must be a non-negative integer"),
        ({"time_id": "time_id", "lag": None}, r"'lag' must be a non-negative integer"),
        ({"time_id": "time_id", "lag": True}, r"'lag' must be a non-negative integer"),
        ({"time_id": 123}, r"'time_id' must be a column name"),
        ({"time_id": None}, r"'time_id' must be a column name"),
        (
            {"time_id": "nonexistent_column"},
            r"The variable 'nonexistent_column' is not in the data\.",
        ),
        ({"time_id": "time_id", "panel_id": 456}, r"'panel_id' must be a column name"),
        (
            {"time_id": "time_id", "panel_id": ["col1", "col2"]},
            r"'panel_id' must be a column name",
        ),
        (
            {"time_id": "time_id", "panel_id": "missing_panel_column"},
            r"The variable 'missing_panel_column' is not in the data\.",
        ),
    ],
)
def test_errors_vcov_kwargs(vcov_kwargs, match):
    """Malformed `vcov_kwargs` fail at the API boundary, before any fit."""
    data = pf.get_data()
    data["time_id"] = data["X2"]
    data["panel_id"] = data["f1"]

    with pytest.raises(ValueError, match=match):
        pf.feols("Y ~ X1", data=data, vcov="NW", vcov_kwargs=vcov_kwargs)


@pytest.mark.parametrize("estimator", [pf.feols, pf.fepois])
@pytest.mark.parametrize("vcov", ["iid", "hetero", "HC1", {"CRV1": "f1"}])
def test_vcov_kwargs_rejected_without_hac(estimator, vcov):
    """`vcov_kwargs` is rejected unless `vcov` is NW or DK (issue #1697)."""
    data = pf.get_data()
    data["Y"] = data["Y"].abs()

    with pytest.raises(
        ValueError,
        match=r"vcov_kwargs is only supported with vcov='NW' or vcov='DK'",
    ):
        estimator("Y ~ X1", data=data, vcov=vcov, vcov_kwargs={"lag": 2})


@pytest.mark.parametrize("cluster", ["", "f1+", "+f1"])
def test_vcov_rejects_empty_clustering_terms(cluster):
    with pytest.raises(
        ValueError, match=r"contains an empty clustering term.*column name"
    ):
        pf.feols("Y ~ X1", data=pf.get_data(), vcov={"CRV1": cluster})


@pytest.mark.parametrize("cluster", ["f1+f1", "f1 + f2 + f1"])
def test_vcov_rejects_repeated_clustering_columns(cluster):
    with pytest.raises(ValueError, match=r"repeats the cluster variables \['f1'\]"):
        pf.feols("Y ~ X1", data=pf.get_data(), vcov={"CRV1": cluster})


def test_one_cluster_is_reported_on_estimation_sample():
    data = pf.get_data(N=50).assign(cluster=0)
    data.loc[0, ["cluster", "X1"]] = [1, np.nan]
    with pytest.raises(
        ValueError,
        match=r"CRV small-sample correction requires at least two clusters; got 1",
    ):
        pf.feols("Y ~ X1", data=data, vcov={"CRV1": "cluster"})


def test_vcov_names_missing_and_unretained_clusters():
    data = pf.get_data(N=50)
    fit = pf.feols("Y ~ X1", data)
    with pytest.raises(
        ValueError,
        match=r"\['absent'\] are absent from the model's estimation sample.*refit",
    ):
        fit.vcov({"CRV1": "absent"})
    data.loc[0, "f1"] = np.nan
    with pytest.raises(NanInClusterVarError, match=r"missing values.*'f1' \(1\)"):
        pf.feols("Y ~ X1", data, vcov={"CRV1": "f1"})


def test_missing_cluster_shows_dictionary_syntax():
    with pytest.raises(ValueError, match=r"vcov=\{'CRV1': '<column>'\}"):
        pf.feols("Y ~ X1", data=pf.get_data(N=20), vcov={"CRV1": "absent"})


def test_panel_hac_rejects_one_time_period():
    data = pf.get_data(N=20).assign(year=1, unit=np.arange(20))
    with pytest.raises(ValueError, match=r"at least two time periods; got 1"):
        pf.feols(
            "Y ~ X1",
            data,
            vcov="NW",
            vcov_kwargs={"time_id": "year", "panel_id": "unit", "lag": 1},
        )


def test_errors_hac():
    """Test all error conditions for HAC (Heteroskedasticity and Autocorrelation Consistent) standard errors."""
    rng = np.random.default_rng(123)
    N = 100
    T = 10
    n_panels = N // T
    data = pd.DataFrame(
        {
            "time": np.tile(np.arange(T), n_panels),
            "panel": np.repeat(np.arange(n_panels), T),
            "Y": rng.normal(0, 1, N),
            "X1": rng.normal(0, 1, N),
        }
    )

    # Error 3: time_id is not provided if vcov is NW or DK
    with pytest.raises(ValueError, match=r"Missing required 'time_id' for vcov='NW'"):
        pf.feols(
            "Y ~ X1",
            data=data,
            vcov="NW",
            vcov_kwargs={"lag": 3},
        )

    # Error 4: lag is not provided if vcov is NW or DK
    with pytest.raises(
        ValueError,
        match=r"Time-series Newey-West inference requires an explicit lag.*'time_id': 'time', 'lag': 2",
    ):
        pf.feols(
            "Y ~ X1",
            data=data[data.panel == 0],
            vcov="NW",
            vcov_kwargs={"time_id": "time"},
        )

    # Error 5: time_id column does not exist in data
    with pytest.raises(
        ValueError, match=r"The variable 'nonexistent_column' is not in the data\."
    ):
        pf.feols(
            "Y ~ X1",
            data=data,
            vcov="NW",
            vcov_kwargs={
                "time_id": "nonexistent_column",
                "panel_id": "panel",
                "lag": 5,
            },
        )

    # Error 6: panel_id column does not exist in data
    with pytest.raises(
        ValueError, match=r"The variable 'nonexistent_column' is not in the data\."
    ):
        pf.feols(
            "Y ~ X1",
            data=data,
            vcov="NW",
            vcov_kwargs={"panel_id": "nonexistent_column", "time_id": "time", "lag": 5},
        )

    # Error 7: duplicate time periods in data
    data["time2"] = data["time"]
    data.loc[0, "time2"] = data.loc[1, "time2"]
    with pytest.raises(
        ValueError,
        match=r"time_id column 'time2' contains duplicate values",
    ):
        pf.feols(
            "Y ~ X1",
            data=data,
            vcov="NW",
            vcov_kwargs={"time_id": "time2", "lag": 5},
        )

    # Error 8: duplicate time periods for the same panel id
    data["time3"] = data["time"]
    data.loc[0, "time3"] = data.loc[1, "time3"]
    for vcov in ["NW", "DK"]:
        with pytest.raises(
            ValueError,
            match=r"duplicate pairs for panel_id='panel' and time_id='time3'",
        ):
            pf.feols(
                "Y ~ X1",
                data=data,
                vcov=vcov,
                vcov_kwargs={"time_id": "time3", "panel_id": "panel", "lag": 5},
            )


def test_time_series_nw_rejects_missing_time():
    data = pd.DataFrame(
        {"y": [1, 4, 3, 2], "x": [1, 2, 3, 4], "year": [1.0, 2, 3, np.nan]}
    )
    with pytest.raises(
        ValueError,
        match=r"Newey-West inference found 1 missing values in time_id column 'year'",
    ):
        pf.feols(
            "y ~ x", data=data, vcov="NW", vcov_kwargs={"time_id": "year", "lag": 1}
        )


def test_hac_names_missing_post_estimation_column():
    fit = pf.feols("Y ~ X1", data=pf.get_data())
    with pytest.raises(
        ValueError,
        match=r"vcov='NW' uses time_id='year'.*model's estimation sample.*refit",
    ):
        fit.vcov("NW", vcov_kwargs={"time_id": "year", "lag": 1})


@pytest.mark.parametrize("entry", ["did2s", "event_study"])
@pytest.mark.parametrize("invalid", ["partial", "nullable", "all", "one", "absent"])
def test_did2s_invalid_clusters(entry, invalid):
    """Both DID2S entries reject undefined clustered inference before fitting."""
    unit = np.repeat(np.arange(12), 6)
    year = np.tile(np.arange(6), 12)
    data = pd.DataFrame({"unit": unit, "year": year})
    data["g"] = np.where(unit < 6, 3, 0)
    data["treat"] = (year >= data.g) & (data.g > 0)
    data["y"] = (
        unit + year + data.treat + np.random.default_rng(42).normal(size=len(unit))
    )
    data["cluster"] = unit.astype(float)
    error, message = NanInClusterVarError, "cluster.*missing"
    if invalid == "partial":
        data.loc[0, "cluster"] = np.nan
    elif invalid == "nullable":
        data["cluster"] = pd.Series(unit, dtype="Int64")
        data.loc[0, "cluster"] = pd.NA
    elif invalid == "all":
        data["cluster"] = np.nan
    elif invalid == "one":
        data["cluster"] = "only"
        error, message = ValueError, "at least two clusters"
    else:
        data = data.drop(columns="cluster")
        error, message = ValueError, "cluster.*not.*data"
    original = data.copy(deep=True)
    with pytest.raises(error, match=message):
        if entry == "did2s":
            pf.did2s(
                data,
                yname="y",
                first_stage="~ 0 | unit + year",
                second_stage="~ treat",
                treatment="treat",
                cluster="cluster",
            )
        else:
            pf.event_study(
                data,
                yname="y",
                idname="unit",
                tname="year",
                gname="g",
                estimator="did2s",
                cluster="cluster",
            )
    pd.testing.assert_frame_equal(data, original)


def test_did2s_unestimated_first_stage_fixef():
    "did2s raises an informative error when first-stage fixed effects cannot be estimated for some levels (#1244)."
    rng = np.random.default_rng(42)

    n_units, n_years = 6, 5
    rows = []
    for unit in range(1, n_units + 1):
        if unit == 1:
            treat_start = 1  # always treated: no not-yet-treated observations
        elif unit <= 3:
            treat_start = 4
        else:
            treat_start = n_years + 1  # never treated
        for year in range(1, n_years + 1):
            treat = year >= treat_start
            dep_var = 0.5 * unit + 0.3 * year + float(treat) + rng.normal()
            rows.append((unit, year, treat, dep_var))
    data = pd.DataFrame(rows, columns=["unit", "year", "treat", "dep_var"])

    with pytest.raises(
        ValueError,
        match=r"First-stage predictions contain NaN values.*not-yet-treated first-stage sample",
    ):
        pf.did2s(
            data,
            yname="dep_var",
            first_stage="~ 0 | unit + year",
            second_stage="~ i(treat)",
            treatment="treat",
            cluster="unit",
        )


@pytest.fixture(params=["fepois", "feiv", "quantreg"])
def unsupported_savi_model(request):
    if request.param == "fepois":
        return fepois("Y ~ X1 + X2", pf.get_data(model="Fepois"))
    if request.param == "quantreg":
        return pf.quantreg("Y ~ X1 + X2", data=pf.get_data(), quantile=0.5)
    return feols("Y ~ 1 + [X1 ~ Z1]", data=pf.get_data())


@pytest.fixture(scope="module", params=["fixef", "aweights", "fweights"])
def unsupported_savi_design(request):
    data = pf.get_data()
    if request.param == "fixef":
        return feols("Y ~ X1 | f1", data), "fixed effects"

    data["savi_weights"] = np.ones(len(data), dtype=int)
    fit = feols(
        "Y ~ X1",
        data,
        weights="savi_weights",
        weights_type=request.param,
    )
    return fit, "weighted feols"


@pytest.fixture(scope="module", params=["hac", "crv", "multiway_crv"])
def unsupported_savi_vcov(request):
    if request.param == "hac":
        rng = np.random.default_rng(123)
        data = pd.DataFrame(
            {
                "time": np.arange(20),
                "Y": rng.normal(0, 1, 20),
                "X1": rng.normal(0, 1, 20),
            }
        )
        fit = feols(
            "Y ~ X1",
            data=data,
            vcov="NW",
            vcov_kwargs={"time_id": "time", "lag": 3},
        )
        return fit, "HAC"

    data = pf.get_data().dropna(subset=["Y", "X1", "X2", "group_id", "f1"])
    cluster = "group_id + f1" if request.param == "multiway_crv" else "group_id"
    fit = feols("Y ~ X1 + X2", data, vcov={"CRV1": cluster})
    return fit, "does not support vcov type 'CRV'"


def test_savi_rejects_unsupported_models(unsupported_savi_model):
    with pytest.raises(
        NotImplementedError,
        match=r"fit\.capabilities\.anytime_valid_inference is False",
    ):
        unsupported_savi_model.evalue()


def test_savi_rejects_weights_and_fixed_effects(unsupported_savi_design):
    fit, match = unsupported_savi_design
    with pytest.raises(NotImplementedError, match=match):
        fit.evalue()


def test_savi_rejects_hac_and_crv(unsupported_savi_vcov):
    fit, match = unsupported_savi_vcov
    with pytest.raises(NotImplementedError, match=match):
        fit.evalue()


def test_savi_confint_rejects_weights_and_fixed_effects(unsupported_savi_design):
    fit, match = unsupported_savi_design
    with pytest.raises(NotImplementedError, match=match):
        fit.confint(inference_type="savi")


def test_savi_input_validation():
    fit = feols("Y ~ X1 + X2", pf.get_data())
    with pytest.raises(ValueError, match="mixture_precision must be positive"):
        fit.evalue(mixture_precision=0)
    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        fit.confint(alpha=0, inference_type="savi")


@pytest.mark.parametrize(
    ("method", "kwargs", "error", "match"),
    [
        (
            "tidy",
            {"inference_type": "other"},
            ValueError,
            r"inference_type must be one of",
        ),
        (
            "summary",
            {"inference_type": "other"},
            ValueError,
            r"inference_type must be one of",
        ),
        (
            "confint",
            {"inference_type": "other"},
            ValueError,
            r"inference_type must be one of",
        ),
        (
            "tidy",
            {"inference_type": "simult"},
            ValueError,
            r"tidy\(\) does not support",
        ),
        (
            "summary",
            {"inference_type": "simult"},
            ValueError,
            r"tidy\(\) does not support",
        ),
        ("tidy", {"inference_type": "savi"}, NotImplementedError, None),
        ("summary", {"inference_type": "savi"}, NotImplementedError, None),
        (
            "confint",
            {"joint": True, "inference_type": "savi"},
            ValueError,
            "cannot be combined",
        ),
    ],
)
def test_inference_type_validation(method, kwargs, error, match):
    fit = feols("Y ~ X1 + X2", pf.get_data())

    with pytest.raises(error, match=match):
        getattr(fit, method)(**kwargs)


@pytest.mark.parametrize(
    "nobs, number_of_coefficients, alpha, match",
    [
        (0, 5, 0.05, "nobs must be positive"),
        (10, 10, 0.05, "nobs must be greater than number_of_coefficients"),
        (100, 5, 0, "alpha must be between 0 and 1"),
        (2, 1, 0.05, "No finite optimal mixture precision exists"),
    ],
)
def test_optimal_mixture_precision_validation(
    nobs, number_of_coefficients, alpha, match
):
    with pytest.raises(ValueError, match=match):
        pf.optimal_mixture_precision(nobs, number_of_coefficients, alpha)


def test_fixest_multi_rejects_savi_tidy_argument():
    fit = feols("sw(Y, Y2) ~ X1 + X2", pf.get_data())

    with pytest.raises(TypeError):
        fit.tidy(inference_type="savi")


@pytest.mark.parametrize(
    ("vcov", "vcov_kwargs", "error", "match"),
    [
        ("HC4", None, ValueError, "vcov must be one of"),
        (["f1"], None, TypeError, "vcov must be a string or a dict"),
        ({"CRV2": "f1"}, None, ValueError, "exactly one key"),
        ({"CRV1": 1}, None, TypeError, "must be a string"),
        ({"CRV1": "f1^f2"}, None, ValueError, "interaction"),
        ("NW", None, ValueError, "Missing required 'time_id'"),
        ("DK", {"time_id": "f1"}, ValueError, "Missing required 'panel_id'"),
        ("NW", {"time_id": "f1", "lags": 2}, ValueError, "vcov_kwargs accepts"),
        (
            "NW",
            {"time_id": "f1", "lag": -1},
            ValueError,
            "'lag' must be a non-negative integer",
        ),
        # malformed kwargs still fail key validation before the NW/DK gate
        ("iid", {"lags": 2}, ValueError, "vcov_kwargs accepts"),
        ("iid", ["lag"], TypeError, "vcov_kwargs must be a dict"),
        # valid kwargs are rejected unless vcov is NW or DK
        (
            "iid",
            {"lag": 2},
            ValueError,
            "vcov_kwargs is only supported with vcov='NW' or vcov='DK'",
        ),
        (
            "hetero",
            {"time_id": "f1"},
            ValueError,
            "vcov_kwargs is only supported with vcov='NW' or vcov='DK'",
        ),
    ],
)
def test_vcov_spec_rejects_malformed_input(vcov, vcov_kwargs, error, match):
    """`VcovSpec.from_user_input` validates `vcov` for post-estimation calls too."""
    fit = pf.feols("Y ~ X1", get_data())
    with pytest.raises(error, match=match):
        fit.vcov(vcov, vcov_kwargs)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"weights": "~weights"}, ValueError, "bare column name, such as 'weights'"),
        ({"vcov": "cluster"}, ValueError, r"vcov=\{'CRV1': 'cluster_var'\}"),
        ({"vcov": {"CRV1": "~f1"}}, ValueError, "bare column name, such as 'f1'"),
        ({"vcov": "NW"}, ValueError, r"vcov_kwargs=\{'time_id': 'year', 'lag': 2\}"),
        ({"split": "~f1"}, KeyError, "bare column name, such as 'f1'"),
    ],
)
def test_argument_errors_suggest_fix(kwargs, error, match):
    """Common argument mistakes get a message that names the fix."""
    with pytest.raises(error, match=match):
        pf.feols("Y ~ X1", get_data(), **kwargs)


@pytest.mark.parametrize(
    ("estimator", "vcov", "error", "match"),
    [
        (pf.feols, "nid", NotImplementedError, "type 'nid'"),
        (
            partial(pf.quantreg, quantile=[0.25, 0.75]),
            {"CRV3": "f1"},
            VcovTypeNotSupportedError,
            "CRV3 inference",
        ),
    ],
)
def test_estimation_rejects_unsupported_vcov(estimator, vcov, error, match):
    """Estimators reject a `vcov` type they do not support."""
    with pytest.raises(error, match=match):
        estimator("Y ~ X1", get_data().dropna(), vcov=vcov)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"k_adj": "yes"}, TypeError, "k_adj must be True or False"),
        ({"G_adj": 1}, TypeError, "G_adj must be True or False"),
        ({"k_fixef": "all"}, ValueError, "k_fixef must be one of"),
        ({"G_df": "max"}, ValueError, "G_df must be one of"),
        ({"k_adjj": False}, ValueError, "ssc accepts the keys"),
    ],
)
def test_ssc_rejects_invalid_options(kwargs, error, match):
    """`Ssc` validates its options at construction."""
    with pytest.raises(error, match=match):
        pf.ssc(**kwargs)


def test_estimation_rejects_malformed_ssc():
    """The API resolves legacy dicts and rejects anything else."""
    data = get_data()
    with pytest.raises(ValueError, match="ssc accepts the keys"):
        pf.feols("Y ~ X1", data, ssc={"k_adj": False, "adj": True})
    with pytest.raises(TypeError, match=r"ssc must be created with pf\.ssc"):
        pf.feols("Y ~ X1", data, ssc="k_adj=False")
    legacy = pf.feols("Y ~ X1", data, ssc={"k_adj": False})
    assert legacy.options.ssc == pf.ssc(k_adj=False)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("copy_data", "false", r"copy_data must be True or False; got 'false'"),
        ("data", {}, r"data must be a supported DataFrame"),
    ],
)
def test_estimation_type_errors_name_the_option(key, value, message):
    kwargs = {"data": pf.get_data(N=20), key: value}
    with pytest.raises(TypeError, match=message):
        pf.feols("Y ~ X1", **kwargs)


@pytest.mark.parametrize(
    ("demeaner", "type_name"),
    [
        ("rust", "str"),
        (pf.MapDemeaner, "type"),
        (pf.BaseDemeaner(), "BaseDemeaner"),
    ],
)
@pytest.mark.parametrize("fml", ["Y ~ X1", "Y ~ X1 | f1"])
@pytest.mark.parametrize("estimator", [pf.feols, pf.fepois])
def test_estimation_rejects_untyped_demeaner(estimator, fml, demeaner, type_name):
    data = pf.get_data(N=50, model="Fepois")
    with pytest.raises(
        TypeError,
        match=r"demeaner must be created with pf\.MapDemeaner\(\) or "
        rf"pf\.LsmrDemeaner\(\); got {type_name}\. To select a demeaner backend, "
        r".*backend='rust'",
    ):
        estimator(fml, data=data, demeaner=demeaner)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"quantile": []}, ValueError, r"quantile must include at least one value"),
        ({"quantile": [0.25, 2.0]}, ValueError, r"quantile\[1\].*got 2.0"),
        ({"maxiter": "20"}, TypeError, r"maxiter must be a positive integer"),
        ({"maxiter": True}, TypeError, r"maxiter must be a positive integer.*got True"),
        (
            {"maxiter": False},
            TypeError,
            r"maxiter must be a positive integer.*got False",
        ),
        ({"collin_tol": float("nan")}, ValueError, r"collin_tol.*got nan"),
    ],
)
def test_quantreg_explains_the_rejected_option(options, error, message):
    with pytest.raises(error, match=message):
        pf.quantreg("Y ~ X1", data=pf.get_data(N=20), **options)


def test_feglm_reports_the_public_iteration_option():
    with pytest.raises(ValueError, match=r"iwls_maxiter.*got 0"):
        pf.feglm("Y ~ X1", data=pf.get_data(N=20), family="gaussian", iwls_maxiter=0)


def test_estimation_rejects_nan_tolerances_and_bool_iwls_maxiter():
    data = pf.get_data(N=20)
    with pytest.raises(ValueError, match=r"collin_tol.*got nan"):
        pf.feols("Y ~ X1", data=data, collin_tol=float("nan"))
    with pytest.raises(ValueError, match=r"iwls_tol.*got nan"):
        pf.feglm("Y ~ X1", data=data, family="gaussian", iwls_tol=float("nan"))
    with pytest.raises(TypeError, match=r"iwls_maxiter must be an integer.*got True"):
        pf.feglm("Y ~ X1", data=data, family="gaussian", iwls_maxiter=True)
    with pytest.raises(TypeError, match=r"iwls_maxiter must be an integer.*got False"):
        pf.feglm("Y ~ X1", data=data, family="gaussian", iwls_maxiter=False)


def test_invalid_weights_report_the_column_and_count():
    data = pf.get_data(N=20).assign(weight=-1.0)
    data.loc[:9, "X1"] = np.nan
    with pytest.raises(ValueError, match=r"weights='weight'.*20 negative"):
        pf.feols("Y ~ X1", data, weights="weight")


def test_invalid_solver_reports_available_choices():
    with pytest.raises(
        ValueError, match=r"solver must be one of .*np.linalg.solve.*got 'missing'"
    ):
        pf.feols("Y ~ X1", data=pf.get_data(N=20), solver="missing")


@pytest.mark.parametrize("vcov", ["HC2", "HC3"])
@pytest.mark.parametrize("estimate", [feols, fepois])
def test_leverage_one_is_rejected(estimate, vcov):
    data = pd.DataFrame(
        {"y": [1, 2, 4, 3, 5, 2, 6, 4], "x": [1, 3, 2, 5, 4, 7, 6, 8]}
    ).assign(single=lambda d: (d.index == 2) * 1, fw=3)

    with pytest.raises(ValueError, match=r"leverage one.*position\(s\) 2 "):
        estimate("y ~ x + single", data=data, vcov=vcov)

    # as a frequency weight of three, the row stands for three observations,
    # each with leverage one third
    estimate(
        "y ~ x + single", data=data, vcov=vcov, weights="fw", weights_type="fweights"
    )


@pytest.mark.parametrize("vcov", ["nid", "iid", "hetero", {"CRV1": "f1"}])
def test_quantreg_reports_bandwidth_outside_unit_interval(vcov):
    data = pf.get_data(N=30).dropna()
    with pytest.raises(ValueError, match=r"Hall-Sheather bandwidth inside"):
        pf.quantreg("Y ~ X1", data=data, quantile=0.99, vcov=vcov)


@pytest.mark.parametrize("vcov", ["iid", "hetero", {"CRV1": "g"}])
def test_quantreg_reports_residuals_without_spread(vcov):
    data = pd.DataFrame({"y": 0.1, "x": np.arange(40.0), "g": np.arange(40) % 4})

    with pytest.raises(ValueError, match=r"residuals near the fitted quantile"):
        pf.quantreg("y ~ x", data=data, vcov=vcov)


def test_quantreg_nid_reports_singular_covariance():
    # Both quantiles used to estimate the covariance have the same fitted value.
    data = pd.DataFrame({"y": np.zeros(40)})
    with pytest.raises(
        np.linalg.LinAlgError,
        match=(
            r"could not compute the nid variance-covariance matrix\. "
            r"A 1 by 1 matrix could not be inverted"
        ),
    ) as exc_info:
        pf.quantreg("y ~ 1", data=data, method="fn", vcov="nid")

    assert isinstance(exc_info.value.__cause__, np.linalg.LinAlgError)


def test_wald_rejects_nonfinite_restrictions():
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(ValueError, match=r"R must contain finite restriction weights"):
        fit.wald_test(R=np.array([[1.0, np.nan]]))


@pytest.mark.parametrize(
    ("R", "q"),
    [
        (np.array([[1.0, 0.0]]), np.nan),
        (np.array([[1.0, 0.0]]), np.inf),
        (np.array([[1.0, 0.0]]), -np.inf),
        (np.eye(2), np.array([0.0, np.nan])),
        (np.eye(2), np.array([0.0, np.inf])),
    ],
)
def test_wald_rejects_nonfinite_null_values(R, q):
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(ValueError, match=r"q must contain finite null values"):
        fit.wald_test(R=R, q=q, distribution="chi2")


def test_ritest_explains_invalid_null_hypotheses():
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(ValueError, match=r"resampvar='X1=nope'.*'x=0'"):
        fit.ritest("X1=nope", reps=4)


@pytest.mark.parametrize("resampvar", ["X1=nan", "X1=inf", "X1=-inf", "X1>inf"])
def test_ritest_rejects_nonfinite_null_values(resampvar):
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(
        ValueError,
        match=rf"finite null value in resampvar='{resampvar}'.*'x=0'",
    ):
        fit.ritest(resampvar, reps=4)


def test_ritest_names_non_string_resampvar():
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(TypeError, match=r"resampvar; got int\. Use a string"):
        fit.ritest(resampvar=1, reps=4)


def test_event_study_names_missing_time_column():
    data = pd.DataFrame({"y": [1, 2], "unit": [1, 1], "cohort": [0, 0]})
    with pytest.raises(ValueError, match=r"tname='year' must name an existing column"):
        pf.event_study(data, yname="y", idname="unit", tname="year", gname="cohort")


def test_lpdid_explains_absence_of_treated_cohorts():
    data = pd.DataFrame({"y": [1, 2], "unit": [1, 1], "year": [1, 2], "cohort": [0, 0]})
    with pytest.raises(ValueError, match=r"lpdid\(\) found no finite event times"):
        pf.lpdid(data, yname="y", idname="unit", tname="year", gname="cohort")


@pytest.mark.parametrize(("window", "value"), [("pre_window", -2), ("post_window", 2)])
def test_lpdid_rejects_unobserved_event_time_windows(window, value):
    data = pd.DataFrame(
        {"y": [1, 2, 4], "unit": [1, 1, 1], "year": [1, 2, 3], "cohort": [2, 2, 2]}
    )
    with pytest.raises(
        ValueError, match=f"{window}={value} must match an observed event time"
    ):
        pf.lpdid(
            data,
            yname="y",
            idname="unit",
            tname="year",
            gname="cohort",
            **{window: value},
        )


def test_did2s_requires_formula_for_each_stage():
    data = pd.DataFrame({"y": [1, 2], "treat": [0, 1], "unit": [1, 2]})
    with pytest.raises(TypeError, match=r"first_stage must be a formula string"):
        pf.did2s(
            data,
            yname="y",
            first_stage=None,
            second_stage="~ treat",
            treatment="treat",
            cluster="unit",
        )


def test_prediction_explains_required_fixed_effects():
    data = pf.get_data(N=80)
    fit = pf.feols("Y ~ X1 | f1", data)
    with pytest.raises(
        FactorEvaluationError, match=r"f1[\s\S]*fixed-effect columns.*newdata"
    ):
        fit.predict(data.drop(columns="f1"))


def test_etable_names_bad_significance_code():
    fit = pf.feols("Y ~ X1", pf.get_data(N=50))
    with pytest.raises(TypeError, match=r"signif_code\[0\] must be numeric"):
        pf.etable(fit, signif_code=["invalid", 0.01, 0.05])


@pytest.mark.parametrize(
    "report",
    [
        pf.etable,
        pf.summary,
        pf.iplot,
        pf.coefplot,
        pf.qplot,
        partial(pf.bonferroni, param="X1"),
        partial(pf.rwolf, param="X1", reps=9, seed=1),
        partial(pf.wyoung, param="X1", reps=9, seed=1),
    ],
    ids=lambda report: getattr(report, "func", report).__name__,
)
def test_reporting_functions_reject_empty_model_list(report):
    with pytest.raises(ValueError, match=r"models must contain at least one fitted"):
        report([])


@pytest.mark.parametrize(
    "name, spelling",
    [
        ("params", "fit.coef()"),
        ("bse", "fit.se()"),
        ("tvalues", "fit.tstat()"),
        ("pvalues", "fit.pvalue()"),
        ("conf_int", "fit.confint()"),
        ("nobs", "fit.sample_info.n_obs"),
        ("rsquared", "fit.fitstat.r2"),
        ("rsquared_adj", "fit.fitstat.adj_r2"),
        ("fittedvalues", "fit.predict()"),
    ],
)
def test_statsmodels_attributes_name_the_pyfixest_spelling(data, name, spelling):
    fit = pf.feols("Y ~ X1 + X2 | f1", data)
    with pytest.raises(
        AttributeError, match=re.escape(f"has no attribute {name!r}")
    ) as exc:
        getattr(fit, name)
    assert f"`{spelling}`" in str(exc.value)
    assert not hasattr(fit, name)


def test_vcov_robust_names_hetero(data):
    with pytest.raises(ValueError, match=r"got 'robust'.*vcov='hetero'"):
        pf.feols("Y ~ X1", data, vcov="robust")
    with pytest.raises(ValueError, match="got 'sandwich'") as exc:
        pf.feols("Y ~ X1", data, vcov="sandwich")
    assert "Heteroskedasticity-robust" not in str(exc.value)
