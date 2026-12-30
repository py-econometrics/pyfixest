import copy
import re

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr

from pyfixest.estimation import feols
from pyfixest.utils.check_r_install import check_r_install
from pyfixest.utils.utils import get_data, ssc

fixest = importr("fixest")
stats = importr("stats")

# Extend R packages
if import_check := check_r_install("ivDiag", strict=False):
    ivDiag = importr("ivDiag")


@pytest.fixture(scope="module")
def r_results():
    np.random.seed(1)

    # Number of observations
    n = 500

    # Simulate the data
    # Instrumental variable
    z = np.random.binomial(1, 0.5, size=n)
    z2 = np.random.binomial(1, 0.5, size=n)
    # Endogenous variable
    d = 0.5 * z + 1.5 * z2 + np.random.normal(size=n)

    # Control variables
    c1 = np.random.normal(size=n)
    c2 = np.random.normal(size=n)

    # Outcome variable
    y = 1.0 + 1.5 * d + 0.8 * c1 + 0.5 * c2 + np.random.normal(size=n)

    # Cluster variable
    cluster = np.random.randint(1, 50, size=n)

    # Sampling weights (random uniform distribution between 1 and 3 for example)
    weights = np.random.uniform(1, 3, size=n)

    # Create a DataFrame
    data = pd.DataFrame(
        {
            "d": d,
            "y": y,
            "z": z,
            "z2": z2,
            "c1": c1,
            "c2": c2,
            "cluster": cluster,
            "weights": weights,
        }
    )

    # Convert the DataFrame to an R DataFrame
    data_r = pandas2ri.py2rpy(data)

    # Define the variables
    Y = "y"
    D = "d"  # Endogenous treatment
    Z = "z"  # Instrumental variable
    controls = ["c1", "c2"]  # Covariates of control variables
    cl = "cluster"

    # Convert the variables and controls to R objects
    Y_r = ro.StrVector([Y])
    D_r = ro.StrVector([D])
    Z_r = ro.StrVector([Z])
    controls_r = ro.StrVector(controls)
    cl_r = ro.StrVector([cl])

    # set to True to run ivDiag R package
    run_r = False
    if run_r:
        # Call the ivDiag function from the ivDiag package
        F_stat_weights = ivDiag.ivDiag(
            Y=Y_r,
            D=D_r,
            Z=Z_r,
            controls=controls_r,
            data=data_r,
            weights="weights",
            cl=cl_r,
            run_AR=False,
            parallel=False,
            bootstrap=False,
        ).rx2("F_stat")

        F_stat_no_weights = ivDiag.ivDiag(
            Y=Y_r,
            D=D_r,
            Z=Z_r,
            controls=controls_r,
            data=data_r,
            cl=cl_r,
            run_AR=False,
            parallel=False,
            bootstrap=False,
        ).rx2("F_stat")

    else:
        F_stat_weights = np.array([20.1279, 18.9532, 17.3067, 17.3067])
        F_stat_no_weights = np.array([19.7981, 19.9658, 17.0545, 17.0545])

    return {
        "with_weights": F_stat_weights,
        "without_weights": F_stat_no_weights,
        "data": data,
    }


@pytest.mark.skipif(import_check is False, reason="R package ivDiag not installed.")
@pytest.mark.against_r_extended
@pytest.mark.parametrize("has_weight", [False, True])
@pytest.mark.parametrize("adj_vcov", ["iid", "hetero", {"CRV1": "cluster"}])
def test_iv_Fstat_ivDiag(has_weight, adj_vcov, r_results):
    # Compare weak iv test result(naive, robust, and clustered F stats )
    # with ivDiag package.
    # Set random seed for reproducibility

    data = r_results["data"]
    if has_weight:
        weight_detail_py = "weights"
        result = r_results["with_weights"]
    else:
        weight_detail_py = None
        result = r_results["without_weights"]
    """
    if adj_vcov == 0.0:
        vcov_detail = {"CRV1": "cluster"}
    elif adj_vcov == 1.0:
        vcov_detail = "iid"
    elif adj_vcov == 2.0:
        vcov_detail = "hetero"
    """
    fit_iv = feols(
        "y ~ 1 + c1 + c2 | d ~ z", data=data, vcov=adj_vcov, weights=weight_detail_py
    )
    F_stat_pf = fit_iv.first_stage.diagnostics.f_stat
    F_stat_eff_pf = fit_iv.eff_F()

    F_naive = result[0]
    F_hetero = result[1]
    F_cl = result[2]

    # Note that we are not putting arbitrary values into
    # F_eff_R. This is for saving computing times
    # Note that Effective F stat is equal to cluster robust F
    # when clusteres are set up. If not set up,
    # then effective F is equal to hetero-roboust F.
    _N = fit_iv.sample_info.n_obs
    if adj_vcov == {"CRV1": "cluster"}:
        F_stat_R = F_cl
        F_eff_R = result[3]
    elif adj_vcov == "iid":
        F_stat_R = F_naive
        F_eff_R = result[1]  # * _N / (_N - 1)
    elif adj_vcov == "hetero":
        F_stat_R = F_hetero  # * _N / (_N - 1)
        F_eff_R = result[1]  # * _N / (_N - 1)

    np.testing.assert_allclose(
        F_stat_pf,
        F_stat_R,
        rtol=1e-5,
        atol=1e-5,
        err_msg="First stage F stats estimate mismatch between pyfixest and IV_Diag packages",
    )
    np.testing.assert_allclose(
        F_stat_eff_pf,
        F_eff_R,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Effective F stats estimate mismatch between pyfixest and IV_Diag packages",
    )


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "vcov, vcov_kwargs, vcov_r",
    [
        ("iid", None, "iid"),
        ("hetero", None, "hetero"),
        ({"CRV1": "f2"}, None, "~f2"),
        ({"CRV1": "f2+f3"}, None, "~f2+f3"),
        (
            "NW",
            {"lag": 2, "time_id": "year", "panel_id": "unit"},
            ("NW", {"unit": "unit", "time": "year", "lag": 2}),
        ),
        (
            "DK",
            {"lag": 2, "time_id": "year", "panel_id": "unit"},
            ("DK", {"time": "year", "lag": 2}),
        ),
    ],
    ids=["iid", "hetero", "CRV1", "CRV1-twoway", "NW", "DK"],
)
@pytest.mark.parametrize("k_adj", [True, False])
@pytest.mark.parametrize(
    "fml, fml_r, drop_intercept",
    [
        ("Y ~ X2 + [X1 ~ Z1 + Z2] | f1", "Y ~ X2 | f1 | X1 ~ Z1 + Z2", False),
        # fixest has no `drop_intercept`; `-1` removes the intercept from both
        # stages.
        ("Y ~ X2 + [X1 ~ Z1 + Z2]", "Y ~ -1 + X2 | X1 ~ Z1 + Z2", True),
        ("Y ~ -1 + X2 | X1 ~ Z1 + Z2", "Y ~ -1 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + X2 | X1 ~ Z1 + Z2", "Y ~ 0 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ X2 - 1 | X1 ~ Z1 + Z2", "Y ~ X2 - 1 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 | X1 ~ Z1 + Z2", "Y ~ 0 | X1 ~ Z1 + Z2", False),
        ("Y ~ -1 + X2 + [X1 ~ Z1 + Z2]", "Y ~ -1 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + X2 + [X1 ~ Z1 + Z2]", "Y ~ 0 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ X2 - 1 + [X1 ~ Z1 + Z2]", "Y ~ X2 - 1 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + [X1 ~ Z1 + Z2]", "Y ~ 0 | X1 ~ Z1 + Z2", False),
        ("Y ~ X2 | X1 ~ Z1 + Z2", "Y ~ X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ X2 + [X1 ~ Z1 + Z2]", "Y ~ X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + X2 | X1 ~ 0 + Z1 + Z2", "Y ~ 0 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + X2 + [X1 ~ 0 + Z1 + Z2]", "Y ~ 0 + X2 | X1 ~ Z1 + Z2", False),
        ("Y ~ 0 + X2 | f1 | X1 ~ Z1 + Z2", "Y ~ 0 + X2 | f1 | X1 ~ Z1 + Z2", False),
        (
            "Y ~ 0 + X2 + [X1 ~ Z1 + Z2] | f1",
            "Y ~ 0 + X2 | f1 | X1 ~ Z1 + Z2",
            False,
        ),
        (
            "Y ~ 0 + i(category) | X1 ~ Z1 + Z2",
            "Y ~ 0 + i(category) | X1 ~ Z1 + Z2",
            False,
        ),
        (
            "Y ~ 0 + i(category) + [X1 ~ Z1 + Z2]",
            "Y ~ 0 + i(category) | X1 ~ Z1 + Z2",
            False,
        ),
        # Explicit references align categorical instrument coding with fixest.
        (
            "Y ~ 0 + X2 | X1 ~ Z1 + i(category, ref='a')",
            "Y ~ 0 + X2 | X1 ~ Z1 + i(category, ref='a')",
            False,
        ),
        (
            "Y ~ 0 + X2 + [X1 ~ Z1 + i(category, ref='a')]",
            "Y ~ 0 + X2 | X1 ~ Z1 + i(category, ref='a')",
            False,
        ),
    ],
)
def test_first_stage_vs_fixest(
    vcov, vcov_kwargs, vcov_r, k_adj, fml, fml_r, drop_intercept
):
    # The first stage is fitted on the second stage's rows, with its
    # small-sample correction, intercept choice, and covariance estimator. The
    # data keep missing values and add a complete singleton row, which
    # `fixef_rm="none"` keeps in both stages.
    data = get_data()
    data["category"] = pd.Categorical(np.take(["a", "b", "c"], data.index % 3))
    complete_row = data[["Y", "X1", "X2", "Z1", "Z2", "f1"]].notna().all(axis=1)
    data.loc[complete_row.idxmax(), "f1"] = 999
    # a balanced panel of 50 units over 20 years for the HAC estimators
    data["unit"] = data.index // 20
    data["year"] = data.index % 20

    if isinstance(vcov_r, tuple):
        vcov_fun, vcov_args = vcov_r
        vcov_r = (fixest.vcov_NW if vcov_fun == "NW" else fixest.vcov_DK)(**vcov_args)
    elif vcov_r.startswith("~"):
        vcov_r = ro.Formula(vcov_r)

    fit = feols(
        fml,
        data=data,
        vcov=vcov,
        vcov_kwargs=vcov_kwargs,
        ssc=ssc(k_adj=k_adj),
        fixef_rm="none",
        drop_intercept=drop_intercept,
    )
    fit_r = fixest.feols(
        ro.Formula(fml_r),
        data=pandas2ri.py2rpy(data),
        vcov=vcov_r,
        ssc=fixest.ssc(k_adj, "nonnested", False, True, "min", "min"),
        fixef_rm="none",
        panel_time_step=1,
    )
    _assert_iv_stages_match_fixest(fit=fit, fit_r=fit_r)


# Every spelling of the intercept in the main formula and in the IV block.
IV_MAIN_WITH_INTERCEPT = ["X2", "1 + X2", "X2 + 1", "1"]
IV_MAIN_WITHOUT_INTERCEPT = ["0 + X2", "-1 + X2", "X2 + 0", "X2 - 1", "0", "-1"]
IV_MAIN_INTERCEPTS = IV_MAIN_WITH_INTERCEPT + IV_MAIN_WITHOUT_INTERCEPT
IV_BLOCK_INTERCEPTS = [
    "{}",
    "1 + {}",
    "0 + {}",
    "-1 + {}",
    "{} + 1",
    "{} + 0",
    "{} - 1",
]
# Slope-only effects do not absorb the intercept; the other fixed effects do.
IV_SLOPE_ONLY = " | f1[[slope]]"
IV_FIXED_EFFECTS = ["", " | f1", " | f1[slope]", IV_SLOPE_ONLY]
IV_FIXED_EFFECT_IDS = ["no-fe", "fe", "fe-slope", "slope-only"]


def _iv_intercept_data():
    """Return the example data with a continuous variable for varying slopes."""
    data = get_data()
    data["slope"] = np.random.default_rng(1).normal(size=len(data))
    return data


@pytest.mark.against_r_core
@pytest.mark.parametrize("syntax", ["bracket", "pipe"])
@pytest.mark.parametrize("fixed_effects", IV_FIXED_EFFECTS, ids=IV_FIXED_EFFECT_IDS)
@pytest.mark.parametrize("block", IV_BLOCK_INTERCEPTS)
@pytest.mark.parametrize("main", IV_MAIN_INTERCEPTS)
def test_iv_intercept_spellings_vs_fixest(main, block, fixed_effects, syntax):
    """The main formula sets the intercept of both stages, whatever the block says."""
    instruments = block.format("Z1 + Z2")
    fml_r = f"Y ~ {main}{fixed_effects} | X1 ~ {instruments}"
    fml = (
        fml_r
        if syntax == "pipe"
        else f"Y ~ {main} + [X1 ~ {instruments}]{fixed_effects}"
    )
    data = _iv_intercept_data()
    fit = feols(fml, data=data, vcov="iid", fixef_rm="none")
    # fixest's inference is wrong for slope-only effects with an intercept; see
    # test_iv_slope_only_effects_with_intercept_match_two_stage_least_squares.
    fixest_inference_is_comparable = not (
        fixed_effects == IV_SLOPE_ONLY and main in IV_MAIN_WITH_INTERCEPT
    )
    _assert_iv_stages_match_fixest(
        fit=fit,
        fit_r=_feols_r_iid(fml_r, pandas2ri.py2rpy(data)),
        same_basis=fixest_inference_is_comparable,
    )


@pytest.mark.against_r_core
@pytest.mark.parametrize("block", IV_BLOCK_INTERCEPTS)
def test_iv_slope_only_effects_with_intercept_match_two_stage_least_squares(block):
    """Both stages equal 2SLS with explicit slope regressors, unlike fixest.

    fixest 0.14.0 finds the same coefficients, but its second-stage residuals do
    not belong to them and both stages leave the intercept out of the
    parameter count; see #2004.
    """
    data = _iv_intercept_data()
    instruments = block.format("Z1 + Z2")
    fit = feols(
        f"Y ~ X2 + [X1 ~ {instruments}]{IV_SLOPE_ONLY}",
        data=data,
        vcov="iid",
        fixef_rm="none",
    )

    sample = data.dropna(subset=["Y", "X1", "X2", "Z1", "Z2", "f1"])
    group_dummies = pd.get_dummies(sample["f1"]).to_numpy(dtype=float)
    slopes = group_dummies * sample[["slope"]].to_numpy()
    controls = np.column_stack([np.ones(len(sample)), sample["X2"], slopes])
    regressors = np.column_stack([controls, sample["X1"]])
    first_stage_regressors = np.column_stack([controls, sample[["Z1", "Z2"]]])

    def least_squares(design, outcome):
        return np.linalg.lstsq(design, outcome, rcond=None)[0]

    def standard_errors(design, resid, n_parameters):
        sigma2 = resid @ resid / (len(sample) - n_parameters)
        return np.sqrt(sigma2 * np.diag(np.linalg.inv(design.T @ design)))

    projected = first_stage_regressors @ least_squares(
        first_stage_regressors, regressors
    )
    coef = least_squares(projected, sample["Y"].to_numpy())
    resid = sample["Y"].to_numpy() - regressors @ coef
    reported = [0, 1, -1]
    np.testing.assert_allclose(
        fit.coef()[["Intercept", "X2", "X1"]], coef[reported], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(fit.resid(), resid, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        fit.se()[["Intercept", "X2", "X1"]],
        standard_errors(projected, resid, regressors.shape[1])[reported],
        rtol=0,
        atol=1e-8,
    )

    first_stage_coef = least_squares(first_stage_regressors, sample["X1"].to_numpy())
    first_stage_resid = sample["X1"].to_numpy() - (
        first_stage_regressors @ first_stage_coef
    )
    first_stage_se = standard_errors(
        first_stage_regressors, first_stage_resid, first_stage_regressors.shape[1]
    )
    reported = [0, 1, -2, -1]
    np.testing.assert_allclose(
        fit.first_stage.model.se()[["Intercept", "X2", "Z1", "Z2"]],
        first_stage_se[reported],
        rtol=0,
        atol=1e-8,
    )

    fit_r = _feols_r_iid(
        f"Y ~ X2{IV_SLOPE_ONLY} | X1 ~ {instruments}", pandas2ri.py2rpy(data)
    )
    ssr_r = np.sum(np.asarray(stats.resid(fit_r)) ** 2)
    assert ssr_r > 1.1 * (resid @ resid), "fixest's residuals now match; see #2004"


IV_PLAIN = "X1 ~ Z1 + Z2"
IV_INTERCEPT_FORM_CASES = [
    # The main formula's intercept may follow the block.
    *[
        (f"Y ~ {main}", f"Y ~ {main_r} | {IV_PLAIN}")
        for main, main_r in [
            (f"[{IV_PLAIN}] + 0", "0"),
            (f"[{IV_PLAIN}] - 1", "-1"),
            (f"[{IV_PLAIN}] + 1", "1"),
            (f"[{IV_PLAIN}] + X2", "X2"),
            (f"[{IV_PLAIN}] + X2 + 0", "X2 + 0"),
            (f"[{IV_PLAIN}] + X2 - 1", "X2 - 1"),
            (f"[{IV_PLAIN}] + 0 + X2", "0 + X2"),
            (f"[{IV_PLAIN}] + 1 + X2", "1 + X2"),
            (f"X2 + [{IV_PLAIN}] + 0", "X2 + 0"),
            (f"X2 + [{IV_PLAIN}] - 1", "X2 - 1"),
            (f"X2 + [{IV_PLAIN}] + 1", "X2 + 1"),
            (f"0 + [{IV_PLAIN}] + X2", "0 + X2"),
            (f"-1 + [{IV_PLAIN}] + X2", "-1 + X2"),
            (f"1 + [{IV_PLAIN}] + X2", "1 + X2"),
            (f"0 + [{IV_PLAIN}] + 1", "0 + 1"),
            (f"1 + [{IV_PLAIN}] - 1", "1 - 1"),
            ("[X1 ~ 0 + Z1 + Z2] + X2", "X2"),
            ("[X1 ~ 1 + Z1 + Z2] + X2 - 1", "X2 - 1"),
        ]
    ],
    # Later terms of the main formula override earlier ones.
    *[
        (fml, f"Y ~ {main} | {IV_PLAIN}")
        for main in [
            "0 + 1 + X2",
            "1 + 0 + X2",
            "-1 + 1 + X2",
            "1 - 1 + X2",
            "X2 + 0 + 1",
            "X2 + 1 + 0",
            "X2 + 1 - 1",
            "X2 - 1 + 1",
            "X2 - 0",
            "- 0 + X2",
            "0 - 1 + X2",
            "0 + 0 + X2",
            "1 + 1 + X2",
            "X2 - 1 - 1",
        ]
        for fml in [f"Y ~ {main} + [{IV_PLAIN}]", f"Y ~ {main} | {IV_PLAIN}"]
    ],
    # Neither compound nor parenthesized block intercepts have an effect.
    *[
        (f"Y ~ {main} + [X1 ~ {block}]", f"Y ~ {main} | X1 ~ {block}")
        for main in ["X2", "0 + X2"]
        for block in [
            "0 + 1 + Z1 + Z2",
            "1 + 0 + Z1 + Z2",
            "1 - 1 + Z1 + Z2",
            "Z1 + Z2 - 0",
            "Z1 - 1 + Z2",
            "Z1 + 0 + Z2",
            "Z1 + 1 + Z2",
            "(Z1 + Z2 + 0)",
            "(Z1 + Z2 - 1)",
            "(1 + Z1 + Z2)",
            "(0) + Z1 + Z2",
            "Z1 + Z2 + (0)",
            "Z1 + Z2 + (1)",
            "Z1 + (Z2 - 1)",
        ]
    ],
    # Neither does removing the intercept from the endogenous side.
    *[
        (f"Y ~ {main} + [{endogenous} ~ Z1 + Z2]", f"Y ~ {main} | X1 ~ Z1 + Z2")
        for main in ["X2", "0 + X2"]
        for endogenous in ["0 + X1", "-1 + X1", "X1 + 0", "X1 - 1"]
    ],
    # Explicitly requesting no fixed effects changes nothing.
    *[
        (f"Y ~ {main} + [X1 ~ {block}] | 0", f"Y ~ {main} | 0 | X1 ~ {block}")
        for main in ["1 + X2", "0 + X2", "X2 - 1"]
        for block in ["Z1 + Z2", "0 + Z1 + Z2", "1 + Z1 + Z2", "Z1 + Z2 - 1"]
    ],
]


@pytest.mark.against_r_core
@pytest.mark.parametrize("fml, fml_r", IV_INTERCEPT_FORM_CASES)
def test_iv_intercept_forms_vs_fixest(fml, fml_r):
    """Intercepts in other positions and combinations follow the main formula."""
    data = get_data()
    fit = feols(fml, data=data, vcov="iid", fixef_rm="none")
    _assert_iv_stages_match_fixest(
        fit=fit, fit_r=_feols_r_iid(fml_r, pandas2ri.py2rpy(data))
    )


@pytest.mark.against_r_core
@pytest.mark.parametrize("block", IV_BLOCK_INTERCEPTS)
@pytest.mark.parametrize("main", ["X2", "1 + X2", "0 + X2", "X2 - 1"])
def test_iv_drop_intercept_overrides_every_spelling(main, block):
    """`drop_intercept` removes the intercept of both stages, whatever the formula."""
    data = get_data()
    fit = feols(
        f"Y ~ {main} + [X1 ~ {block.format('Z1 + Z2')}]",
        data=data,
        vcov="iid",
        fixef_rm="none",
        drop_intercept=True,
    )
    fit_r = _feols_r_iid(f"Y ~ 0 + X2 | {IV_PLAIN}", pandas2ri.py2rpy(data))
    _assert_iv_stages_match_fixest(fit=fit, fit_r=fit_r)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml, fml_r",
    [
        ("Y ~ 0 + sw(X2, Z2) + [X1 ~ Z1]", "Y ~ 0 + sw(X2, Z2) | X1 ~ Z1"),
        ("Y ~ 0 + sw(X2, Z2) + [X1 ~ 1 + Z1]", "Y ~ 0 + sw(X2, Z2) | X1 ~ 1 + Z1"),
        ("Y ~ sw(X2, Z2) + [X1 ~ 0 + Z1]", "Y ~ sw(X2, Z2) | X1 ~ 0 + Z1"),
        ("Y ~ sw(X2 - 1, Z2) + [X1 ~ Z1]", "Y ~ sw(X2 - 1, Z2) | X1 ~ Z1"),
        ("Y ~ sw(0 + X2, Z2) + [X1 ~ Z1]", "Y ~ sw(0 + X2, Z2) | X1 ~ Z1"),
        ("Y ~ -1 + csw(X2, Z2) + [X1 ~ Z1]", "Y ~ -1 + csw(X2, Z2) | X1 ~ Z1"),
        (
            "Y ~ X2 - 1 + sw(Z2, f2) + [X1 ~ 0 + Z1]",
            "Y ~ X2 - 1 + sw(Z2, f2) | X1 ~ 0 + Z1",
        ),
        ("Y + Y2 ~ 0 + X2 + [X1 ~ 1 + Z1]", "c(Y, Y2) ~ 0 + X2 | X1 ~ 1 + Z1"),
        ("Y + Y2 ~ X2 + [X1 ~ 0 + Z1]", "c(Y, Y2) ~ X2 | X1 ~ 0 + Z1"),
        (
            "Y ~ 0 + X2 + [X1 ~ 1 + Z1] | sw(f1, f2)",
            "Y ~ 0 + X2 | sw(f1, f2) | X1 ~ 1 + Z1",
        ),
    ],
)
def test_iv_intercept_in_multiple_estimation_vs_fixest(fml, fml_r):
    """Multiple estimation yields fixest's models, in fixest's order."""
    data = get_data()
    fits = feols(fml, data=data, vcov="iid", fixef_rm="none").to_list()
    multi_r = _feols_r_iid(fml_r, pandas2ri.py2rpy(data))
    models_r = [
        ro.r("function(fits, i) fits[[i]]")(multi_r, i + 1)
        for i in range(int(ro.r("length")(multi_r)[0]))
    ]
    for model, model_r in zip(fits, models_r, strict=True):
        _assert_iv_stages_match_fixest(fit=model, fit_r=model_r)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml, fmls_r",
    [
        (
            "Y ~ 0 + X2 + [X1 ~ sw(Z1, 1 + Z2)]",
            ["Y ~ 0 + X2 | X1 ~ Z1", "Y ~ 0 + X2 | X1 ~ 1 + Z2"],
        ),
        (
            "Y ~ X2 + [X1 ~ sw(Z1, 0 + Z2)]",
            ["Y ~ X2 | X1 ~ Z1", "Y ~ X2 | X1 ~ 0 + Z2"],
        ),
        (
            "Y ~ X2 + [X1 ~ csw(Z1, Z2 - 1)]",
            ["Y ~ X2 | X1 ~ Z1", "Y ~ X2 | X1 ~ Z1 + Z2 - 1"],
        ),
        (
            "Y ~ 0 + X2 + [X1 ~ Z1 + sw0(Z2)]",
            ["Y ~ 0 + X2 | X1 ~ Z1", "Y ~ 0 + X2 | X1 ~ Z1 + Z2"],
        ),
        (
            "Y ~ X2 + [X1 ~ Z1 - 1 + sw0(Z2)]",
            ["Y ~ X2 | X1 ~ Z1", "Y ~ X2 | X1 ~ Z1 + Z2"],
        ),
        (
            "Y ~ 0 + X2 + sw([X1 ~ Z1 + 1], [X1 ~ Z2])",
            ["Y ~ 0 + X2 | X1 ~ Z1", "Y ~ 0 + X2 | X1 ~ Z2"],
        ),
        (
            "Y ~ X2 + sw([X1 ~ Z1 - 1], [X1 ~ Z2])",
            ["Y ~ X2 | X1 ~ Z1", "Y ~ X2 | X1 ~ Z2"],
        ),
    ],
)
def test_iv_intercept_in_instrument_steps_vs_fixest(fml, fmls_r):
    """Each step of the IV block keeps the main formula's intercept.

    fixest rejects multiple estimation inside the IV part, so each step is
    compared with a single fixest model.
    """
    data = get_data()
    fits = feols(fml, data=data, vcov="iid", fixef_rm="none").to_list()
    data_r = pandas2ri.py2rpy(data)
    for model, fml_r in zip(fits, fmls_r, strict=True):
        _assert_iv_stages_match_fixest(fit=model, fit_r=_feols_r_iid(fml_r, data_r))


def _iv_categorical_data():
    """Return the example data with a complete cross of factors `f` and `g`."""
    data = get_data()
    data["f"] = pd.Categorical(np.take(["a", "b", "c"], data.index % 3))
    data["g"] = pd.Categorical(np.take(["u", "v"], data.index // 3 % 2))
    return data


def _feols_r_iid(fml_r, data_r):
    return fixest.feols(
        ro.Formula(fml_r),
        data=data_r,
        vcov="iid",
        ssc=fixest.ssc(True, "nonnested", False, True, "min", "min"),
        fixef_rm="none",
    )


# Categorical IV coding that matches fixest. Each case maps a canonical formula
# to the R formula of every model it expands to, and states whether both
# first stages use the same named columns. The main formula decides the
# intercept of both stages, so the inner `0` of some formulas has no effect.
IV_CATEGORICAL_PARITY_CASES = [
    pytest.param(
        "Y ~ 1 + [X1 ~ i(f)]",
        ["Y ~ 1 | X1 ~ 0 + i(f)"],
        True,
        id="intercept-i",
    ),
    pytest.param(
        "Y ~ 1 + [X1 ~ C(f)]",
        ["Y ~ 1 | X1 ~ factor(f)"],
        True,
        id="intercept-C",
    ),
    pytest.param(
        "Y ~ C(g) + [X1 ~ i(f)]",
        ["Y ~ factor(g) | X1 ~ i(f)"],
        True,
        id="intercept-categorical-control",
    ),
    # The levels of `g` span the constant, so one level of `f` is redundant.
    # Which one is dropped depends on first-stage column priority.
    pytest.param(
        "Y ~ 0 + C(g) + [X1 ~ i(f)]",
        ["Y ~ 0 + factor(g) | X1 ~ i(f)"],
        False,
        id="no-intercept-categorical-control",
    ),
    pytest.param(
        "Y ~ 0 + X2 + [X1 ~ C(f)] | f2",
        ["Y ~ 0 + X2 | f2 | X1 ~ factor(f)"],
        True,
        id="fixed-effects",
    ),
    pytest.param(
        "Y ~ 1 + [X1 ~ i(f)] | csw0(f2)",
        ["Y ~ 1 | X1 ~ 0 + i(f)", "Y ~ 1 | f2 | X1 ~ 0 + i(f)"],
        True,
        id="multiple-estimation",
    ),
]


@pytest.mark.against_r_core
@pytest.mark.parametrize("fml, fmls_r, same_basis", IV_CATEGORICAL_PARITY_CASES)
def test_iv_categorical_coding_vs_fixest(fml, fmls_r, same_basis):
    data = _iv_categorical_data()
    fit = feols(fml, data=data, vcov="iid", fixef_rm="none")
    fits = fit.to_list() if len(fmls_r) > 1 else [fit]
    data_r = pandas2ri.py2rpy(data)
    for model, fml_r in zip(fits, fmls_r, strict=True):
        _assert_iv_stages_match_fixest(
            fit=model, fit_r=_feols_r_iid(fml_r, data_r), same_basis=same_basis
        )


@pytest.mark.against_r_core
@pytest.mark.parametrize("fixed_effects", IV_FIXED_EFFECTS, ids=IV_FIXED_EFFECT_IDS)
@pytest.mark.parametrize(
    "instrument, instrument_r", [("C(f)", "factor(f)"), ("i(f)", "i(f)")]
)
@pytest.mark.parametrize("block", IV_BLOCK_INTERCEPTS)
@pytest.mark.parametrize("main", IV_MAIN_INTERCEPTS)
def test_iv_categorical_intercept_spellings_vs_fixest(
    main, block, instrument, instrument_r, fixed_effects
):
    """The block's intercept never changes the coding of categorical instruments.

    Without an intercept or fixed effects, pyfixest keeps every level whatever
    the block says, so the R reference states the full-level instruments. An
    inner `0` can make fixest drop a different level, so the bases can differ.
    """
    keeps_every_level = main in IV_MAIN_WITHOUT_INTERCEPT and fixed_effects in {
        "",
        IV_SLOPE_ONLY,
    }
    if keeps_every_level:
        instruments_r = "0 + factor(f)"
    elif fixed_effects == IV_SLOPE_ONLY:
        # With slope-only effects, an inner `0` removes fixest's first-stage intercept.
        instruments_r = instrument_r
    else:
        instruments_r = block.format(instrument_r)
    data = _iv_categorical_data()
    data["slope"] = _iv_intercept_data()["slope"]
    fit = feols(
        f"Y ~ {main} + [X1 ~ {block.format(instrument)}]{fixed_effects}",
        data=data,
        vcov="iid",
        fixef_rm="none",
    )
    fit_r = _feols_r_iid(
        f"Y ~ {main}{fixed_effects} | X1 ~ {instruments_r}", pandas2ri.py2rpy(data)
    )
    _assert_iv_stages_match_fixest(fit=fit, fit_r=fit_r, same_basis=False)


# Intentional differences from fixest's default categorical IV coding; see
# "Categorical IV instruments without an intercept" in
# docs/developer/fixest-compatibility.md. Each case lists the default R formula,
# whose coding differs, and an explicit R formula with the full instrument space
# that pyfixest uses.
IV_CATEGORICAL_DIFFERENCE_CASES = [
    pytest.param(
        "Y ~ 0 + X2 + [X1 ~ i(f)]",
        "Y ~ 0 + X2 | X1 ~ i(f)",
        "Y ~ 0 + X2 | X1 ~ i(f, keep = c('a', 'b', 'c'))",
        id="no-intercept-i-instrument",
    ),
    pytest.param(
        "Y ~ 0 + X2 | X1 ~ i(f)",
        "Y ~ 0 + X2 | X1 ~ i(f)",
        "Y ~ 0 + X2 | X1 ~ i(f, keep = c('a', 'b', 'c'))",
        id="no-intercept-i-instrument-legacy",
    ),
    pytest.param(
        "Y ~ 0 + [X1 ~ C(f)]",
        "Y ~ 0 | X1 ~ factor(f)",
        "Y ~ 0 | X1 ~ 0 + factor(f)",
        id="no-intercept-C-instrument",
    ),
]


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml, fml_r_default, fml_r_reference", IV_CATEGORICAL_DIFFERENCE_CASES
)
def test_iv_categorical_coding_differences_from_fixest(
    fml, fml_r_default, fml_r_reference
):
    """Pyfixest keeps every instrument level that fixest's default omits."""
    data = _iv_categorical_data()
    fit = feols(fml, data=data, vcov="iid", fixef_rm="none")
    data_r = pandas2ri.py2rpy(data)
    _assert_iv_stages_match_fixest(fit=fit, fit_r=_feols_r_iid(fml_r_reference, data_r))

    default_r = _feols_r_iid(fml_r_default, data_r)
    first_stage_r = ro.r("function(fit) summary(fit, stage = 1)")(default_r)
    assert len(stats.coef(first_stage_r)) == len(fit.first_stage.model.coef()) - 1, (
        "fixest's default no longer omits exactly one instrument level"
    )
    endogenous_r = ro.r("function(fit) coef(fit)[['fit_X1']]")(default_r)[0]
    assert abs(fit.coef()["X1"] - endogenous_r) > 1e-3, (
        "fixest's default reduced instruments no longer change the estimate"
    )


@pytest.mark.against_r_core
@pytest.mark.parametrize("vcov", ["iid", "hetero"])
@pytest.mark.parametrize(
    "fml",
    ["Y ~ 0 + X2 | X1 ~ Z1 + Z2", "Y ~ 0 + X2 + [X1 ~ Z1 + Z2]"],
    ids=["pipe", "bracket"],
)
def test_weighted_no_intercept_iv_vs_fixest(fml, vcov):
    """Analytic weights preserve the absent intercept in both IV stages."""
    data = get_data()
    fit = feols(fml, data=data, weights="weights", vcov=vcov)
    fit_r = fixest.feols(
        ro.Formula("Y ~ 0 + X2 | X1 ~ Z1 + Z2"),
        data=pandas2ri.py2rpy(data),
        weights=ro.Formula("~weights"),
        vcov=vcov,
    )
    _assert_iv_stages_match_fixest(fit=fit, fit_r=fit_r)


def _fixest_name(name):
    """Return the `fixest` name of a pyfixest coefficient."""
    if name == "Intercept":
        return "(Intercept)"
    return re.sub(r"^C\((\w+)\)\[(?:T\.)?(.+)\]$", r"factor(\1)\2", name)


def _assert_iv_stages_match_fixest(fit, fit_r, same_basis=True):
    """Compare both IV stages and instrument inference against the R reference.

    Without `same_basis`, compare only quantities that do not depend on the
    first-stage basis: the intercept, the second stage, and first-stage
    residuals.
    """
    first_stage_r = ro.r("function(fit) summary(fit, stage = 1)")(fit_r)
    first_stage = fit.first_stage.model

    names_r = list(ro.r("function(fit) names(coef(fit))")(first_stage_r))
    has_intercept_r = "(Intercept)" in names_r
    assert ("Intercept" in fit.model_matrix.instruments.columns) == has_intercept_r
    assert ("Intercept" in first_stage.coef().index) == has_intercept_r
    second_stage_names_r = [
        name.removeprefix("fit_")
        for name in ro.r("function(fit) names(coef(fit))")(fit_r)
    ]
    coef = fit.coef().rename(_fixest_name)
    assert sorted(coef.index) == sorted(second_stage_names_r)
    np.testing.assert_allclose(
        coef[second_stage_names_r],
        np.asarray(stats.coef(fit_r)),
        rtol=0,
        atol=1e-8,
        err_msg="second-stage coefficients != fixest",
    )

    n_obs_r = int(stats.nobs(fit_r)[0])
    assert fit.sample_info.n_obs == n_obs_r, "second-stage n_obs != fixest"
    assert first_stage.sample_info.n_obs == n_obs_r, "first-stage n_obs != fixest"
    np.testing.assert_allclose(
        first_stage.resid()[::50],
        np.asarray(stats.resid(first_stage_r))[::50],
        rtol=0,
        atol=1e-8,
        err_msg="first-stage residuals != fixest",
    )
    if not same_basis:
        return

    np.testing.assert_allclose(
        fit.se().rename(_fixest_name)[second_stage_names_r],
        np.asarray(fixest.se(fit_r)),
        rtol=0,
        atol=1e-7,
        err_msg="second-stage standard errors != fixest",
    )
    first_stage_coef = first_stage.coef().rename(_fixest_name)
    assert sorted(first_stage_coef.index) == sorted(names_r), "coefnames differ"
    np.testing.assert_allclose(
        first_stage_coef[names_r],
        np.asarray(stats.coef(first_stage_r)),
        rtol=0,
        atol=1e-8,
        err_msg="first-stage coefficients != fixest",
    )
    np.testing.assert_allclose(
        first_stage.se().rename(_fixest_name)[names_r],
        np.asarray(fixest.se(first_stage_r)),
        rtol=0,
        atol=1e-7,
        err_msg="first-stage standard errors != fixest",
    )
    # fixest's `ivwald` is the Wald test of the excluded instruments under the
    # first stage's covariance, the statistic pyfixest reports as `f_stat`. It
    # is O(100-1000) here, so it is compared on a relative scale.
    ivwald_r = ro.r("function(fit) fixest::fitstat(fit, 'ivwald')[[1]]$stat")(fit_r)
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat,
        np.asarray(ivwald_r)[0],
        rtol=1e-8,
        err_msg="first-stage F statistic != fixest ivwald",
    )


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "formula, reference_formula, weights",
    [
        ("Y ~ X1 + X2_hat | X2 ~ Z1", "Y ~ X1 + X2_hat | X2 ~ Z1", None),
        ("Y ~ X1 + X2_hat + X2 + [X2 ~ Z1]", "Y ~ X1 + X2_hat | X2 ~ Z1", None),
        ("Y ~ [X2 ~ Z1] + X1 + X2_hat + X2", "Y ~ X1 + X2_hat | X2 ~ Z1", None),
        ("Y ~ X1 + X2_hat + [X2:Z2 ~ Z1]", "Y ~ X1 + X2_hat | X2:Z2 ~ Z1", None),
        (
            "Y ~ X1 + X2_hat + X2 + [X2 ~ Z1] | f1",
            "Y ~ X1 + X2_hat | f1 | X2 ~ Z1",
            "weights",
        ),
        (
            "Y ~ X1 + X2_hat + [X2:Z2 ~ Z1] | f1",
            "Y ~ X1 + X2_hat | f1 | X2:Z2 ~ Z1",
            "weights",
        ),
    ],
    ids=[
        "pipe",
        "covariate-before-block",
        "covariate-after-block",
        "interacted-endogenous",
        "weighted-fe",
        "weighted-fe-interacted-endogenous",
    ],
)
def test_iv_generated_name_collision_against_fixest(
    formula, reference_formula, weights
):
    """User covariates survive placeholder names and redundant endogenous terms."""
    data = get_data().dropna().assign(X2_hat=lambda frame: frame.Z2)
    fit = feols(formula, data=data, weights=weights, vcov="iid")
    reference = fixest.feols(
        ro.Formula(reference_formula),
        data=pandas2ri.py2rpy(data),
        weights=ro.NULL if weights is None else ro.Formula(f"~{weights}"),
        vcov="iid",
    )
    first_stage_r = ro.r("function(fit) summary(fit, stage = 1)")(reference)
    for model, model_r in (
        (fit, reference),
        (fit.first_stage.model, first_stage_r),
    ):
        assert "X2_hat" in model.coef().index
        names_r = list(ro.r("function(fit) names(coef(fit))")(model_r))
        names = [
            column.removeprefix("fit_").replace("(Intercept)", "Intercept")
            for column in names_r
        ]
        assert sorted(model.coef().index) == sorted(names)
        np.testing.assert_allclose(
            model.coef()[names], stats.coef(model_r), rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            model.se()[names], fixest.se(model_r), rtol=0, atol=1e-7
        )


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "formula, reference_formula",
    [
        ("Y ~ I(X1**2) + [X1 ~ Z1]", "Y ~ I(X1^2) | X1 ~ Z1"),
        ("Y ~ X1 + [I(X1**2) ~ Z1]", "Y ~ X1 | I(X1^2) ~ Z1"),
        ("Y ~ X1 + [X2 ~ Z1 + I(X1**2)]", "Y ~ X1 | X2 ~ Z1 + I(X1^2)"),
        ("Y ~ X1 + [X2 ~ Z1 + Z1:X1]", "Y ~ X1 | X2 ~ Z1 + Z1:X1"),
        ("Y ~ X1 + [X2 ~ Z1 + X1]", "Y ~ X1 | X2 ~ Z1 + X1"),
    ],
)
@pytest.mark.parametrize("weights, fixed_effects", [(None, ""), ("weights", "f1")])
def test_iv_transformed_terms_against_fixest(
    formula, reference_formula, weights, fixed_effects
):
    """Numerically valid transformations and redundant instruments are allowed."""
    data = get_data().dropna()
    if fixed_effects:
        formula += f" | {fixed_effects}"
        reference_formula = reference_formula.replace(
            " | ", f" | {fixed_effects} | ", 1
        )
    fit = feols(formula, data=data, weights=weights, vcov="iid")
    reference = fixest.feols(
        ro.Formula(reference_formula),
        data=pandas2ri.py2rpy(data),
        weights=ro.NULL if weights is None else ro.Formula("~weights"),
        vcov="iid",
    )
    names_r = list(ro.r("function(fit) names(coef(fit))")(reference))
    names = [
        name.removeprefix("fit_")
        .replace("(Intercept)", "Intercept")
        .replace("I(I(X1^2))", "I(X1 ** 2)")
        for name in names_r
    ]
    assert sorted(fit.coef().index) == sorted(names)
    assert fit.sample_info.n_obs == int(stats.nobs(reference)[0])
    np.testing.assert_allclose(
        fit.coef()[names],
        stats.coef(reference),
        rtol=0,
        atol=1e-8,
        err_msg="IV transformed-term coefficients != fixest",
    )
    np.testing.assert_allclose(
        fit.se()[names],
        fixest.se(reference),
        rtol=0,
        atol=1e-7,
        err_msg="IV transformed-term standard errors != fixest",
    )


@pytest.mark.parametrize(
    "fml, reference_fml",
    [
        ("Y ~ X1 + [X2 ~ center(X1) + Z2]", "Y ~ X1 + [X2 ~ Z2]"),
        # The control has a higher degree than the instrument; with fixed
        # effects the controls are also rebuilt without the intercept.
        ("Y ~ X1:Z1 + [X2 ~ I(X1 * Z1) + Z2] | f1", "Y ~ X1:Z1 + [X2 ~ Z2] | f1"),
    ],
)
def test_iv_redundant_instruments_match_omitted_terms(fml, reference_fml):
    """Redundant instruments add no identifying variation, even under another name."""
    data = get_data().dropna()
    fit = feols(fml, data=data)
    reference = feols(reference_fml, data=data)

    assert list(fit.coef().index) == list(reference.coef().index)
    np.testing.assert_allclose(
        fit.coef(), reference.coef(), rtol=1e-12, err_msg="IV coefficients"
    )
    np.testing.assert_allclose(
        fit.se(), reference.se(), rtol=1e-12, err_msg="IV standard errors"
    )
    # fixest 0.14.2 counts the redundant instrument in the first-stage tests'
    # numerator degrees of freedom; see docs/developer/fixest-compatibility.md.
    assert fit.first_stage.instruments == ("Z2",)
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat,
        reference.first_stage.diagnostics.f_stat,
        rtol=1e-12,
        err_msg="first-stage F statistic",
    )
    np.testing.assert_allclose(
        fit.eff_F(),
        reference.eff_F(),
        rtol=1e-12,
        err_msg="effective F statistic",
    )


@pytest.mark.parametrize("fixed_effect, scale", [("g", 6), ("h", 5)])
def test_first_stage_keeps_the_instruments_of_the_second_stage(fixed_effect, scale):
    """The stages agree on a nearly redundant instrument on a hard panel.

    Demeaned, `w` equals `z` up to the tolerance of the demeaner. The default
    demeaner builds an additive preconditioner for these fixed effects.
    """
    row = np.arange(25_000)
    data = pd.DataFrame(
        np.random.default_rng(42).normal(size=(len(row), 4)),
        columns=["v", "x", "u", "a"],
    ).assign(f=row // 10, g=row % 10, h=row % 109)
    data["y"] = data["x"] + data["v"]
    data["z"] = scale * (data["x"] + data["u"])
    data["w"] = data["z"] + scale * np.sin(data[fixed_effect])

    first_stage = feols("y ~ a + [x ~ z + w] | f + g + h", data).first_stage

    assert [*first_stage.model.coef().index] == ["a", *first_stage.instruments]


@pytest.mark.parametrize(
    "fml", ["Y ~ 0 + C(g) + [X1 ~ i(f)]", "Y ~ 0 + C(g) + [X1 ~ C(f)]"]
)
def test_first_stage_f_conditions_on_controls(fml):
    """The first-stage F tests the instruments given every control direction.

    The levels of `g` span the constant, so `f` adds two restrictions in every
    equivalent first-stage basis: all `f` levels via `i(f)`, or the full-rank
    `C(f)` encoding.
    """
    data = get_data()
    data["f"] = pd.Categorical(np.take(["a", "b", "c"], data.index % 3))
    data["g"] = pd.Categorical(np.take(["u", "v"], data.index // 3 % 2))
    fit = feols(fml, data=data)
    sample = data.drop(index=list(fit.sample_info.dropped_row_index))
    # Compute the iid partial F test from independent least-squares fits.
    controls = np.column_stack([sample["g"] == level for level in ("u", "v")])
    instruments = np.column_stack([sample["f"] == level for level in ("a", "b", "c")])
    unrestricted = np.column_stack((controls, instruments)).astype(float)
    controls = controls.astype(float)
    response = sample["X1"].to_numpy()
    residual_restricted = (
        response - controls @ np.linalg.lstsq(controls, response, rcond=None)[0]
    )
    residual_unrestricted = (
        response - unrestricted @ np.linalg.lstsq(unrestricted, response, rcond=None)[0]
    )
    ssr_restricted = residual_restricted @ residual_restricted
    ssr_unrestricted = residual_unrestricted @ residual_unrestricted
    rank_restricted = np.linalg.matrix_rank(controls)
    rank_unrestricted = np.linalg.matrix_rank(unrestricted)
    restrictions = rank_unrestricted - rank_restricted
    statistic = ((ssr_restricted - ssr_unrestricted) / restrictions) / (
        ssr_unrestricted / (len(sample) - rank_unrestricted)
    )

    assert len(fit.first_stage.instruments) == restrictions == 2
    # Both sides solve the same well-conditioned least-squares problem; only
    # accumulation order differs.
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat,
        statistic,
        rtol=1e-8,
        err_msg="first-stage F statistic != NumPy partial F test",
    )


@pytest.mark.parametrize(
    "fml, fml_precomputed",
    [
        ("y ~ 1 + [x ~ I(center(z) ** 2)]", "y ~ 1 + [x ~ z_centered_sq]"),
        ("y ~ I(center(w) ** 2) + [x ~ z]", "y ~ w_centered_sq + [x ~ z]"),
        ("y ~ 1 + [x ~ z.shift(1)]", "y ~ 1 + [x ~ z_lag]"),
    ],
    ids=["instrument", "control", "lag"],
)
def test_first_stage_uses_terms_evaluated_on_all_rows(fml, fml_precomputed):
    """Both stages use the values a term takes on every row of the data.

    `center()` and `shift()` see the rows with a missing dependent variable,
    so evaluating them on the estimation sample alone gives other values.
    """
    rng = np.random.default_rng(42)
    z, w, eps, u = rng.normal(size=(4, 500))
    data = pd.DataFrame({"z": z, "w": w, "z_lag": pd.Series(z).shift(1)})
    data["x"] = z**2 + w**2 + 0.5 * data["z_lag"].fillna(0) + eps
    data["y"] = data["x"] + u
    data.loc[z + w < 0, "y"] = np.nan
    data["z_centered_sq"] = (z - z.mean()) ** 2
    data["w_centered_sq"] = (w - w.mean()) ** 2

    fit = feols(fml, data=data, vcov="iid")
    reference = feols(fml_precomputed, data=data, vcov="iid")

    np.testing.assert_allclose(
        fit.first_stage.model.coef().to_numpy(),
        reference.first_stage.model.coef().to_numpy(),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        fit.first_stage.diagnostics.f_stat,
        reference.first_stage.diagnostics.f_stat,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ C(g) + [X1 ~ Z1]",
        "i(d, ref='no') ~ X2 + [X1 ~ Z1 + i(d, ref='no')]",
    ],
    ids=["control", "outcome"],
)
def test_first_stage_predicts_with_the_levels_of_a_shared_factor(fml):
    """A single row of new data is encoded with the levels the fit saw."""
    data = get_data().dropna().reset_index(drop=True)
    data["g"] = np.take(["a", "b", "c"], data.index % 3)
    data["d"] = np.take(["no", "yes"], data.index % 2)
    first_stage = feols(fml, data=data).first_stage.model

    np.testing.assert_allclose(
        first_stage.predict(newdata=data.iloc[[1]]),
        first_stage.predict()[[1]],
        rtol=1e-12,
    )


def test_first_stage_keeps_the_levels_of_a_factor_with_a_varying_slope():
    """An instrument that is also a varying slope keeps its `i()` columns."""
    data = get_data().dropna().reset_index(drop=True)
    data["d"] = np.take(["no", "yes"], data.index % 2)
    fit = feols("Y ~ X2 + [X1 ~ Z1 + i(d, ref='no')] | f1[i(d, ref='no')]", data)

    assert fit.first_stage.model.model.interacted_covariates == ("d::yes",)


def test_first_stage_prediction_ignores_factors_outside_its_design():
    """A new level of a factor the first stage does not use leaves it unchanged."""
    data = get_data().dropna().reset_index(drop=True)
    data["d"] = np.take(["no", "yes"], data.index % 2)
    first_stage = feols("Y ~ X2 + [i(d, X1, ref='no') ~ Z1]", data).first_stage.model
    newdata = data.iloc[[0, 1]].assign(d="new")

    np.testing.assert_allclose(
        first_stage.predict(newdata=newdata),
        first_stage.predict(newdata=data.iloc[[0, 1]]),
    )


@pytest.mark.parametrize("seed", [293, 912])
@pytest.mark.parametrize("sd", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("has_weight", [0.0, 1.0])
@pytest.mark.parametrize("adj_vcov", [0.0, 1.0, 2.0, 3.0, 4.0])
def test_1st_stage_iv(seed, sd, has_weight, adj_vcov):
    # Test 1st stage regression result in 2SLS estimator.
    rng = np.random.default_rng(seed)
    data = get_data().dropna()
    data["Z1"] = data["Z1"] + rng.normal(0, sd, size=len(data))

    # Compute test statistics of IV and OLS respectively

    weight_detail = "weights" if has_weight == 1.0 else None

    if adj_vcov == 0.0:
        vcov_detail = {"CRV1": "f1"}
    elif adj_vcov == 1.0:
        vcov_detail = "iid"
    elif adj_vcov == 2.0:
        vcov_detail = "hetero"
    elif adj_vcov == 3.0:
        vcov_detail = "HC1"
    elif adj_vcov == 4.0:
        vcov_detail = None

    fit_iv = feols(
        "Y ~ 1 | f1 | X1 ~ Z1 ", vcov=vcov_detail, data=data, weights=weight_detail
    )
    fit_ols = feols("X1 ~  Z1 | f1", vcov=vcov_detail, data=data, weights=weight_detail)

    wald_ols = fit_ols.wald_test()

    first_stage = fit_iv.first_stage
    _pi_hat_iv = first_stage.coefficients
    _X_hat_iv = first_stage.fitted_values
    _v_hat_iv = first_stage.residuals
    _F_stat_iv = first_stage.diagnostics.f_stat
    _F_pval_iv = first_stage.diagnostics.p_value

    _pi_hat_ols = fit_ols._beta_hat
    _X_hat_ols = fit_ols.within_data.design @ fit_ols._beta_hat
    _v_hat_ols = fit_ols._u_hat
    _F_stat_ols = wald_ols.f_statistic
    _F_pval_ols = wald_ols.pvalue

    # Assert that the parameter estimates and predicted values are c
    # lose between IV and OLS
    np.testing.assert_allclose(
        _pi_hat_iv,
        _pi_hat_ols,
        rtol=1e-5,
        atol=1e-8,
        err_msg="First stage coefficient estimate mismatch between IV and OLS",
    )

    np.testing.assert_allclose(
        _X_hat_iv,
        _X_hat_ols,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Predicted X values mismatch in first stage between IV and OLS",
    )

    np.testing.assert_allclose(
        _v_hat_iv,
        _v_hat_ols,
        rtol=1e-5,
        atol=1e-8,
        err_msg="Residuals mismatch in first stage between IV and OLS",
    )

    np.testing.assert_allclose(
        _F_stat_iv,
        _F_stat_ols,
        rtol=1e-5,
        atol=1e-8,
        err_msg="F-Stats mismatch in first stage between IV and OLS",
    )

    np.testing.assert_allclose(
        _F_pval_iv,
        _F_pval_ols,
        rtol=1e-5,
        atol=1e-8,
        err_msg="F-Stats p-value mismatch in first stage between IV and OLS",
    )


@pytest.mark.parametrize("weights_type", ["aweights", "fweights"])
@pytest.mark.parametrize("k_adj", [True, False])
def test_iv_diag_does_not_relabel_vcov_type(weights_type, k_adj):
    # The effective F stat uses heteroskedasticity-robust first-stage inference,
    # but neither the outer model nor the retained first stage should change.
    data = get_data()
    if weights_type == "fweights":
        data["weights"] = np.maximum(1, np.rint(data["weights"])).astype(int)

    fit_iid = feols(
        "Y ~ X2 + [X1 ~ Z1 + Z2]",
        data=data,
        weights="weights",
        weights_type=weights_type,
        vcov="iid",
        ssc=ssc(k_adj=k_adj),
    )
    vcov_type_detail_before = fit_iid.variance_covariance.spec.vcov_type_detail
    se_before = fit_iid.se().copy()
    first_stage_model = fit_iid.first_stage.model
    first_stage_vcov_before = first_stage_model.variance_covariance
    first_stage_se_before = first_stage_model.se().copy()
    first_stage_f_before = fit_iid.first_stage.diagnostics.f_stat
    first_stage_p_value_before = fit_iid.first_stage.diagnostics.p_value

    reference_first_stage = copy.deepcopy(first_stage_model)
    reference_first_stage.vcov("hetero")

    eff_f_iid = fit_iid.eff_F()

    assert vcov_type_detail_before == "iid"
    assert fit_iid.variance_covariance.spec.vcov_type_detail == "iid", (
        "eff_F() relabelled the main model's covariance type"
    )
    np.testing.assert_allclose(
        fit_iid.se(),
        se_before,
        rtol=1e-12,
        atol=1e-12,
        err_msg="eff_F() changed the main model's standard errors",
    )
    assert fit_iid.first_stage.model.variance_covariance is first_stage_vcov_before
    np.testing.assert_allclose(first_stage_model.se(), first_stage_se_before)
    assert fit_iid.first_stage.diagnostics.f_stat == first_stage_f_before
    assert fit_iid.first_stage.diagnostics.p_value == first_stage_p_value_before
    assert np.isfinite(eff_f_iid)

    instruments = list(fit_iid.first_stage.instruments)
    iv_positions = [
        list(first_stage_model._coefnames).index(instrument)
        for instrument in instruments
    ]
    Z = reference_first_stage.within_data.design[:, iv_positions]
    observation_weights = reference_first_stage.observation_weights.values
    Q_zz = (
        Z.T @ Z
        if observation_weights is None
        else Z.T @ (observation_weights[:, None] * Z)
    )
    pi_hat = np.array(reference_first_stage.coef()[instruments])
    Sigma = reference_first_stage.variance_covariance.vcov[
        np.ix_(iv_positions, iv_positions)
    ]
    expected_eff_f = (pi_hat.T @ Q_zz @ pi_hat) / np.sum(np.diag(Sigma @ Q_zz))
    np.testing.assert_allclose(eff_f_iid, expected_eff_f)

    # The effective F is computed from the heteroskedasticity-robust first
    # stage, so it does not depend on the outer model's covariance type.
    fit_hetero = feols(
        "Y ~ X2 + [X1 ~ Z1 + Z2]",
        data=data,
        weights="weights",
        weights_type=weights_type,
        vcov="hetero",
        ssc=ssc(k_adj=k_adj),
    )
    np.testing.assert_allclose(
        eff_f_iid,
        fit_hetero.eff_F(),
        rtol=1e-10,
        atol=1e-10,
        err_msg="Effective F differs between iid and hetero specifications",
    )


def test_eff_f_does_not_require_stored_data():
    # Since eff_F() no longer refits the first stage to switch its covariance,
    # it does not need the raw data retained for an iid-vcov fit.
    data = get_data()
    fit_iid = feols("Y ~ X2 + [X1 ~ Z1 + Z2]", data=data, vcov="iid", store_data=False)
    assert np.isfinite(fit_iid.eff_F())


def test_effective_f_is_returned_and_never_stored():
    fit = feols("Y ~ X1 + [X2 ~ Z1]", data=get_data(), vcov="hetero")
    first_stage = fit.first_stage

    assert np.isfinite(fit.eff_F())
    assert fit.first_stage is first_stage
    with pytest.raises(AttributeError, match=r"use `fit\.eff_F\(\)`"):
        _ = first_stage.diagnostics.eff_f
