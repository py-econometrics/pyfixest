import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import pyfixest as pf
from pyfixest.errors import NonConvergenceError
from pyfixest.estimation.internals import fit_glm_ as fit_glm_module
from pyfixest.estimation.internals.families import POISSON


def check_absolute_diff(x1, x2, tol, msg=None):
    "Check for absolute differences."
    if isinstance(x1, (int, float)):
        x1 = np.array([x1])
    if isinstance(x2, (int, float)):
        x2 = np.array([x2])
        msg = "" if msg is None else msg

    # handle nan values
    nan_mask_x1 = np.isnan(x1)
    nan_mask_x2 = np.isnan(x2)

    if not np.array_equal(nan_mask_x1, nan_mask_x2):
        raise AssertionError(f"{msg}: NaN positions do not match")

    valid_mask = ~nan_mask_x1  # Mask for non-NaN elements (same for x1 and x2)
    assert np.all(np.abs(x1[valid_mask] - x2[valid_mask]) < tol), msg


fml_list = [
    ("Y ~ X1 + X2 + C(f1)", "Y ~ X1 + X2 | f1"),
    ("Y ~ X1 + X2 + C(f1) + C(f2)", "Y ~ X1 + X2 | f1 + f2"),
]

fml_ols_vs_gaussian = ["Y ~ X1", "Y ~ X1 + C(f1)", "Y ~ X1 * X2", "Y ~ X1 | f1"]


@pytest.mark.parametrize("family", ["gaussian", "logit", "probit", "poisson"])
def test_glm_keeps_formula_observation_and_working_domains_distinct(family):
    """Retain formula inputs and observation weights beside final IWLS state."""
    rng = np.random.default_rng(918273)
    n_groups = 12
    group_size = 15
    n_obs = n_groups * group_size
    fixed_effect = np.repeat(np.arange(n_groups), group_size)
    covariate = rng.normal(size=n_obs)
    linear_predictor = -0.2 + 0.7 * covariate + 0.05 * fixed_effect

    if family == "gaussian":
        response = linear_predictor + rng.normal(scale=0.5, size=n_obs)
    elif family == "poisson":
        # Strict positivity prevents a group from being removed for separation.
        response = rng.poisson(np.exp(linear_predictor)) + 1
    else:
        probability = 1 / (1 + np.exp(-linear_predictor))
        response = rng.binomial(1, probability)

    observation_weights = np.linspace(0.5, 2.0, n_obs)
    data = pd.DataFrame(
        {
            "y": response,
            "x": covariate,
            "fe": fixed_effect,
            "weight": observation_weights,
        }
    )
    fit = pf.feglm(
        "y ~ x | fe",
        data=data,
        family=family,
        weights="weight",
        vcov="hetero",
        separation_check=[],
        iwls_tol=1e-10,
    )

    assert isinstance(fit.model_matrix.dependent, pd.DataFrame)
    assert isinstance(fit.model_matrix.independent, pd.DataFrame)
    assert isinstance(fit.model_matrix.fixed_effects, pd.DataFrame)
    np.testing.assert_allclose(fit.observation_weights.values, observation_weights)

    working = fit.working_state
    assert not hasattr(working, "sqrt_working_weights")
    assert not hasattr(working, "design_solver")
    assert not hasattr(working, "response_solver")

    np.testing.assert_allclose(fit.resid("response"), working.response_residuals)
    np.testing.assert_allclose(fit.resid("working"), working.working_residuals)
    np.testing.assert_allclose(
        fit.sandwich.scores,
        working.design_within
        * (working.working_weights * working.working_residuals)[:, None],
    )
    expected_hessian = working.design_within.T @ (
        working.working_weights[:, None] * working.design_within
    )
    np.testing.assert_allclose(fit.sandwich.hessian, expected_hessian)

    for group in np.unique(fixed_effect):
        group_rows = fixed_effect == group
        group_weights = working.working_weights[group_rows]
        np.testing.assert_allclose(
            group_weights @ working.design_within[group_rows],
            0,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            group_weights @ working.working_response_within[group_rows],
            0,
            atol=1e-8,
        )

    if family == "gaussian":
        np.testing.assert_allclose(working.working_weights, observation_weights)
    else:
        assert not np.allclose(working.working_weights, observation_weights)


@pytest.mark.parametrize("fml", fml_ols_vs_gaussian)
@pytest.mark.parametrize("inference", ["iid", "hetero", {"CRV1": "f1"}])
@pytest.mark.parametrize("dropna", [True])
@pytest.mark.parametrize("weights", [None, "weights"])
def test_ols_vs_gaussian_glm(fml, inference, dropna, weights):
    data = pf.get_data()
    if dropna:
        data = data.dropna()

    # Zero and strictly negative FE groups are valid Gaussian observations.
    groups = data.f1.unique()
    data.loc[data.f1 == groups[0], "Y"] = 0
    data.loc[data.f1 == groups[1], "Y"] = -1

    fit_ols = pf.feols(fml=fml, data=data, vcov=inference, weights=weights)
    fit_gaussian = pf.feglm(
        fml=fml,
        data=data,
        family="gaussian",
        vcov=inference,
        weights=weights,
    )

    assert fit_gaussian.sample_info.n_obs == fit_ols.sample_info.n_obs

    check_absolute_diff(
        fit_ols.coef().xs("X1"), fit_gaussian.coef().xs("X1"), tol=1e-10
    )
    if weights is None:
        assert fit_ols.observation_weights.values is None
        assert fit_gaussian.observation_weights.values is None
    else:
        check_absolute_diff(
            fit_ols.observation_weights.values[0:5],
            fit_gaussian.observation_weights.values[0:5],
            tol=1e-10,
        )
    check_absolute_diff(
        fit_ols._u_hat[0:5],
        fit_gaussian.working_state.working_residuals[0:5],
        tol=1e-10,
    )
    check_absolute_diff(
        fit_ols.sandwich.scores[0, :], fit_gaussian.sandwich.scores[0, :], tol=1e-10
    )

    if inference == "iid":
        # iid inference different: follows iid-glm; just the bread and not bread x sigma2
        scaling_factor = (
            fit_ols.variance_covariance.vcov[0, 0]
            / fit_gaussian.variance_covariance.vcov[0, 0]
        )
        # Check that all elements follow the same scaling
        check_absolute_diff(
            fit_ols.variance_covariance.vcov,
            scaling_factor * fit_gaussian.variance_covariance.vcov,
            tol=1e-10,
        )
    else:
        check_absolute_diff(
            fit_ols.variance_covariance.vcov,
            fit_gaussian.variance_covariance.vcov,
            tol=1e-10,
        )


@pytest.mark.parametrize("fml", fml_list)
@pytest.mark.parametrize("family", ["gaussian", "logit", "probit"])
def test_glm_fe_vs_onehot(fml, family):
    """
    Test that GLM with fixed effects produces the same coefficients and SEs
    as GLM with one-hot encoded fixed effects (C(fe) syntax).
    """
    data = pf.get_data()
    if family in ["logit", "probit"]:
        data["Y"] = np.where(data["Y"] > 0, 1, 0)

    fml_onehot, fml_fe = fml

    fit_onehot = pf.feglm(
        fml=fml_onehot, data=data, family=family, ssc=pf.ssc(k_adj=False, G_adj=False)
    )
    fit_fe = pf.feglm(
        fml=fml_fe, data=data, family=family, ssc=pf.ssc(k_adj=False, G_adj=False)
    )

    for coef_name in ["X1", "X2"]:
        check_absolute_diff(
            fit_onehot.coef().xs(coef_name),
            fit_fe.coef().xs(coef_name),
            1e-08,
            f"Coef {coef_name} mismatch for fml={fml} and family={family}",
        )
        check_absolute_diff(
            fit_onehot.se().xs(coef_name),
            fit_fe.se().xs(coef_name),
            1e-08,
            f"SE {coef_name} mismatch for fml={fml} and family={family}",
        )


def test_step_halving_forces_follow_up_wls(monkeypatch):
    """Do not declare convergence immediately after accepting a shortened step."""
    x = np.linspace(-1.0, 1.0, 30)
    X = np.column_stack([np.ones_like(x), x])
    Y = np.array(
        [
            0,
            1,
            0,
            2,
            1,
            3,
            0,
            2,
            1,
            4,
            2,
            3,
            1,
            2,
            4,
            5,
            3,
            4,
            2,
            6,
            4,
            5,
            3,
            7,
            4,
            6,
            5,
            8,
            6,
            9,
        ],
        dtype=float,
    )

    demean_calls = 0

    def _identity_demean(v, X, weights, tol):
        nonlocal demean_calls
        demean_calls += 1
        return v, X

    step_calls = 0

    def _fake_step_halving(
        family,
        y_flat,
        eta,
        eta_new,
        mu_new,
        deviance,
        deviance_new,
        tol,
        weights,
        step_halving_tol=1e-12,
        *,
        iteration,
    ):
        nonlocal step_calls
        step_calls += 1
        assert iteration == step_calls + 1
        if step_calls == 1:
            eta_accepted = eta + 0.5 * (eta_new - eta)
            mu_accepted = family.inv_link(eta_accepted)
            return eta_accepted, mu_accepted, deviance - 1e-12, True
        return eta_new, mu_new, deviance - 1e-12, False

    monkeypatch.setattr(fit_glm_module, "_step_halving", _fake_step_halving)

    fit_glm_module.fit_glm_irls(
        X=X,
        Y=Y,
        family=POISSON,
        demean=_identity_demean,
        coefnames=["Intercept", "X"],
        collin_tol=1e-9,
        accelerate=False,
        maxiter=3,
        tol=1e-8,
    )

    assert step_calls == 2
    # Three IWLS solves, plus the final pass that evaluates the working state at
    # the reported fitted mean.
    assert demean_calls == 4
    assert X.flags.writeable
    assert Y.flags.writeable


def test_glm_raises_after_iwls_maxiter_without_convergence():
    """Exhausting maxiter should not return a silently unconverged fit."""
    x = np.linspace(-1.0, 1.0, 30)
    X = np.column_stack([np.ones_like(x), x])
    Y = np.array(
        [
            0,
            1,
            0,
            2,
            1,
            3,
            0,
            2,
            1,
            4,
            2,
            3,
            1,
            2,
            4,
            5,
            3,
            4,
            2,
            6,
            4,
            5,
            3,
            7,
            4,
            6,
            5,
            8,
            6,
            9,
        ],
        dtype=float,
    )

    def _identity_demean(v, X, weights, tol):
        return v, X

    with pytest.raises(
        NonConvergenceError, match="did not converge within iwls_maxiter=1"
    ):
        fit_glm_module.fit_glm_irls(
            X=X,
            Y=Y,
            family=POISSON,
            demean=_identity_demean,
            coefnames=["Intercept", "X"],
            collin_tol=1e-9,
            accelerate=False,
            maxiter=1,
            tol=1e-14,
        )


@pytest.mark.parametrize("family", ["gaussian", "logit", "probit"])
def test_glm_resid_types(family):
    """`resid()` is the response residual; `working` divides it by dmu/deta.

    The response residual is compared with `fixest` in
    `tests/test_predict_resid_fixef.py`; this pins the relationship between the
    two types, which `residuals.fixest` cannot express.
    """
    data = pf.get_data(model="Fepois").dropna()
    data["Y_bin"] = (data["Y"] > 0).astype(int)
    binomial = family in ("logit", "probit")
    fml = "Y_bin ~ X1 + X2 | f1" if binomial else "Y ~ X1 + X2 | f1"

    mod = pf.feglm(fml=fml, data=data, family=family, iwls_tol=1e-10, iwls_maxiter=100)

    response = mod.resid()
    working = mod.resid(type="working")
    mu = mod.predict(type="response")
    eta = mod.predict(type="link")
    if family == "logit":
        dmu_deta = mu * (1 - mu)
    elif family == "probit":
        dmu_deta = norm.pdf(eta)
    else:
        dmu_deta = np.ones_like(mu)

    # The working state is evaluated at the reported mu, so the identity holds to
    # the tolerance of the fixed-effect demeaning, far tighter than the factor
    # of two to five that separates the two residual types.
    np.testing.assert_allclose(
        working * dmu_deta,
        response,
        rtol=1e-05,
        atol=1e-08,
        err_msg=f"{family} working residual is not the response residual / dmu_deta",
    )
    if not binomial:
        check_absolute_diff(
            working, response, 1e-12, "gaussian residual types should coincide"
        )

    with pytest.raises(ValueError, match="type must be one of 'response' or 'working'"):
        mod.resid(type="deviance")


@pytest.mark.parametrize("family", ["poisson", "logit"])
def test_glm_sandwich_is_evaluated_at_the_reported_mean(family):
    """The covariance is the sandwich at the reported fitted mean (GH 2006).

    IWLS used to keep the working weights and design of the iterate before the
    last update, so the covariance trailed the reported fit by one step, a
    relative error of about 2e-5 in the variance here at the default iwls_tol.
    The reference projects x off the fixed effects with weights V(mu) at the
    reported mu, independently of pyfixest's working state; with a canonical
    link the score is x_within * (y - mu) and the Hessian x_within' V x_within.
    """
    rng = np.random.default_rng(42)
    n = 400
    a = np.arange(n) % 10
    b = (np.arange(n) // 10) % 10
    x = rng.normal(size=n)
    index = 0.4 + 0.3 * x + np.sin(a) / 2 + np.cos(b) / 3
    if family == "poisson":
        y = np.exp(index) * rng.gamma(2, 0.5, n)
    else:
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(index - 0.8)))).astype(float)
    data = pd.DataFrame({"y": y, "x": x, "a": a, "b": b})
    no_adjustment = pf.ssc(k_adj=False, G_adj=False)

    fits = {
        vcov: pf.feglm(
            "y ~ x | a + b", data, family=family, vcov=vcov, ssc=no_adjustment
        )
        for vcov in ("iid", "hetero")
    }
    mu = np.asarray(fits["hetero"].predict(type="response"))
    variance = mu if family == "poisson" else mu * (1 - mu)
    np.testing.assert_allclose(
        fits["hetero"].working_state.working_weights, variance, rtol=1e-12
    )

    dummies = np.column_stack(
        [pd.get_dummies(a, dtype=float), pd.get_dummies(b, dtype=float)]
    )
    root_v = np.sqrt(variance)
    projection = np.linalg.lstsq(dummies * root_v[:, None], x * root_v, rcond=None)[0]
    x_within = x - dummies @ projection
    hessian = x_within @ (variance * x_within)
    np.testing.assert_allclose(fits["iid"]._vcov[0, 0], 1 / hessian, rtol=1e-6)
    np.testing.assert_allclose(
        fits["hetero"]._vcov[0, 0],
        np.sum((x_within * (y - mu)) ** 2) / hessian**2,
        rtol=1e-6,
    )
