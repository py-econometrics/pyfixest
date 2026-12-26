import numpy as np
import pytest
import rpy2.robjects as ro
from rpy2.robjects.packages import importr

import pyfixest as pf
from pyfixest.estimation import feols
from pyfixest.estimation.post_estimation.savi import _savi_confidence_radius
from pyfixest.utils.check_r_install import check_r_install
from pyfixest.utils.utils import ssc

_HAS_AVLM = check_r_install("avlm", strict=False)
if _HAS_AVLM:
    avlm = importr("avlm")
    _R_AVLM_RESULTS = ro.r(
        """
        function(formula, data, g, vcov_estimator, alpha) {
            fit <- stats::lm(formula, data = data)
            if (is.null(vcov_estimator)) {
                av_fit <- avlm::av(fit, g = g)
            } else {
                av_fit <- avlm::av(
                    fit,
                    g = g,
                    vcov_estimator = vcov_estimator
                )
            }
            av_summary <- summary(av_fit)
            list(
                pvalues = unname(av_summary$coefficients[, 4]),
                confint = unname(confint(av_fit, level = 1 - alpha))
            )
        }
        """
    )


pytestmark = [
    pytest.mark.against_r_extended,
    pytest.mark.skipif(not _HAS_AVLM, reason="R package avlm is not installed."),
]

_FORMULAS = ["Y ~ X1 + X2", "Y ~ X1 + X2 + Z1"]
_VCOV_TYPES = ["iid", "HC1", "HC2", "HC3"]
_MIXTURE_PRECISIONS = [1.0, 2.5, "optimal"]
# Cross-language linear algebra agrees to near machine precision on this data.
_INFERENCE_RTOL = 1e-10
# avlm::optimal_g() minimizes over log(g) with R's optimize() at its default
# tolerance, .Machine$double.eps^0.25 (about 1.2e-4), so its result is only that
# close to the minimizer: 4.9e-6 away for (1000, 5, 0.10). SciPy's bounded
# optimizer in pyfixest stops much closer, so the precisions are compared at
# R's tolerance and the radii, which pin the optimum, much more tightly.
_OPTIMIZER_RTOL = 2e-4


@pytest.fixture(scope="module")
def savi_data():
    return (
        pf.get_data()
        .dropna(subset=["Y", "X1", "X2", "Z1"])
        .loc[:, ["Y", "X1", "X2", "Z1"]]
        .head(200)
        .reset_index(drop=True)
    )


@pytest.mark.parametrize("formula", _FORMULAS)
@pytest.mark.parametrize("vcov", _VCOV_TYPES)
@pytest.mark.parametrize("mixture_precision", _MIXTURE_PRECISIONS)
def test_savi_coefficient_inference_matches_avlm(
    savi_data, formula, vcov, mixture_precision
):
    alpha = 0.05
    # avlm applies no small-sample correction to HC2/HC3, while pyfixest's
    # default ssc scales the hetero meat by n / (n - k). Disable that correction
    # so both implementations use identical variance estimators. HC1's
    # n / (n - k) factor is baked into avlm's own HC1 weights, so it is left on.
    fit_ssc = ssc(k_adj=False) if vcov in ("HC2", "HC3") else ssc()
    fit = feols(formula, savi_data, vcov=vcov, ssc=fit_ssc)
    if mixture_precision == "optimal":
        mixture_precision = pf.optimal_mixture_precision(
            fit.sample_info.n_obs, fit._k, alpha
        )

    r_vcov = ro.NULL if vcov == "iid" else vcov
    r_results = _R_AVLM_RESULTS(
        ro.Formula(formula),
        savi_data,
        mixture_precision,
        r_vcov,
        alpha,
    )

    np.testing.assert_allclose(
        fit.pvalue_savi(
            mixture_precision=mixture_precision,
        ),
        np.asarray(r_results.rx2("pvalues")),
        rtol=_INFERENCE_RTOL,
    )
    np.testing.assert_allclose(
        fit.confint(
            alpha=alpha,
            inference_type="savi",
            mixture_precision=mixture_precision,
        ),
        np.asarray(r_results.rx2("confint")),
        rtol=_INFERENCE_RTOL,
    )


@pytest.mark.parametrize(
    "nobs, number_of_coefficients, alpha",
    [(100, 3, 0.05), (1_000, 5, 0.10), (10_000, 10, 0.01)],
)
def test_optimal_mixture_precision_matches_avlm(nobs, number_of_coefficients, alpha):
    pyfixest_result = pf.optimal_mixture_precision(
        nobs=nobs,
        number_of_coefficients=number_of_coefficients,
        alpha=alpha,
    )
    avlm_result = avlm.optimal_g(nobs, number_of_coefficients, alpha)[0]

    np.testing.assert_allclose(
        pyfixest_result,
        avlm_result,
        rtol=_OPTIMIZER_RTOL,
    )

    # pyfixest's precision is at least as good as avlm's: its radius, which
    # matches avlm's at a given precision (see the confint tests above), is no
    # larger at pyfixest's optimum than at avlm's.
    def radius(mixture_precision):
        return _savi_confidence_radius(
            alpha=alpha,
            mixture_precision=mixture_precision,
            nobs=nobs,
            dfd=nobs - number_of_coefficients,
        )

    assert radius(pyfixest_result) <= radius(avlm_result) * (1 + 1e-12)
