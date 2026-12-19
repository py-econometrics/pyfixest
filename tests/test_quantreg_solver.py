import numpy as np
import pytest
from scipy.optimize import linprog

import pyfixest as pf
from pyfixest.estimation.internals.vcov_quantile_ import get_hall_sheather_bandwidth


@pytest.fixture(scope="module")
def low_tail_data():
    data = pf.get_data(N=5_000, seed=3131)
    rng = np.random.default_rng(3993)
    data["Y"] = 1 + 2 * data["X1"] + 3 * data["X2"] + rng.normal(size=len(data))
    return data.dropna(subset=["Y", "X1"])


def _check_loss(y, X, beta, quantile):
    residual = y - X @ beta
    return np.sum(residual * (quantile - (residual < 0)))


def _exact_check_loss(y, X, quantile):
    """Minimal check loss from an exact simplex solve of the linear program."""
    n, k = X.shape
    result = linprog(
        np.r_[np.zeros(k), quantile * np.ones(n), (1 - quantile) * np.ones(n)],
        A_eq=np.hstack([X, np.eye(n), -np.eye(n)]),
        b_eq=y,
        bounds=[(None, None)] * k + [(0, None)] * (2 * n),
        method="highs",
    )
    assert result.success
    return _check_loss(y, X, result.x[:k], quantile)


# 0.02 minus its Hall-Sheather bandwidth is the lower fit of the nid standard
# errors at 0.02 (test_vs_r_fast.py), where the solver used to stall for the
# whole iteration budget and return a non-optimal fit.
@pytest.mark.parametrize("quantile", ["0.02 - h", 0.02, 0.5])
@pytest.mark.parametrize("method", ["fn", "pfn"])
def test_frisch_newton_reaches_the_exact_optimum(low_tail_data, quantile, method):
    if quantile == "0.02 - h":
        quantile = 0.02 - get_hall_sheather_bandwidth(q=0.02, N=len(low_tail_data))
    fit = pf.quantreg(
        "Y ~ X1",
        data=low_tail_data,
        quantile=quantile,
        method=method,
        vcov="iid",
        tol=1e-6,
        seed=83838,
    )
    y = low_tail_data["Y"].to_numpy()
    X = np.column_stack([np.ones(len(y)), low_tail_data["X1"].to_numpy()])

    assert fit.solution.has_converged
    np.testing.assert_allclose(
        _check_loss(y, X, fit.coef().to_numpy(), quantile),
        _exact_check_loss(y, X, quantile),
        rtol=1e-10,
    )
    # The fit is the vertex itself: the two observations it interpolates have
    # zero residuals, not residuals of the order of the solver tolerance.
    np.testing.assert_allclose(np.sort(np.abs(fit.resid()))[:2], 0, atol=1e-10)


def test_frisch_newton_converges_in_few_iterations(low_tail_data):
    """Mehrotra's predictor-corrector needs tens of iterations, not hundreds."""
    fit = pf.quantreg(
        "Y ~ X1", data=low_tail_data, quantile=0.02, method="fn", vcov="iid"
    )
    assert fit.solution.has_converged
    assert fit.solution.iterations < 60
