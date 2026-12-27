import dataclasses

import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation.quantreg import frisch_newton_ip

pytestmark = pytest.mark.filterwarnings("ignore:.*experimental.*:FutureWarning")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1651)
    n = 5_000
    x = rng.normal(size=n)
    return pd.DataFrame({"y": 1 + 2 * x + rng.standard_t(3, size=n), "x": x})


def _record_fn_calls(monkeypatch, *, n_rows, wrong_subproblem_fit=False):
    """Record the rows of every fn fit; optionally make subproblem fits wrong."""
    calls = []
    fit_qreg_fn = frisch_newton_ip.fit_qreg_fn

    def recording_fit_qreg_fn(X, Y, q, **kwargs):
        calls.append(X.shape[0])
        if len(calls) > 50:
            raise RuntimeError("pfn did not terminate")
        solution = fit_qreg_fn(X, Y, q, **kwargs)
        if wrong_subproblem_fit and X.shape[0] < n_rows:
            # Far from the quantile: misclassifies most globbed observations.
            beta = solution.beta + np.r_[10.0, np.zeros(len(solution.beta) - 1)]
            return dataclasses.replace(solution, beta=beta)
        return solution

    monkeypatch.setattr(frisch_newton_ip, "fit_qreg_fn", recording_fit_qreg_fn)
    return calls


def test_pfn_starts_from_a_subsample_fit_and_preprocesses(monkeypatch, data):
    """Without a warm start, pfn fits a subsample, then a reduced problem (GH 1651)."""
    calls = _record_fn_calls(monkeypatch, n_rows=len(data))
    fit = pf.quantreg(
        "y ~ x", data=data, quantile=0.5, method="pfn", vcov="iid", seed=1
    )
    monkeypatch.undo()
    reference = pf.quantreg("y ~ x", data=data, quantile=0.5, method="fn", vcov="iid")

    n, k = len(data), 2
    assert calls[0] == int(np.ceil((k * n) ** (2 / 3)))
    # The band around the quantile keeps far fewer rows than the full sample.
    assert len(calls) > 1
    assert max(calls[1:]) < n / 2
    np.testing.assert_allclose(fit.coef(), reference.coef(), rtol=1e-5, atol=1e-6)


def test_pfn_falls_back_to_fn_when_preprocessing_keeps_failing(monkeypatch, data):
    """The pfn solver used to loop forever once its retries ran out (GH 1651)."""
    calls = _record_fn_calls(monkeypatch, n_rows=len(data), wrong_subproblem_fit=True)
    with pytest.warns(RuntimeWarning, match="fitting all observations"):
        fit = pf.quantreg(
            "y ~ x", data=data, quantile=0.5, method="pfn", vcov="iid", seed=1
        )
    monkeypatch.undo()
    reference = pf.quantreg("y ~ x", data=data, quantile=0.5, method="fn", vcov="iid")

    assert calls[-1] == len(data)
    np.testing.assert_allclose(fit.coef(), reference.coef(), rtol=1e-10)
