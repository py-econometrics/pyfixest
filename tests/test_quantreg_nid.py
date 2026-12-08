import numpy as np

import pyfixest as pf
from pyfixest.estimation.quantreg.quantreg_ import Quantreg


def test_nid_refits_of_a_pfn_fit_start_from_its_estimate(monkeypatch):
    rng = np.random.default_rng(7)
    data = pf.get_data(N=2_000, seed=3).dropna(subset=["Y", "X1", "X2"])
    data["Y"] = data["Y"] + rng.standard_t(df=3, size=len(data))
    warm_starts = []
    fit_qreg_pfn = Quantreg.fit_qreg_pfn

    def record_pfn(self, *args, **kwargs):
        warm_starts.append(kwargs.get("beta_init"))
        return fit_qreg_pfn(self, *args, **kwargs)

    monkeypatch.setattr(Quantreg, "fit_qreg_pfn", record_pfn)
    fit = pf.quantreg("Y ~ X1 + X2", data=data, method="pfn", vcov="nid", seed=11)

    assert warm_starts[0] is None
    assert len(warm_starts) == 3
    for beta_init in warm_starts[1:]:
        np.testing.assert_array_equal(beta_init, fit.coef().to_numpy())

    monkeypatch.undo()
    cold = pf.quantreg("Y ~ X1 + X2", data=data, method="fn", vcov="nid")
    np.testing.assert_allclose(fit.coef(), cold.coef(), rtol=1e-6)
    np.testing.assert_allclose(fit.se(), cold.se(), rtol=1e-6)


def test_nid_refits_of_an_fn_fit_start_cold(monkeypatch):
    data = pf.get_data(N=500, seed=3)
    warm_starts = []
    fit_qreg_fn = Quantreg.fit_qreg_fn

    def record_fn(self, *args, **kwargs):
        warm_starts.append(kwargs.get("beta_init"))
        return fit_qreg_fn(self, *args, **kwargs)

    monkeypatch.setattr(Quantreg, "fit_qreg_fn", record_fn)
    pf.quantreg("Y ~ X1", data=data, method="fn", vcov="nid")

    assert warm_starts == [None, None, None]
