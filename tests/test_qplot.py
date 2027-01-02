import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyfixest as pf


@pytest.fixture
def data():
    return pf.get_data(N=500, seed=4)


def _lines(ax):
    return {
        line.get_label(): line for line in ax.get_lines() if line.get_marker() == "o"
    }


def test_qplot_draws_one_line_per_formula(data):
    short = pf.quantreg("Y ~ X1", data=data, quantile=[0.25, 0.5, 0.75])
    long = pf.quantreg("Y ~ X1 + X2", data=data, quantile=[0.25, 0.5])

    fig, axes = pf.qplot(short.to_list() + long.to_list())
    x1 = _lines(axes[1])

    assert set(x1) == {"Y ~ 1 + X1", "Y ~ 1 + X1 + X2"}
    np.testing.assert_array_equal(x1["Y ~ 1 + X1"].get_xdata(), [0.25, 0.5, 0.75])
    np.testing.assert_allclose(
        x1["Y ~ 1 + X1 + X2"].get_ydata(), long.coef().xs("X1", level=1)
    )
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == list(x1)
    plt.close(fig)


def test_qplot_labels_lines_with_rename_models(data):
    fits = pf.quantreg("Y ~ X1", data=data, quantile=[0.25, 0.5, 0.75])

    fig, axes = pf.qplot(
        fits, rename_models={name: "median model" for name in fits.all_fitted_models}
    )

    assert list(_lines(axes[1])) == ["median model"]
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == ["median model"]
    plt.close(fig)


def test_qplot_of_one_formula_has_no_legend(data):
    fig, axes = pf.qplot(pf.quantreg("Y ~ X1", data=data, quantile=[0.25, 0.75]))

    assert len(_lines(axes[1])) == 1
    assert axes[0].get_legend() is None
    plt.close(fig)


def test_qplot_rejects_two_fits_with_one_name_at_one_quantile(data):
    short = pf.quantreg("Y ~ X1", data=data, quantile=0.5)
    long = pf.quantreg("Y ~ X1 + X2", data=data, quantile=0.5)
    names = {"Y ~ 1 + X1 (q = 0.5)": "same", "Y ~ 1 + X1 + X2 (q = 0.5)": "same"}

    with pytest.raises(ValueError, match=r"two fits named 'same' at quantile 0.5"):
        pf.qplot([short, long], rename_models=names)
