from unittest.mock import patch

import matplotlib
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.estimation import feols
from pyfixest.report.visualize import _HAS_LETS_PLOT, coefplot, iplot, set_figsize
from pyfixest.utils.utils import get_data

matplotlib.use("Agg")  # Use a non-interactive backend


@pytest.fixture
def data():
    data = get_data()
    data["f2"] = pd.Categorical(data["f2"])
    return data


@pytest.fixture
def fit1(data):
    return feols(fml="Y ~ i(f2, X1) | f1", data=data, vcov="iid")


@pytest.fixture
def fit2(data):
    return feols(fml="Y ~ i(f2, X1) | f2", data=data, vcov="iid")


@pytest.fixture
def fit3(data):
    return feols(fml="Y ~ i(f2, X1, ref=1.0)", data=data, vcov="iid")


@pytest.fixture
def fit4(data):
    return feols(fml="Y ~ i(f2)", data=data, vcov="iid")


@pytest.fixture
def fit_multi(data):
    return feols(fml="Y + Y2 ~ i(f2, X1)", data=data)


@pytest.mark.extended
@pytest.mark.parametrize(
    argnames="figsize",
    argvalues=[(10, 6), None],
)
@pytest.mark.parametrize(
    argnames="plot_backend",
    argvalues=["lets_plot", "matplotlib"],
    ids=["lets_plot", "matplotlib"],
)
def test_set_figsize(figsize, plot_backend):
    if plot_backend == "lets_plot" and not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    figsize_not_none = set_figsize(figsize, plot_backend)

    if figsize is None:
        if plot_backend == "lets_plot":
            assert figsize_not_none == (500, 300)
        elif plot_backend == "matplotlib":
            assert figsize_not_none == (10, 6)
    else:
        assert figsize_not_none == figsize


@pytest.mark.extended
def test_set_figsize_not_none_bad_backend():
    figsize_not_none = set_figsize((10, 6), "bad_backend")
    assert figsize_not_none == (10, 6)


@pytest.mark.extended
def test_set_figsize_none_bad_backend():
    with pytest.raises(
        ValueError,
        match=r"plot_backend must be either 'lets_plot' or 'matplotlib'; got 'bad_backend'\.",
    ):
        set_figsize(None, "bad_backend")


@pytest.mark.parametrize(
    argnames="plot_backend",
    argvalues=["lets_plot", "matplotlib"],
    ids=["lets_plot", "matplotlib"],
)
@pytest.mark.parametrize(
    argnames="figsize", argvalues=[(10, 6), None], ids=["figsize", "no_figsize"]
)
@pytest.mark.parametrize(
    argnames="yintercept", argvalues=[1.0, None], ids=["yintercept", "no_yintercept"]
)
@pytest.mark.parametrize(
    argnames="xintercept", argvalues=[2.0, None], ids=["xintercept", "no_xintercept"]
)
@pytest.mark.parametrize(
    argnames="drop", argvalues=[None, "T.12"], ids=["drop", "no_drop"]
)
@pytest.mark.parametrize(
    argnames="title", argvalues=[None, "Title"], ids=["no_title", "title"]
)
@pytest.mark.parametrize(
    argnames="coord_flip", argvalues=[True, False], ids=["coord_flip", "no_coord_flip"]
)
@pytest.mark.parametrize(
    argnames="labels",
    argvalues=[None, {"f2": "F2", "X1": "1x"}],
    ids=["no_labels", "labels"],
)
@pytest.mark.extended
def test_iplot(
    fit1,
    fit2,
    fit3,
    fit4,
    fit_multi,
    plot_backend,
    figsize,
    yintercept,
    xintercept,
    drop,
    title,
    coord_flip,
    labels,
):
    if plot_backend == "lets_plot" and not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    plot_kwargs = {
        "plot_backend": plot_backend,
        "figsize": figsize,
        "yintercept": yintercept,
        "xintercept": xintercept,
        "drop": drop,
        "title": title,
        "coord_flip": coord_flip,
        "labels": labels,
    }

    fit1.iplot(**plot_kwargs)
    fit2.iplot(**plot_kwargs)
    fit3.iplot(**plot_kwargs)
    fit4.iplot(**plot_kwargs)
    fit_multi.iplot(**plot_kwargs)

    iplot(fit1, **plot_kwargs)
    iplot([fit1, fit2], **plot_kwargs)


@pytest.mark.extended
@pytest.mark.parametrize("preceding_model", [False, True])
def test_iplot_error(data, preceding_model):
    fit = feols(fml="Y ~ X1", data=data, vcov="iid")
    models = [feols(fml="Y ~ i(f2)", data=data), fit] if preceding_model else [fit]
    with pytest.raises(
        ValueError, match=f"Model {len(models)} cannot be plotted"
    ) as exc:
        iplot(models)
    assert str(exc.value) == (
        f"Model {len(models)} cannot be plotted with `iplot` because it does not "
        f"use the `i` syntax: {fit.model.formula!r}. Use coefplot() for ordinary "
        "regressors. See https://pyfixest.org/tutorials/formula-syntax.html"
    )


@pytest.mark.extended
def test_iplot_rejects_double_colon_column_without_i(data):
    """A '::' in a column name must not be mistaken for i() syntax."""
    renamed = data.rename(columns={"X1": "a::b"})
    fit = feols(fml="Y ~ Q('a::b') + X2", data=renamed, vcov="iid")
    with pytest.raises(ValueError, match="does not use the `i` syntax"):
        fit.iplot()


def test_iplot_cat_template_i_syntax():
    fit = pf.feols("Y ~ i(f1) + X2 | f2", pf.get_data(seed=1234))

    ax = fit.iplot(
        cat_template="{value}",
        plot_backend="matplotlib",
    ).axes[0]

    labels = [tick.get_text() for tick in ax.get_yticklabels()]

    assert labels[:3] == ["1.0", "2.0", "3.0"]


@pytest.mark.parametrize(
    argnames="plot_backend",
    argvalues=["lets_plot", "matplotlib"],
    ids=["lets_plot", "matplotlib"],
)
@pytest.mark.parametrize(
    argnames="figsize", argvalues=[(10, 6), None], ids=["figsize", "no_figsize"]
)
@pytest.mark.parametrize(
    argnames="yintercept", argvalues=[1.0, None], ids=["yintercept", "no_yintercept"]
)
@pytest.mark.parametrize(
    argnames="xintercept", argvalues=[2.0, None], ids=["xintercept", "no_xintercept"]
)
@pytest.mark.parametrize(
    argnames="keep", argvalues=[None, "X"], ids=["keep", "no_keep"]
)
@pytest.mark.parametrize(
    argnames="drop", argvalues=[None, "X"], ids=["drop", "no_drop"]
)
@pytest.mark.parametrize(
    argnames="title", argvalues=[None, "Title"], ids=["no_title", "title"]
)
@pytest.mark.parametrize(
    argnames="coord_flip", argvalues=[True, False], ids=["coord_flip", "no_coord_flip"]
)
@pytest.mark.parametrize(
    argnames="labels",
    argvalues=[None, {"f2": "F2", "X1": "1x"}],
    ids=["no_labels", "labels"],
)
@pytest.mark.extended
def test_coefplot(
    fit1,
    fit2,
    fit3,
    fit4,
    fit_multi,
    plot_backend,
    figsize,
    yintercept,
    xintercept,
    keep,
    drop,
    title,
    coord_flip,
    labels,
):
    if plot_backend == "lets_plot" and not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    plot_kwargs = {
        "plot_backend": plot_backend,
        "figsize": figsize,
        "yintercept": yintercept,
        "xintercept": xintercept,
        "keep": keep,
        "drop": drop,
        "title": title,
        "coord_flip": coord_flip,
        "labels": labels,
    }

    fit1.coefplot(**plot_kwargs)
    fit2.coefplot(**plot_kwargs)
    fit3.coefplot(**plot_kwargs)
    fit4.coefplot(**plot_kwargs)
    coefplot(fit1, **plot_kwargs)
    coefplot([fit1, fit2], **plot_kwargs)
    fit_multi.coefplot(**plot_kwargs)


@pytest.mark.extended
@patch("pyfixest.report.visualize._coefplot_matplotlib")
def test_coefplot_default_figsize_matplotlib(_coefplot_matplotlib_mock, fit1, data):
    coefplot(fit1, plot_backend="matplotlib")
    _, kwargs = _coefplot_matplotlib_mock.call_args
    assert kwargs.get("figsize") == (10, 6)


@pytest.mark.extended
@patch("pyfixest.report.visualize._coefplot_matplotlib")
def test_coefplot_non_default_figsize_matplotlib(_coefplot_matplotlib_mock, fit1, data):
    coefplot(fit1, figsize=(12, 7), plot_backend="matplotlib")
    _, kwargs = _coefplot_matplotlib_mock.call_args
    assert kwargs.get("figsize") == (12, 7)


@pytest.mark.extended
@patch("pyfixest.report.visualize._coefplot_lets_plot")
def test_coefplot_default_figsize_lets_plot(_coefplot_lets_plot_mock, fit1, data):
    if not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    coefplot(fit1, plot_backend="lets_plot")
    _, kwargs = _coefplot_lets_plot_mock.call_args
    assert kwargs.get("figsize") == (500, 300)


@pytest.mark.extended
@patch("pyfixest.report.visualize._coefplot_lets_plot")
def test_coefplot_non_default_figsize_lets_plot(_coefplot_lets_plot_mock, fit1, data):
    if not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    coefplot(fit1, figsize=(600, 400), plot_backend="lets_plot")
    _, kwargs = _coefplot_lets_plot_mock.call_args
    assert kwargs.get("figsize") == (600, 400)


def test_rename_models():
    # Skip the entire test if lets-plot is not installed
    # This is because the default backend is lets-plot if available
    if not _HAS_LETS_PLOT:
        pytest.skip("lets-plot is not installed")

    df = pf.get_data()
    fit1 = pf.feols("Y ~ i(f1)", data=df)
    fit2 = pf.feols("Y ~ i(f1) + f2", data=df)

    pf.iplot(
        models=[fit1, fit2],
        rename_models={"Y~i(f1)": "Model 1", "Y~i(f1)+f2": "Model 2"},
    )

    pf.coefplot(
        models=[fit1, fit2],
        rename_models={"Y~i(f1)": "Model 1", "Y~i(f1)+f2": "Model 2"},
    )

    fit_multi = pf.feols("Y ~ sw(f1, f2)", data=df)
    fit_multi.coefplot(rename_models={"Y~f1": "Model 1", "Y~f2": "Model 2"})

    pf.coefplot(models=[fit1], rename_models={"Y~i(f1)": "Model 1"}, joint=True)

    pf.coefplot(models=[fit1], rename_models={"Y~i(f1)": "Model 1"}, joint="both")

    with pytest.warns(
        UserWarning,
        match="The following model names specified in rename_models are not found in the models",
    ):
        coefplot(models=[fit1], rename_models={"Y~a": "Model 1"}, joint="bad")


def test_rename_models_matplotlib():
    """Test rename_models functionality with matplotlib backend."""
    df = pf.get_data()
    fit1 = pf.feols("Y ~ i(f1)", data=df)
    fit2 = pf.feols("Y ~ i(f1) + f2", data=df)

    pf.iplot(
        models=[fit1, fit2],
        rename_models={"Y~i(f1)": "Model 1", "Y~i(f1)+f2": "Model 2"},
        plot_backend="matplotlib",
    )

    pf.coefplot(
        models=[fit1, fit2],
        rename_models={"Y~i(f1)": "Model 1", "Y~i(f1)+f2": "Model 2"},
        plot_backend="matplotlib",
    )

    fit_multi = pf.feols("Y ~ sw(f1, f2)", data=df)
    fit_multi.coefplot(
        rename_models={"Y~f1": "Model 1", "Y~f2": "Model 2"},
        plot_backend="matplotlib",
    )

    pf.coefplot(
        models=[fit1],
        rename_models={"Y~i(f1)": "Model 1"},
        joint=True,
        plot_backend="matplotlib",
    )

    pf.coefplot(
        models=[fit1],
        rename_models={"Y~i(f1)": "Model 1"},
        joint="both",
        plot_backend="matplotlib",
    )


def _snapshot_attrs(fit) -> dict[str, object]:
    return dict(vars(fit))


def _assert_attrs_unchanged(fit, before: dict[str, object]) -> None:
    after = vars(fit)
    assert after.keys() == before.keys()
    for name, value in before.items():
        assert after[name] is value


def test_plots_do_not_mutate_fits_and_disambiguate_duplicate_names(data):
    fit_a = feols("Y ~ X1", data=data)
    fit_b = feols("Y ~ X1", data=data.iloc[:500])
    fit_other = feols("Y ~ X1 + X2", data=data)
    before_a = _snapshot_attrs(fit_a)
    before_b = _snapshot_attrs(fit_b)
    before_other = _snapshot_attrs(fit_other)

    assert "_model_name_plot" not in before_a
    assert "_model_name_plot" not in before_b

    with pytest.warns(UserWarning, match=r"duplicated in `models`") as record:
        fig = coefplot(
            [fit_a, fit_other, fit_b],
            plot_backend="matplotlib",
        )

    messages = [str(w.message) for w in record if issubclass(w.category, UserWarning)]
    assert any("Model 0: Y ~ 1 + X1" in msg for msg in messages)
    assert any("Model 1: Y ~ 1 + X1" in msg for msg in messages)
    assert all("_model_name_plot" not in msg for msg in messages)

    legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend_labels == [
        "Model 0: Y ~ 1 + X1",
        "Model 1: Y ~ 1 + X1",
        "Y ~ 1 + X1 + X2",
    ]
    _assert_attrs_unchanged(fit_a, before_a)
    _assert_attrs_unchanged(fit_b, before_b)
    _assert_attrs_unchanged(fit_other, before_other)


def test_iplot_does_not_mutate_fits_with_duplicate_names(data):
    fit_a = feols("Y ~ i(f2)", data=data)
    fit_b = feols("Y ~ i(f2)", data=data.iloc[:500])
    before_a = _snapshot_attrs(fit_a)
    before_b = _snapshot_attrs(fit_b)

    with pytest.warns(UserWarning, match=r"Model [01]: Y ~ 1 \+ i\(f2\)"):
        fig = iplot([fit_a, fit_b], plot_backend="matplotlib")

    legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend_labels == ["Model 0: Y ~ 1 + i(f2)", "Model 1: Y ~ 1 + i(f2)"]
    _assert_attrs_unchanged(fit_a, before_a)
    _assert_attrs_unchanged(fit_b, before_b)


def test_qplot_does_not_mutate_fits_with_duplicate_names():
    data = get_data(N=300, seed=123).dropna()
    with pytest.warns(FutureWarning, match="experimental"):
        fit_a = pf.quantreg("Y ~ X1", data=data, quantile=0.5, method="fn")
        fit_b = pf.quantreg("Y ~ X1", data=data.iloc[:200], quantile=0.5, method="fn")
    before_a = _snapshot_attrs(fit_a)
    before_b = _snapshot_attrs(fit_b)

    with (
        patch("pyfixest.report.visualize._qplot", return_value=(None, None)) as spy,
        pytest.warns(UserWarning, match=r"Model [01]: Y ~ 1 \+ X1 \(q = 0\.5\)"),
    ):
        pf.qplot([fit_a, fit_b])

    plot_data = spy.call_args.kwargs["data"]
    assert plot_data["model"].unique().tolist() == [
        "Model 0: Y ~ 1 + X1 (q = 0.5)",
        "Model 1: Y ~ 1 + X1 (q = 0.5)",
    ]
    _assert_attrs_unchanged(fit_a, before_a)
    _assert_attrs_unchanged(fit_b, before_b)


def test_same_fit_passed_twice_gets_distinct_plot_labels(data):
    fit = feols("Y ~ X1", data=data)
    before = _snapshot_attrs(fit)

    with pytest.warns(UserWarning, match=r"duplicated in `models`"):
        fig = coefplot([fit, fit], plot_backend="matplotlib")

    legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend_labels == ["Model 0: Y ~ 1 + X1", "Model 1: Y ~ 1 + X1"]
    _assert_attrs_unchanged(fit, before)

    fit_i = feols("Y ~ i(f2)", data=data)
    before_i = _snapshot_attrs(fit_i)
    with pytest.warns(UserWarning, match=r"duplicated in `models`"):
        fig_i = iplot([fit_i, fit_i], plot_backend="matplotlib")
    assert [t.get_text() for t in fig_i.axes[0].get_legend().get_texts()] == [
        "Model 0: Y ~ 1 + i(f2)",
        "Model 1: Y ~ 1 + i(f2)",
    ]
    _assert_attrs_unchanged(fit_i, before_i)

    qdata = get_data(N=300, seed=123).dropna()
    with pytest.warns(FutureWarning, match="experimental"):
        qfit = pf.quantreg("Y ~ X1", data=qdata, quantile=0.5, method="fn")
    before_q = _snapshot_attrs(qfit)
    with (
        patch("pyfixest.report.visualize._qplot", return_value=(None, None)) as spy,
        pytest.warns(UserWarning, match=r"duplicated in `models`"),
    ):
        pf.qplot([qfit, qfit])
    assert spy.call_args.kwargs["data"]["model"].unique().tolist() == [
        "Model 0: Y ~ 1 + X1 (q = 0.5)",
        "Model 1: Y ~ 1 + X1 (q = 0.5)",
    ]
    _assert_attrs_unchanged(qfit, before_q)


def test_rename_models_labels_for_distinct_and_duplicate_models(data):
    fit_a = feols("Y ~ X1", data=data)
    fit_b = feols("Y ~ X1 + X2", data=data)

    fig = coefplot(
        [fit_a, fit_b],
        rename_models={
            fit_a.model.model_name: "Baseline",
            fit_b.model.model_name: "With X2",
        },
        plot_backend="matplotlib",
    )
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == [
        "Baseline",
        "With X2",
    ]

    fit_dup = feols("Y ~ X1", data=data.iloc[:500])
    name = fit_a.model.model_name

    # Keys matching the disambiguated labels rename them, while still warning
    # against original model names (preserving existing behavior).
    with pytest.warns(UserWarning) as record:
        fig_renamed_dups = coefplot(
            [fit_a, fit_dup],
            rename_models={f"Model 0: {name}": "First", f"Model 1: {name}": "Second"},
            plot_backend="matplotlib",
        )
    assert any("not found in the models" in str(w.message) for w in record)
    assert [
        t.get_text() for t in fig_renamed_dups.axes[0].get_legend().get_texts()
    ] == ["First", "Second"]

    # Keys matching the original duplicate name do not trigger an unknown-key
    # warning and leave the disambiguated labels unchanged.
    with pytest.warns(UserWarning, match=r"duplicated in `models`") as record:
        fig_unrenamed_dups = coefplot(
            [fit_a, fit_dup],
            rename_models={name: "Ignored"},
            plot_backend="matplotlib",
        )
    assert all("not found in the models" not in str(w.message) for w in record)
    assert [
        t.get_text() for t in fig_unrenamed_dups.axes[0].get_legend().get_texts()
    ] == [f"Model 0: {name}", f"Model 1: {name}"]

    # Deprecated `_model_name_plot` still works as a `rename_models` key.
    with pytest.warns(
        pf.errors.PyfixestDeprecationWarning, match=r"`fit\._model_name_plot`"
    ):
        fig_legacy_key = coefplot(
            [fit_a, fit_b],
            rename_models={
                fit_a._model_name_plot: "Legacy A",
                fit_b._model_name_plot: "Legacy B",
            },
            plot_backend="matplotlib",
        )
    assert [t.get_text() for t in fig_legacy_key.axes[0].get_legend().get_texts()] == [
        "Legacy A",
        "Legacy B",
    ]
