from __future__ import annotations

import math
from importlib.util import find_spec
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.quantreg.quantreg_ import Quantreg
from pyfixest.report.utils import (
    _check_label_keys_in_covars,
    _post_processing_input_checks,
    _relabel_expvar,
)
from pyfixest.utils.dev_utils import _select_order_coefs

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

_HAS_LETS_PLOT = find_spec("lets_plot") is not None

ModelInputType = FixestMulti | Feols | Fepois | Feiv | list[Feols | Fepois | Feiv]


def set_figsize(figsize: tuple[int, int] | None, plot_backend: str) -> tuple[int, int]:
    """
    Set the figure size based on the plot backend.

    Parameters
    ----------
    figsize: tuple[int, int], optional
        The size of the figure. Default is None.
    plot_backend: str
        The plot backend. Must be one of 'matplotlib' or 'lets_plot'.

    Returns
    -------
    tuple[int, int]
        The size of the figure.
    """
    if figsize is not None:
        return figsize

    if plot_backend == "matplotlib":
        return (10, 6)
    elif plot_backend == "lets_plot":
        if not _HAS_LETS_PLOT:
            raise ImportError(
                "The 'lets_plot' package is required for the 'lets_plot' backend. "
                "Please install it with 'pip install lets-plot' or use the 'matplotlib' backend."
            )
        return (500, 300)
    else:
        raise ValueError(
            "plot_backend must be either 'lets_plot' or 'matplotlib'; "
            f"got {plot_backend!r}."
        )


def iplot(
    models: ModelInputType,
    alpha: float = 0.05,
    figsize: tuple[int, int] | None = None,
    yintercept: int | str | None = None,
    xintercept: int | str | None = None,
    rotate_xticks: int = 0,
    title: str | None = None,
    coord_flip: bool = True,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool = False,
    plot_backend: str = "lets_plot" if _HAS_LETS_PLOT else "matplotlib",
    labels: dict | None = None,
    cat_template: str | None = None,
    rename_models: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    joint: str | bool | None = None,
    seed: int | None = None,
):
    r"""
    Plot coefficients created by `i()` with confidence intervals.

    Parameters
    ----------
    models : Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list
        A fitted model, a list of fitted models, or the `FixestMulti`
        result of multiple estimation. GLM and quantile results use the
        same interface through their fitted-model classes.
    figsize : tuple or None, optional
        Width and height: pixels for lets-plot, inches for matplotlib.
        `None` uses (500, 300) for lets-plot and `(10, 6)` for matplotlib.
    alpha : float
        Significance level; the default 0.05 gives 95% confidence intervals.
    yintercept : int or None, optional
        The value at which to draw a horizontal line on the plot.
    xintercept : int or None, optional
        The value at which to draw a vertical line on the plot.
    rotate_xticks : float, optional
        The angle in degrees to rotate the xticks labels. Default is 0 (no rotation).
    title : str, optional
        The title of the plot.
    coord_flip : bool, optional
        Whether to flip the coordinates of the plot. Default is `True`.
    keep : str or list of str, optional
        Coefficient names or regular-expression patterns to retain, in the
        requested pattern order. For example, "X1" matches names containing
        X1 and "^X" matches names starting with X. `None` retains all coefficients.
        Use `exact_match=True` to match complete coefficient names.
    drop: str or list of str, optional
        The pattern for excluding coefficient names. You can pass a string (one
        pattern) or a list (multiple patterns). Syntax is the same as for `keep`.
        Default is keeping all coefficients. Parameter `keep` and `drop` can be
        used simultaneously.
    exact_match: bool, optional
        Whether to use exact match for `keep` and `drop`. Default is `False`.
        If `True`, the pattern will be matched exactly to the coefficient name
        instead of using regular expressions.
    plot_backend: str, optional
        The plotting backend to use. Options are `lets_plot` (default if installed) and `matplotlib`.
        If `lets_plot` is specified but not installed, an `ImportError` will be raised with instructions
        to install it or use `matplotlib` instead.
    rename_models : dict, optional
        Map original model names (`fit.model.model_name`) to display names.
    labels: dict, optional
        A dictionary to relabel the variables. The keys in this dictionary are the original variable names, as returned by `fit.coef().index`. The values in the dictionary are the new  names you want to assign to these variables.
        Note that interaction terms will also be relabeled using the labels of the individual variables.
        The renaming is applied after the selection of the coefficients via `keep` and `drop`.
    cat_template: str, optional
        Template to relabel categorical variables. `None` by default, which applies no relabeling.
        Other options include combinations of `{variable}` and `{value}`, e.g. `{variable}::{value}`
        to mimic fixest encoding. But `{variable}--{value}` or `{variable}{value}` or just `{value}`
        are also possible.
    joint: str or bool, optional
        Whether to plot simultaneous confidence intervals for the coefficients. If `True`, simultaneous confidence intervals
        are plotted. If `False`, "standard" confidence intervals are plotted. If `both`, both are plotted in
        one figure. `None` uses pointwise confidence intervals. Simultaneous
        confidence intervals require exactly one fitted model, including a list
        or `FixestMulti` containing one model.
    seed: int, optional
        The seed for the random number generator. Default is `None`. Only used when `joint` is `True` or `both`.
    ax : matplotlib.axes.Axes, optional
        Existing axes for the matplotlib backend; ignored by lets-plot. With
        `ax`, `figsize` is ignored and the figure that owns `ax` is returned.
        If `None`, creates a new figure and axes.

    Returns
    -------
    matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
        A matplotlib Figure for `plot_backend="matplotlib"`, or a lets-plot
        plot specification for `plot_backend="lets_plot"`. Save a matplotlib
        result with `fig.savefig(...)`; use `lets_plot.ggsave(plot, ...)`
        for a lets-plot result.

    Examples
    --------
    ```{python}
    import io
    import pyfixest as pf

    data = pf.get_data(seed=1234)
    fit = pf.feols("Y ~ i(f1) + X2 | f2", data)
    fig = pf.iplot(fit, plot_backend="matplotlib", figsize=(8, 4))
    fig.savefig(io.BytesIO(), format="png")
    fig
    ```

    Use `cat_template` to display category values without the variable name:

    ```{python}
    pf.iplot(fit, cat_template="{value}", plot_backend="matplotlib")
    ```

    See Also
    --------
    [coefplot()](/reference/report.coefplot.qmd) : Plot all or selected coefficients.
    [qplot()](/reference/report.qplot.qmd) : Plot coefficient paths across quantiles.
    [Fitted results](/reference-guide/fitted-results.qmd) : Inspect and compare model results.
    """
    models = _post_processing_input_checks(
        models, check_duplicate_model_names=True, rename_models=rename_models
    )
    if joint not in [False, None] and len(models) > 1:
        raise ValueError(
            "The 'joint' parameter is only available for a single model. "
            "Pass one fitted model for simultaneous intervals or set joint=False."
        )

    df_all: list[pd.DataFrame] = []
    all_icovars: list[str] = []

    if keep is None:
        keep = []

    if drop is None:
        drop = []

    if rename_models is None:
        rename_models = {}

    for x, fxst in enumerate(list(models)):
        if not fxst.model.interacted_covariates:
            raise ValueError(
                f"Model {x + 1} cannot be plotted with `iplot` because it does not "
                f"use the `i` syntax: {fxst.model.formula!r}. Use coefplot() for ordinary "
                "regressors. See https://pyfixest.org/tutorials/formula-syntax.html"
            )
        all_icovars += fxst.model.interacted_covariates

        df_model = _get_model_df(
            fxst=fxst, alpha=alpha, joint=joint, seed=seed, rename_models=rename_models
        )
        df_all.append(df_model)

    all_icovars = list(set(all_icovars))

    df = pd.concat(df_all, axis=0)
    if keep or drop:
        idxs = _select_order_coefs(df["Coefficient"].tolist(), keep, drop, exact_match)
    else:
        idxs = df["Coefficient"]
    df = df.loc[df["Coefficient"].isin(idxs), :]
    # keep only coefficients interacted via the i() syntax
    df = df[df["Coefficient"].isin(all_icovars)].reset_index()

    if labels is not None:
        _check_label_keys_in_covars(
            label_keys=list(labels.keys()),
            covariate_names=df["Coefficient"].unique().tolist(),
        )

    return _coefplot(
        plot_backend=plot_backend,
        df=df,
        figsize=figsize,
        alpha=alpha,
        yintercept=yintercept,
        xintercept=xintercept,
        rotate_xticks=rotate_xticks,
        title=title,
        flip_coord=coord_flip,
        labels=labels,
        cat_template=cat_template,
        ax=ax,
    )


def coefplot(
    models: ModelInputType,
    alpha: float = 0.05,
    figsize: tuple[int, int] | None = None,
    yintercept: float = 0,
    xintercept: float | None = None,
    rotate_xticks: int = 0,
    title: str | None = None,
    coord_flip: bool = True,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool = False,
    plot_backend: str = "lets_plot" if _HAS_LETS_PLOT else "matplotlib",
    labels: dict | None = None,
    joint: str | bool | None = None,
    seed: int | None = None,
    ax: plt.Axes | None = None,
    rename_models: dict[str, str] | None = None,
):
    r"""
    Plot model coefficients with confidence intervals.

    Parameters
    ----------
    models : Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list
        A fitted model, a list of fitted models, or the `FixestMulti`
        result of multiple estimation. GLM and quantile results use the
        same interface through their fitted-model classes.
    figsize : tuple or None, optional
        Width and height: pixels for lets-plot, inches for matplotlib.
        `None` uses (500, 300) for lets-plot and `(10, 6)` for matplotlib.
    alpha : float
        Significance level; the default 0.05 gives 95% confidence intervals.
    yintercept : float or None, optional
        The value at which to draw a horizontal line on the plot. Default is 0.
    xintercept : float or None, optional
        The value at which to draw a vertical line on the plot. Default is `None`.
    rotate_xticks : float, optional
        The angle in degrees to rotate the xticks labels. Default is 0 (no rotation).
    title : str, optional
        The title of the plot.
    coord_flip : bool, optional
        Whether to flip the coordinates of the plot. Default is `True`.
    keep : str or list of str, optional
        Coefficient names or regular-expression patterns to retain, in the
        requested pattern order. For example, "X1" matches names containing
        X1 and "^X" matches names starting with X. `None` retains all coefficients.
        Use `exact_match=True` to match complete coefficient names.
    drop: str or list of str, optional
        The pattern for excluding coefficient names. You can pass a string (one
        pattern) or a list (multiple patterns). Syntax is the same as for `keep`.
        Default is keeping all coefficients. Parameter `keep` and `drop` can be
        used simultaneously.
    exact_match: bool, optional
        Whether to use exact match for `keep` and `drop`. Default is `False`.
        If `True`, the pattern will be matched exactly to the coefficient name
        instead of using regular expressions.
    plot_backend: str, optional
        The plotting backend to use. Options are `lets_plot` (default if installed) and `matplotlib`.
        If `lets_plot` is specified but not installed, an `ImportError` will be raised with instructions
        to install it or use `matplotlib` instead.
    rename_models : dict, optional
        Map original model names (`fit.model.model_name`) to display names.
    labels: dict, optional
        A dictionary to relabel the variables. The keys in this dictionary are the original variable names, as returned by `fit.coef().index`. The values in the dictionary are the new  names you want to assign to these variables.
        Note that interaction terms will also be relabeled using the labels of the individual variables.
        The renaming is applied after the selection of the coefficients via `keep` and `drop`.
    joint: str or bool, optional
        Whether to plot simultaneous confidence intervals for the coefficients. If `True`, simultaneous confidence intervals
        are plotted. If `False`, "standard" confidence intervals are plotted. If `both`, both are plotted in
        one figure. `None` uses pointwise confidence intervals. Simultaneous
        confidence intervals require exactly one fitted model, including a list
        or `FixestMulti` containing one model.
    seed: int, optional
        The seed for the random number generator. Default is `None`. Only used when `joint` is `True` or `both`.
    ax : matplotlib.axes.Axes, optional
        Existing axes for the matplotlib backend; ignored by lets-plot. With
        `ax`, `figsize` is ignored and the figure that owns `ax` is returned.
        If `None`, creates a new figure and axes.

    Returns
    -------
    matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
        A matplotlib Figure for `plot_backend="matplotlib"`, or a lets-plot
        plot specification for `plot_backend="lets_plot"`. Save a matplotlib
        result with `fig.savefig(...)`; use `lets_plot.ggsave(plot, ...)`
        for a lets-plot result.

    Examples
    --------
    ```{python}
    import io
    import pyfixest as pf

    data = pf.get_data(seed=1234)
    fit1 = pf.feols("Y ~ X1 + X2", data)
    fit2 = pf.feols("Y ~ X1 + X2 | f1", data)
    fig = pf.coefplot(
        [fit1, fit2],
        keep=["X1", "X2"],
        rename_models={fit1.model.model_name: "OLS", fit2.model.model_name: "With FE"},
        plot_backend="matplotlib",
        figsize=(8, 4),
    )
    # A file path such as "coefficients.png" can replace this in-memory buffer.
    fig.savefig(io.BytesIO(), format="png")
    fig
    ```

    For simultaneous confidence bands, plot one fitted model and set a seed:

    ```{python}
    pf.coefplot(fit1, joint="both", seed=1234, plot_backend="matplotlib")
    ```

    See Also
    --------
    [iplot()](/reference/report.iplot.qmd) : Plot only coefficients created by `i()`.
    [qplot()](/reference/report.qplot.qmd) : Plot coefficient paths across quantiles.
    [Fitted results](/reference-guide/fitted-results.qmd) : Inspect and compare model results.
    """
    models = _post_processing_input_checks(
        models, check_duplicate_model_names=True, rename_models=rename_models
    )
    if joint not in [False, None] and len(models) > 1:
        raise ValueError(
            "The 'joint' parameter is only available for a single model. "
            "Pass one fitted model for simultaneous intervals or set joint=False."
        )

    if keep is None:
        keep = []

    if drop is None:
        drop = []

    if rename_models is None:
        rename_models = {}

    df_all = []
    for fxst in models:
        df_model = _get_model_df(
            fxst=fxst, alpha=alpha, joint=joint, seed=seed, rename_models=rename_models
        )
        df_all.append(df_model)

    df = pd.concat(df_all, axis=0).reset_index().set_index("Coefficient")
    if keep or drop:
        idxs = _select_order_coefs(df.index.tolist(), keep, drop, exact_match)
    else:
        idxs = df.index
    df = df.loc[idxs, :].reset_index()

    if labels is not None:
        _check_label_keys_in_covars(
            label_keys=list(labels.keys()),
            covariate_names=df["Coefficient"].unique().tolist(),
        )

    return _coefplot(
        plot_backend=plot_backend,
        df=df,
        figsize=figsize,
        alpha=alpha,
        yintercept=yintercept,
        xintercept=xintercept,
        rotate_xticks=rotate_xticks,
        title=title,
        flip_coord=coord_flip,
        labels=labels,
        ax=ax,
    )


def qplot(
    models: ModelInputType,
    rename_models: dict | None = None,
    figsize: tuple | None = None,
    ncol: int | None = None,
    nrow: int | None = None,
):
    r"""
    Plot coefficient estimates and 95% intervals across fitted quantiles.

    Parameters
    ----------
    models : Quantreg, FixestMulti, or list
        A fitted quantile regression (`quantreg()`), a list of them, or a
        `FixestMulti` of quantile regressions. Other model types raise a
        `TypeError`.
    figsize : tuple or None, optional
        The size of the figure. If `None`, the default size is `(10, 6)`.
    rename_models : dict, optional
        Mapping of original model names to display names. Currently does not
        change the panels: the plot pools coefficients by coefficient name.
        Pass quantiles from a single specification to obtain one curve per panel.
    ncol : int, optional
        Number of columns of subplots. Default is `None`. Note: cannot be set jointly with nrow argument.
    nrow : int, optional
        Number of rows of subplots. Default is `None`. Note: cannot be set jointly with ncol argument.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and a flat array of matplotlib Axes, one panel per
        coefficient (including the intercept when estimated). Any unused axes
        in the requested grid are hidden. Each panel shows estimates and 95%
        confidence intervals across fitted quantiles.

    Examples
    --------
    Plots the coefficients of a quantile regression across quantiles, the
    counterpart of `coefplot()` for `quantreg()`.

    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    fit = pf.quantreg("Y ~ X1 + X2", data, quantile=[0.1, 0.25, 0.5, 0.75, 0.9])

    fig, axes = pf.qplot(fit)
    axes[0].set_title("Intercept across quantiles")
    fig
    ```

    See the [quantile regression tutorial](/tutorials/quantile-regression.qmd)
    for details.

    See Also
    --------
    [quantreg()](/reference/estimation.api.quantreg.quantreg.qmd) : Fit regression quantiles.
    [coefplot()](/reference/report.coefplot.qmd) : Compare coefficients across specifications.
    [Quantile regression tutorial](/tutorials/quantile-regression.qmd) : Estimation and inference examples.
    """
    if rename_models is None:
        rename_models = {}

    if figsize is None:
        figsize = (10, 6)

    models = _post_processing_input_checks(
        models, check_duplicate_model_names=True, rename_models=rename_models
    )

    df_all = pd.DataFrame()
    for model in models:
        if not isinstance(model, Quantreg):
            raise TypeError(
                f"qplot() needs quantreg() fits; got {type(model).__name__}. "
                "Fit the desired quantiles with quantreg()."
            )

        df = model.tidy()
        df["quantile"] = model.options.quantile
        df["model"] = model._model_name_plot

        df_all = pd.concat([df_all, df], axis=0)

    df_all = df_all.reset_index()

    return _qplot(
        data=df_all,
        figsize=figsize,
        nrow=nrow,
        ncol=ncol,
    )


def _coefplot(plot_backend, *, figsize, **plot_kwargs):
    """Coefplot function that dispatches to the correct plotting backend."""
    figsize = set_figsize(figsize, plot_backend)
    if plot_backend == "lets_plot":
        if not _HAS_LETS_PLOT:
            raise ImportError(
                "The 'lets_plot' package is required for the 'lets_plot' backend. "
                "Please install it with 'pip install lets-plot' or use the 'matplotlib' backend."
            )
        return _coefplot_lets_plot(figsize=figsize, **plot_kwargs)
    elif plot_backend == "matplotlib":
        return _coefplot_matplotlib(figsize=figsize, **plot_kwargs)
    else:
        raise ValueError(
            "plot_backend must be either 'lets_plot' or 'matplotlib'; "
            f"got {plot_backend!r}."
        )


def _coefplot_lets_plot(
    df: pd.DataFrame,
    figsize: tuple[int, int],
    alpha: float,
    yintercept: int | None = None,
    xintercept: int | None = None,
    rotate_xticks: float = 0,
    title: str | None = None,
    flip_coord: bool | None = True,
    labels: dict | None = None,
    cat_template: str | None = None,
    ax=None,  # for compatibility with matplotlib backend
):
    """
    Plot model coefficients with confidence intervals.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the data used for the model fitting.
    figsize : tuple
        The size of the figure.
    alpha : float
        The significance level for the confidence intervals.
    yintercept : int or None, optional
        The value at which to draw a horizontal line on the plot.
    xintercept : int or None, optional
        The value at which to draw a vertical line on the plot.
    rotate_xticks : float, optional
        The angle in degrees to rotate the xticks labels. Default is 0 (no rotation).
    title : str, optional
        The title of the plot.
    flip_coord : bool, optional
        Whether to flip the coordinates of the plot. Default is True.
    labels : dict, optional
        A dictionary to relabel the variables. The keys are the original variable names and the values the new names.
    cat_template : str, optional
        Template to relabel categorical variables. None by default, which applies no relabeling.
        Other options include combinations of "{variable}" and "{value}", e.g. "{variable}::{value}"
        to mimic fixest encoding. But "{variable}--{value}" or "{variable}{value}" or just "{value}"
        are also possible.
    ax : None, optional
        Not used. Only for compatibility with the matplotlib backend.

    Returns
    -------
    object
        A lets-plot figure.
    """
    from lets_plot import (
        LetsPlot,
        aes,
        coord_flip,
        element_text,
        geom_errorbar,
        geom_hline,
        geom_point,
        geom_vline,
        ggplot,
        ggsize,
        ggtitle,
        position_dodge,
        theme,
        ylab,
    )

    LetsPlot.setup_html()

    df = df.reset_index().rename(columns={"fml": "Model"})
    ub, lb = 1 - alpha / 2, alpha / 2

    labels_dict = {} if labels is None else labels

    if not labels_dict or cat_template is not None:
        interactionSymbol = ":"
        df["Coefficient"] = df["Coefficient"].apply(
            lambda x: _relabel_expvar(
                x,
                labels_dict,
                interactionSymbol,
                cat_template if cat_template is not None else "",
            )
        )

    plot = (
        ggplot(df, aes(x="Coefficient", y="Estimate", color="Model"))
        + geom_point(position=position_dodge(0.5))
        + geom_errorbar(
            aes(ymin=str(round(lb * 100, 1)) + "%", ymax=str(round(ub * 100, 1)) + "%"),
            width=0.05,
            position=position_dodge(0.5),
        )
        + ylab(rf"Estimate and {round((1 - alpha) * 100, 1)}% Confidence Interval")
    )

    if flip_coord:
        plot += coord_flip()
    if yintercept is not None:
        plot += geom_hline(yintercept=yintercept, linetype="dashed", color="black")
    if xintercept is not None:
        plot += geom_vline(xintercept=xintercept, linetype="dashed", color="black")
    if figsize is not None:
        plot += ggsize(figsize[0], figsize[1])
    if rotate_xticks is not None:
        plot += theme(axis_text_x=element_text(angle=rotate_xticks))
    if title is not None:
        plot += ggtitle(title)

    return plot


def _coefplot_matplotlib(
    df: pd.DataFrame,
    figsize: tuple[int, int],
    alpha: float,
    yintercept: int | None = None,
    xintercept: int | None = None,
    rotate_xticks: float = 0,
    title: str | None = None,
    flip_coord: bool | None = True,
    labels: dict | None = None,
    cat_template: str | None = None,
    ax: plt.Axes | None = None,
    dodge: float = 0.5,
    **fig_kwargs,
) -> plt.Figure:
    """
    Plot model coefficients with confidence intervals, supporting multiple models.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the data used for the model fitting.
        Must include a 'fml' column identifying different models.
    figsize : tuple
        The size of the figure.
    alpha : float
        The significance level for the confidence intervals.
    yintercept : int or None, optional
        The value at which to draw a horizontal line on the plot.
    xintercept : int or None, optional
        The value at which to draw a vertical line on the plot.
    rotate_xticks : float, optional
        The angle in degrees to rotate the xticks labels. Default is 0 (no rotation).
    title : str, optional
        The title of the plot.
    flip_coord : bool, optional
        Whether to flip the coordinates of the plot. Default is True.
    labels : dict, optional
        A dictionary to relabel the variables. The keys are the original variable names and the values the new names.
    cat_template : str, optional
        Template to relabel categorical variables. None by default, which applies no relabeling.
        Other options include combinations of "{variable}" and "{value}", e.g. "{variable}::{value}"
        to mimic fixest encoding. But "{variable}--{value}" or "{variable}{value}" or just "{value}"
        are also possible.
    dodge : float, optional
        The amount to dodge each model's points by. Default is 0.1.
    fig_kwargs : dict
        Additional keyword arguments to pass to the matplotlib figure.

    Returns
    -------
    matplotlib.figure.Figure
        A matplotlib Figure object.
    """
    import matplotlib.pyplot as plt

    labels_dict = {} if labels is None else labels

    if not labels_dict or cat_template is not None:
        interactionSymbol = ":"
        df["Coefficient"] = df["Coefficient"].apply(
            lambda x: _relabel_expvar(
                x,
                labels_dict,
                interactionSymbol,
                cat_template if cat_template is not None else "",
            )
        )

    ub, lb = (f"{round(x * 100, 1)}%" for x in [1 - alpha / 2, alpha / 2])

    yintercept = yintercept if yintercept is not None else 0
    title = title if title is not None else "Coefficient Plot"

    if ax is None:
        f, ax = plt.subplots(figsize=figsize, **fig_kwargs)
    else:
        f = cast(plt.Figure, ax.get_figure())

    models = df["fml"].unique()
    is_multi_model = len(models) > 1

    colors = plt.get_cmap("jet")(np.linspace(0, 1, len(models)))
    color_dict = dict(zip(models, colors, strict=False))

    unique_coefficients = df["Coefficient"].unique()
    if is_multi_model:
        coef_positions = {coef: i for i, coef in enumerate(unique_coefficients)}
    dodge_start = -(len(models) - 1) * dodge / 2

    for i, (model, group) in enumerate(df.groupby("fml")):
        color = color_dict[model]

        if is_multi_model:
            dodge_val = dodge_start + i * dodge
            x_pos = [coef_positions[coef] + dodge_val for coef in group["Coefficient"]]
        else:
            x_pos = list(map(float, range(len(group))))

        err = [group["Estimate"] - group[lb], group[ub] - group["Estimate"]]

        if flip_coord:
            ax.errorbar(
                x=group["Estimate"],
                y=x_pos,
                xerr=err,
                fmt="o",
                capsize=5,
                color=color,
                label=model if is_multi_model else "Estimates",
            )
        else:
            ax.errorbar(
                y=group["Estimate"],
                x=x_pos,
                yerr=err,
                fmt="o",
                capsize=5,
                color=color,
                label=model if is_multi_model else "Estimates",
            )

    if flip_coord:
        ax.axvline(x=yintercept, color="black", linestyle="--")
        if xintercept is not None:
            ax.axhline(y=xintercept, color="black", linestyle="--")
        ax.set_xlabel(
            rf"Estimate and {round((1 - alpha) * 100, 1)}% Confidence Interval"
        )
        ax.set_ylabel("Coefficient")
        ax.set_yticks(range(len(unique_coefficients)))
        ax.set_yticklabels(unique_coefficients)
        ax.tick_params(axis="y", rotation=rotate_xticks)
    else:
        ax.axhline(y=yintercept, color="black", linestyle="--")
        if xintercept is not None:
            ax.axvline(x=xintercept, color="black", linestyle="--")
        ax.set_ylabel(
            rf"Estimate and {round((1 - alpha) * 100, 1)}% Confidence Interval"
        )
        ax.set_xlabel("Coefficient")
        ax.set_xticks(range(len(unique_coefficients)))
        ax.set_xticklabels(unique_coefficients)
        ax.tick_params(axis="x", rotation=rotate_xticks)

    ax.set_title(title)
    if is_multi_model:
        ax.legend()
    plt.tight_layout()
    plt.close()
    return f


def _qplot(
    data: pd.DataFrame,
    nrow: int | None = None,
    ncol: int | None = None,
    figsize: tuple[int, int] = (10, 6),
):
    """
    Plot coefficient estimates by quantile with shaded 95 % CIs.

    Parameters
    ----------
    data : DataFrame
        Columns required: ['Coefficient', 'quantile',
                          'Estimate', '2.5%', '97.5%'].
    nrow, ncol : int, optional
        Subplot layout.  Pass exactly one of them, or neither
        (defaults to a single row).
    figsize : tuple, optional
        Passed straight to ``plt.subplots``.

    Returns
    -------
    (Figure, ndarray[Axes])
        Handle to the created figure and axes.
    """
    import matplotlib.pyplot as plt

    if nrow is None and ncol is None:
        nrow = 1
    if (nrow is not None) and (ncol is not None):
        raise ValueError("Specify only one of nrow or ncol, not both.")

    coeffs = data["Coefficient"].unique().tolist()
    k = len(coeffs)

    if nrow is not None:
        assert nrow is not None
        rows, cols = nrow, math.ceil(k / nrow)
    else:
        assert ncol is not None
        cols, rows = ncol, math.ceil(k / ncol)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False, sharey="all")
    axes = axes.ravel()

    cmp = plt.get_cmap("Set1")

    for i, coef in enumerate(coeffs):
        ax = axes[i]
        sub = data.loc[data["Coefficient"] == coef].sort_values("quantile")

        q = sub["quantile"].to_numpy(float)
        est = sub["Estimate"].to_numpy(float)
        lo = sub["2.5%"].to_numpy(float)
        hi = sub["97.5%"].to_numpy(float)

        color = cmp(0)
        ax.plot(q, est, marker="o", label="Estimate", color=color)
        ax.fill_between(q, lo, hi, alpha=0.3, color=color)

        ax.axhline(0, color="black", lw=1, ls="--")
        ax.set_title(coef)
        ax.set_xlabel("Quantile")
        ax.set_ylabel("Coefficient (95 % CI)")

    for j in range(k, rows * cols):
        axes[j].set_visible(False)

    plt.tight_layout()
    return fig, axes


def _get_model_df(
    fxst: Feols | Fepois | Feiv,
    alpha: float,
    joint: str | bool | None,
    seed: int | None = None,
    rename_models: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Prepare a coefficient table for `_coefplot`.

    Parameters
    ----------
    fxst : Union[Feols, Fepois, Feiv]
        The fitted model.
    alpha : float
        The significance level for the confidence intervals.
    joint : Optional[Union[str, bool]]
        Whether to plot simultaneous confidence intervals for the coefficients. If `True`, simultaneous confidence intervals
        are plotted. If `False`, "standard" confidence intervals are plotted. If `both`, both are plotted in
        one figure. Default is `None`, which returns the standard confidence intervals. Note that this option is
        not available for objects of type `FixestMulti`, i.e. multiple estimation.
    seed : int, optional
        The seed for the random number generator. Default is `None`. Only used when `joint` is `True` or `both`.
    rename_models : dict, optional
        A dictionary to rename the models. The keys are the original model names and the values the new names.

    Returns
    -------
    pd.DataFrame
        The coefficient table prepared for plotting.
    """
    if rename_models is None:
        rename_models = {}

    df_model = fxst.tidy(alpha=alpha).reset_index()

    df_model["fml"] = fxst._model_name_plot
    df_model["fml"] = df_model["fml"].apply(lambda x: rename_models.get(x, x))

    if joint in ["both", True]:
        lb, ub = f"{alpha / 2 * 100:.1f}%", f"{(1 - alpha / 2) * 100:.1f}%"
        df_joint = fxst.confint(inference_type="simult", alpha=alpha, seed=seed)
        df_joint = df_joint.reset_index().rename(columns={"index": "Coefficient"})
        df_joint_full = (
            df_model.copy()
            .drop([lb, ub], axis=1)
            .merge(df_joint, on="Coefficient", how="left")
        )

        df_joint_full["fml"] += " (joint CIs)"  # type: ignore[operator]

        if joint == "both":
            df_model = pd.concat([df_model, df_joint_full], axis=0)
        else:
            df_model = df_joint_full

    return df_model
