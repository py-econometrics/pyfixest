from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pandas as pd

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


def panelview(
    data: pd.DataFrame,
    unit: str,
    time: str,
    treat: str,
    outcome: str | None = None,
    collapse_to_cohort: bool | None = False,
    subsamp: int | None = None,
    units_to_plot: list | None = None,
    sort_by_timing: bool | None = False,
    xlab: str | None = None,
    ylab: str | None = None,
    figsize: tuple | None = (11, 3),
    noticks: bool | None = False,
    title: str | None = None,
    legend: bool | None = False,
    ax: plt.Axes | None = None,
    xlim: tuple | None = None,
    ylim: tuple | None = None,
) -> plt.Axes:
    r"""
    Plot panel treatment status or outcome histories across periods for each unit.

    Parameters
    ----------
    data : pandas.DataFrame
        Panel `DataFrame` containing the variables to plot.
    unit : str
        Column name identifying panel units.
    time : str
        Column name identifying calendar periods.
    treat : str
        Column holding binary treatment status (boolean or 0/1), with no
        missing values.
    outcome : str, optional
        Column name of an outcome variable. When provided, plots outcome paths
        instead of the treatment status matrix.
    collapse_to_cohort : bool, optional
        If `True`, collapse units with identical treatment paths into cohorts.
        Cannot be combined with `subsamp` or `units_to_plot` (raises
        `ValueError`). Defaults to `False`.
    subsamp : int, optional
        Number of units to sample randomly for display. Defaults to `None`
        (plot all units). When combined with `units_to_plot` on an outcome
        plot, sampling runs after filtering to `units_to_plot`.
    units_to_plot : list, optional
        Unit identifiers to include in the outcome plot. Ignored on the
        treatment plot unless combined with `collapse_to_cohort=True`, which
        raises `ValueError`. Defaults to `None` (all units, subject to
        `subsamp`).
    sort_by_timing : bool, optional
        If `True`, sort rows (units, or cohorts when `collapse_to_cohort=True`)
        by first treated period, with never-treated rows last. Applies only to
        the treatment plot; ignored when `outcome` is given. Defaults to
        `False`.
    xlab : str, optional
        Label for the x-axis. When `None`, defaults to `time` on the outcome
        plot and leaves the label blank on the treatment plot.
    ylab : str, optional
        Label for the y-axis. When `None`, defaults to `outcome` on the outcome
        plot and leaves the label blank on the treatment plot.
    figsize : tuple, optional
        Figure `(width, height)` in inches when `ax` is `None`. Defaults to
        `(11, 3)`.
    noticks : bool, optional
        If `True`, hide axis ticks on the treatment plot (ignored when
        `outcome` is given). Defaults to `False`.
    title : str, optional
        Plot title. When `None`, displays
        `"Outcome over Time with Treatment Effect"` on the outcome plot and no
        title on the treatment plot.
    legend : bool, optional
        Whether to display a legend. Defaults to `False`.
    ax : matplotlib.pyplot.Axes, optional
        Existing Matplotlib axes to draw on. Defaults to `None` (creates a new
        figure).
    xlim : tuple, optional
        Limits for the outcome plot x-axis; ignored on the treatment plot.
    ylim : tuple, optional
        Limits for the outcome plot y-axis; ignored on the treatment plot.

    Returns
    -------
    matplotlib.pyplot.Axes
        Axes containing the panel view plot.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
    ax = pf.panelview(
        data, unit="unit", time="year", treat="treat",
        collapse_to_cohort=True, sort_by_timing=True, title="Treatment timing",
    )
    ax
    ```

    To plot outcome histories for selected units:

    ```{python}
    pf.panelview(
        data, unit="unit", time="year", treat="treat", outcome="log_earnings",
        units_to_plot=[1, 2, 3], title="Outcome histories",
    )
    ```

    See Also
    --------
    [event_study()](/reference/did.estimation.event_study.qmd) : Estimate static or cohort-specific treatment effects.
    [Example data](/reference-guide/example-data.qmd) : Choose a panel dataset.
    [Difference-in-differences tutorial](/tutorials/difference-in-differences.qmd) : Inspect timing before estimation.
    """
    for option, col in (("unit", unit), ("time", time), ("treat", treat)):
        if col not in data.columns:
            raise ValueError(
                f"panelview() {option}={col!r} is absent from data. "
                f"Pass an existing column name to {option}."
            )
    if outcome and outcome not in data.columns:
        raise ValueError(
            f"panelview() outcome={outcome!r} is absent from data. "
            "Pass an existing column name to outcome."
        )

    if collapse_to_cohort and (subsamp or units_to_plot):
        raise ValueError(
            "Cannot use 'collapse_to_cohort' together with 'subsamp' or 'units_to_plot'."
        )
    if data[treat].isna().any():
        raise ValueError(
            f"Column '{treat}' contains missing values. "
            "Please drop them before calling panelview."
        )
    unique_vals = set(data[treat].unique())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Column '{treat}' must be binary (bool or 0/1 integer). "
            f"Found values: {unique_vals}"
        )
    # Normalize treat to boolean to handle integer (0/1) columns robustly
    data = data.copy()
    data[treat] = data[treat].astype(bool)

    if outcome:
        data_pivot = _prepare_panelview_df_for_outcome_plot(
            data=data,
            unit=unit,
            time=time,
            treat=treat,
            outcome=outcome,
            subsamp=subsamp,
            collapse_to_cohort=collapse_to_cohort,
            units_to_plot=units_to_plot,
        )

        return _plot_panelview_output_plot(
            data_pivot=data_pivot,
            data=data,
            unit=unit,
            time=time,
            treat=treat,
            outcome=outcome,
            collapse_to_cohort=collapse_to_cohort,
            ax=ax,
            xlab=xlab,
            ylab=ylab,
            title=title,
            legend=legend,
            xlim=xlim,
            ylim=ylim,
            figsize=figsize,
        )

    else:
        treatment_quilt = _prepare_df_for_panelview(
            data=data,
            unit=unit,
            time=time,
            treat=treat,
            subsamp=subsamp,
            collapse_to_cohort=collapse_to_cohort,
            sort_by_timing=sort_by_timing,
        )

        return _plot_panelview(
            treatment_quilt=treatment_quilt,
            ax=ax,
            xlab=xlab,
            ylab=ylab,
            figsize=figsize,
            legend=legend,
            noticks=noticks,
            title=title,
        )


def _prepare_panelview_df_for_outcome_plot(
    data: pd.DataFrame,
    unit: str,
    time: str,
    treat: str,
    outcome: str,
    subsamp: int | None = None,
    collapse_to_cohort: bool | None = None,
    units_to_plot: list[str] | None = None,
) -> pd.DataFrame:
    if units_to_plot:
        data = data[data[unit].isin(units_to_plot)]

    data_pivot = data.pivot(index=unit, columns=time, values=outcome)

    if subsamp:
        data_pivot = data_pivot.sample(subsamp)

    if collapse_to_cohort:

        def get_treatment_start(x: pd.DataFrame) -> pd.Timestamp:
            return x[x[treat]][time].min()

        treatment_starts_series = cast(
            pd.Series, data.groupby(unit).apply(get_treatment_start)
        )
        treatment_starts = treatment_starts_series.reset_index(name="treatment_start")

        data = data.merge(treatment_starts, on=unit, how="left")
        data_agg = (
            data.groupby(["treatment_start", time], dropna=False)[outcome]
            .mean()
            .reset_index()
        )

        data_agg[treat] = data_agg.apply(
            lambda row: (
                row[time] >= row["treatment_start"]
                if pd.notna(row["treatment_start"])
                else False
            ),
            axis=1,
        )

        data_agg = data_agg.rename(columns={"treatment_start": unit})
        data_agg[unit] = data_agg[unit].fillna("no_treatment")
        data = data_agg.copy()
        data_pivot = data_agg.pivot(index=unit, columns=time, values=outcome)

    return data_pivot


def _plot_panelview_output_plot(
    data: pd.DataFrame,
    data_pivot: pd.DataFrame,
    unit: str,
    time: str,
    treat: str,
    outcome: str,
    collapse_to_cohort: bool | None = None,
    ax: plt.Axes | None = None,
    xlab: str | None = None,
    ylab: str | None = None,
    title: str | None = None,
    legend: bool | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple | None = (11, 3),
) -> plt.Axes:
    import matplotlib.pyplot as plt

    if not ax:
        _, ax = plt.subplots(figsize=figsize)
    for unit_id in data_pivot.index:
        unit_data = data_pivot.loc[unit_id]
        if collapse_to_cohort:
            treatment_times = data[(data[time] == unit_id) & (data[treat])][time]
        else:
            treatment_times = data[(data[unit] == unit_id) & (data[treat])][time]

        if treatment_times.empty:
            ax.plot(
                unit_data.index,
                unit_data.values,
                color="#999999",
                linewidth=0.5,
                alpha=0.5,
            )
        else:
            treatment_start = treatment_times.min()

            ax.plot(
                unit_data.index,
                unit_data.values,
                color="#FF8343",
                linewidth=0.5,
                label=f"Unit {unit_id}" if legend else None,
                alpha=0.5,
            )
            ax.plot(
                unit_data.index[unit_data.index >= treatment_start],
                unit_data.values[unit_data.index >= treatment_start],
                color="#ff0000",
                linewidth=0.9,
                alpha=0.5,
            )

    ax.set_xlabel(xlab if xlab else time)
    ax.set_ylabel(ylab if ylab else outcome)
    ax.set_title(
        title if title else "Outcome over Time with Treatment Effect",
        fontweight="bold",
    )
    ax.grid(True, color="#e0e0e0", linewidth=0.3, linestyle="-")
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    if legend:
        custom_lines = [
            plt.Line2D([0], [0], color="#999999", lw=1.5),
            plt.Line2D([0], [0], color="#FF8343", lw=1.5),
            plt.Line2D([0], [0], color="#ff0000", lw=1.5),
        ]
        ax.legend(
            custom_lines,
            ["Control", "Treatment (Pre)", "Treatment (Post)"],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            frameon=False,
        )

    return ax


def _prepare_df_for_panelview(
    data: pd.DataFrame,
    unit: str,
    time: str,
    treat: str,
    subsamp: int | None = None,
    collapse_to_cohort: bool | None = None,
    sort_by_timing: bool | None = None,
) -> pd.DataFrame:
    treatment_quilt = data.pivot(index=unit, columns=time, values=treat)
    treatment_quilt = treatment_quilt.sample(subsamp) if subsamp else treatment_quilt
    if collapse_to_cohort:
        treatment_quilt = treatment_quilt.drop_duplicates()
    if sort_by_timing:
        first_treated = treatment_quilt.apply(
            lambda row: row.argmax() if row.any() else len(row), axis=1
        )
        treatment_quilt = treatment_quilt.loc[first_treated.sort_values().index]

    return treatment_quilt


def _plot_panelview(
    treatment_quilt: pd.DataFrame,
    ax: plt.Axes | None = None,
    xlab: str | None = None,
    ylab: str | None = None,
    figsize: tuple | None = (11, 3),
    legend: bool | None = False,
    noticks: bool | None = False,
    title: str | None = None,
) -> plt.Axes:
    import matplotlib.pyplot as plt

    if not ax:
        _, ax = plt.subplots(figsize=figsize)
    cax = ax.matshow(treatment_quilt, cmap="viridis", aspect="auto")
    if legend:
        ax.figure.colorbar(cax, ax=ax)
    ax.set_xlabel(xlab) if xlab else None
    ax.set_ylabel(ylab) if ylab else None

    if noticks:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        ax.set_title(title)

    return ax
