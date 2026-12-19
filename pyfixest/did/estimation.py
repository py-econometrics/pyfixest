from __future__ import annotations

from dataclasses import replace

import pandas as pd

from pyfixest.did.did2s import DID2S, _did2s_estimate
from pyfixest.did.lpdid import LPDID
from pyfixest.did.saturated_twfe import SaturatedEventStudy
from pyfixest.did.twfe import TWFE
from pyfixest.estimation.internals.literals import VcovTypeOptions
from pyfixest.estimation.models.feols_ import Feols


def event_study(
    data: pd.DataFrame,
    yname: str,
    idname: str,
    tname: str,
    gname: str,
    xfml: str | None = None,
    cluster: str | None = None,
    estimator: str | None = "twfe",
    att: bool | None = True,
):
    r"""
    Estimate a difference-in-differences or event-study model.

    Supports three estimators: `"twfe"` for two-way fixed effects, `"did2s"`
    for Gardner's (2022, [arXiv](https://arxiv.org/abs/2207.05943)) two-stage
    estimator, and `"saturated"` for the cohort-interacted event study of Sun
    and Abraham (2021,
    [Journal of Econometrics](https://doi.org/10.1016/j.jeconom.2020.09.006)).

    By default, `"twfe"` and `"did2s"` fit a static model with a single
    `is_treated` coefficient, whereas `"saturated"` fits one coefficient per
    cohort and event time. With `att=False`, `"twfe"` fits a dynamic event
    study instead; see `att`. For a dynamic DID2S event study, call
    [pf.did2s()](/reference/did.estimation.did2s.qmd) directly.

    Parameters
    ----------
    data : DataFrame
        Panel `DataFrame` containing all variables.
    yname : str
        Name of the outcome variable.
    idname : str
        Name of the panel unit column.
    tname : str
        Name of the calendar period column.
    gname : str
        Unit-specific first treated period on the same numeric scale as
        `tname`, with `0` for never-treated units. Use consecutive integer
        periods (such as calendar years) so that `tname - gname` equals event
        time.
    xfml : str, optional
        Formula for additional regressors, e.g. `"X1 + X2"`. Defaults to
        `None`. Used by every estimator.
    cluster : str, optional
        Name of the cluster variable. Defaults to `idname` when `None`. With
        `estimator="did2s"`, inference is fixed at estimation time and
        post-estimation `vcov()` updates are rejected.
    estimator : str, optional
        Estimator to use: `"twfe"` (default), `"did2s"`, or `"saturated"`.
    att : bool, optional
        Defaults to `True`. With `estimator="twfe"`, `True` fits the static
        model with a single `is_treated` coefficient, and `False` fits a
        dynamic event study with one `rel_time::k` coefficient per event time
        `k` (leads and lags), relative to the period before treatment
        (`k = -1`). Never-treated units, and cohorts first treated after the
        last period of the panel, have no event time: they are kept as
        never-treated controls with every event-time indicator set to zero.
        `"did2s"` and `"saturated"` ignore `att`.

    Returns
    -------
    Feols
        A fitted [Feols](/reference/estimation.models.feols_.Feols.qmd) model.
        With `estimator="saturated"`, the fit also carries
        [EventStudyDesign](/reference/did.saturated_twfe.EventStudyDesign.qmd)
        as `fit.event_study_design` and exposes `aggregate()`,
        `iplot_aggregate()`, `iplot()`, and `test_treatment_heterogeneity()`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
    fit = pf.event_study(
        data, yname="log_earnings", idname="unit", tname="year", gname="g",
        estimator="twfe",
    )
    fit.tidy()
    ```

    For a dynamic TWFE event study with leads and lags, set `att=False`:

    ```{python}
    fit_dynamic = pf.event_study(
        data, yname="log_earnings", idname="unit", tname="year", gname="g",
        estimator="twfe", att=False,
    )
    fit_dynamic.tidy().head()
    ```

    For cohort-specific event-time curves, choose the saturated estimator:

    ```{python}
    fit_saturated = pf.event_study(
        data, yname="log_earnings", idname="unit", tname="year", gname="g",
        estimator="saturated",
    )
    fit_saturated.aggregate().head()
    ```

    See Also
    --------
    [pf.did2s()](/reference/did.estimation.did2s.qmd) : Fit a dynamic or pooled two-stage DiD model directly.
    [pf.panelview()](/reference/did.visualize.panelview.qmd) : Inspect treatment timing before fitting.
    [Difference-in-differences tutorial](/tutorials/difference-in-differences.qmd) : Compare estimators and event-time plots.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame; got {type(data).__name__}.")
    for name, value in (
        ("yname", yname),
        ("idname", idname),
        ("tname", tname),
        ("gname", gname),
    ):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string; got {value!r}.")
    if not (isinstance(xfml, str) or xfml is None):
        raise TypeError(f"xfml must be a string or None; got {xfml!r}.")
    if not isinstance(estimator, str):
        raise TypeError(
            "estimator must be a string, one of 'twfe', 'did2s', or 'saturated'; "
            f"got {estimator!r}."
        )
    if estimator not in ("twfe", "did2s", "saturated"):
        raise ValueError(
            "estimator must be one of 'twfe', 'did2s', or 'saturated'; "
            f"got {estimator!r}."
        )
    if not isinstance(att, bool):
        raise TypeError(f"att must be a boolean; got {att!r}.")
    if not (isinstance(cluster, str) or cluster is None):
        raise TypeError(f"cluster must be a string or None; got {cluster!r}.")

    cluster = idname if cluster is None else cluster

    if estimator == "did2s":
        did2s = DID2S(
            data=data,
            yname=yname,
            idname=idname,
            tname=tname,
            gname=gname,
            xfml=xfml,
            att=att,
            cluster=cluster,
        )

        fit = did2s.estimate()
        _mark_as_did2s(fit)

    elif estimator == "twfe":
        twfe = TWFE(
            data=data,
            yname=yname,
            idname=idname,
            tname=tname,
            gname=gname,
            xfml=xfml,
            att=att,
            cluster=cluster,
        )
        fit = twfe.estimate()

        fit.vcov(vcov={"CRV1": cluster})
        fit.model = replace(fit.model, method="twfe")
        # ritest(), update(), and SAVI have not supported event-study fits.
        fit.capabilities = replace(
            fit.capabilities,
            randomization_inference=False,
            sherman_morrison_update=False,
            anytime_valid_inference=False,
        )

    elif estimator == "saturated":
        saturated = SaturatedEventStudy(
            data=data,
            yname=yname,
            idname=idname,
            tname=tname,
            gname=gname,
            xfml=xfml,
            att=att,
            cluster=cluster,
        )
        fit = saturated.estimate()
        fit.vcov(vcov={"CRV1": cluster})

        fit.model = replace(fit.model, method="saturated")
        # ritest(), update(), and SAVI have not supported event-study fits.
        fit.capabilities = replace(
            fit.capabilities,
            randomization_inference=False,
            sherman_morrison_update=False,
            anytime_valid_inference=False,
        )
        fit.iplot = saturated.iplot.__get__(fit, type(fit))  # type: ignore
        test_treatment_heterogeneity = saturated.test_treatment_heterogeneity.__get__(
            fit, type(fit)
        )
        fit.test_treatment_heterogeneity = test_treatment_heterogeneity  # type: ignore
        fit.aggregate = saturated.aggregate.__get__(fit, type(fit))  # type: ignore
        fit.iplot_aggregate = saturated.iplot_aggregate.__get__(fit, type(fit))  # type: ignore

    return fit


def did2s(
    data: pd.DataFrame,
    yname: str,
    first_stage: str,
    second_stage: str,
    treatment: str,
    cluster: str,
    weights: str | None = None,
):
    r"""
    Estimate a difference-in-differences model with Gardner's two-stage DID2S estimator.

    Implements Gardner (2022, [arXiv](https://arxiv.org/abs/2207.05943)): the
    first stage estimates fixed effects (and any first-stage regressors) on
    untreated observations, and the second stage regresses the outcome minus
    those first-stage fitted values on the treatment terms.

    Parameters
    ----------
    data : pd.DataFrame
        Panel `DataFrame` containing all variables.
    yname : str
        Name of the outcome variable.
    first_stage : str
        First-stage formula starting with `~`, e.g. `"~ 0 | unit + year"`. Must
        include fixed effects and must not include varying slopes such as
        `unit[year]`.
    second_stage : str
        Second-stage formula starting with `~`. Must not contain fixed effects
        and must not suppress the intercept (`0` or `-1`).
    treatment : str
        Name of the treatment column, coded as boolean or 0/1 numeric with
        untreated observations `False` or `0`. The first stage is fitted on
        untreated observations.
    cluster : str
        Name of the cluster variable. Inference is fixed at estimation time,
        and post-estimation `vcov()` updates are rejected.
    weights : str, optional
        Name of the column in `data` holding analytic observation weights, used
        in both stages. Defaults to `None` (equal weights).

    Returns
    -------
    Feols
        A fitted [Feols](/reference/estimation.models.feols_.Feols.qmd) model.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
    fit = pf.did2s(
        data, yname="log_earnings",
        first_stage="~ 0 | unit + year",
        second_stage="~ i(rel_year, ref=-1)",
        treatment="treat", cluster="country",
    )
    fit.tidy().head()
    ```

    Plot the dynamic effects, or replace the second stage for a pooled effect:

    ```{python}
    pf.iplot(fit, coord_flip=False, plot_backend="matplotlib")
    pooled = pf.did2s(
        data, yname="log_earnings", first_stage="~ 0 | unit + year",
        second_stage="~ treat", treatment="treat", cluster="country",
    )
    pooled.tidy()
    ```

    See Also
    --------
    [pf.event_study()](/reference/did.estimation.event_study.qmd) : Fit a static or saturated event-study model.
    [pf.panelview()](/reference/did.visualize.panelview.qmd) : Inspect treatment timing before fitting.
    [Difference-in-differences tutorial](/tutorials/difference-in-differences.qmd) : Compare estimators and event-time plots.
    """
    fit = _did2s_estimate(
        data=data.copy(),
        yname=yname,
        _first_stage=first_stage,
        _second_stage=second_stage,
        treatment=treatment,
        cluster=cluster,
        weights=weights,
    )
    _mark_as_did2s(fit)

    return fit


def _mark_as_did2s(fit: Feols) -> None:
    """Record that a fit came from the DID2S estimator."""
    fit.model = replace(fit.model, method="did2s")
    fit.capabilities = replace(
        fit.capabilities,
        covariance_update=False,
        hac_inference=False,
        multiway_clustering=False,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=False,
        prediction_inference=False,
        fixed_effect_recovery=False,
        randomization_inference=False,
        sherman_morrison_update=False,
        crv3_inference=False,
        anytime_valid_inference=False,
    )


def lpdid(
    data: pd.DataFrame,
    yname: str,
    idname: str,
    tname: str,
    gname: str,
    vcov: VcovTypeOptions | dict[str, str] | None = None,
    pre_window: int | None = None,
    post_window: int | None = None,
    never_treated: int = 0,
    att: bool = True,
    xfml=None,
) -> LPDID:
    r"""
    Estimate a difference-in-differences or event-study model via local projections.

    Implements the local projections approach of Dube, Girardi, Jordà, and
    Taylor (2023, [NBER Working Paper 31184](https://www.nber.org/papers/w31184)).

    Parameters
    ----------
    data : DataFrame
        Panel `DataFrame` containing all variables.
    yname : str
        Name of the outcome variable.
    idname : str
        Name of the panel unit column.
    tname : str
        Name of the calendar period column.
    gname : str
        Unit-specific first treated period.
    vcov : str, dict, optional
        Variance estimator to use. Defaults to `{"CRV1": idname}`. Options
        include `"iid"`, `"hetero"`, or a cluster dict such as
        `{"CRV1": idname}`.
    pre_window : int, optional
        Earliest event time to estimate, as a negative integer (for example,
        `pre_window=-20` estimates event times `-20` through `-2`, with `-1`
        as the reference). Must match an observed event time. Defaults to the
        minimum event time in the data. Unused when `att=True` (still validated
        against observed event times).
    post_window : int, optional
        Latest event time to estimate, as a non-negative integer (for example,
        `post_window=20` estimates event times `0` through `20`, or the pooled
        ATT over those horizons when `att=True`). Must match an observed event
        time. Defaults to the maximum event time in the data.
    never_treated : int, optional
        Value in `gname` marking never-treated units. Defaults to `0`.
    att : bool, optional
        If `True` (default), estimate a single pooled ATT over event times `0`
        through `post_window`. If `False`, estimate one coefficient per event
        time from `pre_window` through `post_window`.
    xfml : str, optional
        Formula for additional regressors, e.g. `"X1 + X2"`, added to every
        local projection model. Defaults to `None`.

    Returns
    -------
    LPDID
        A fitted [LPDID](/reference/did.lpdid.LPDID.qmd) model. Call `tidy()`
        for the coefficient table and `iplot()` to plot the estimates.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_motherhood_event_study_data(n_per_country=8, seed=2026)
    fit = pf.lpdid(
        data, yname="log_earnings", idname="unit", tname="year", gname="g",
        vcov={"CRV1": "country"}, pre_window=-3, post_window=3, att=False,
    )
    fit.tidy()
    fit.iplot(plot_backend="matplotlib", coord_flip=False)
    ```

    For a pooled effect over event times 0 through 3:

    ```{python}
    pooled = pf.lpdid(
        data, yname="log_earnings", idname="unit", tname="year", gname="g",
        vcov={"CRV1": "country"}, post_window=3, att=True,
    )
    pooled.tidy()
    ```

    See Also
    --------
    [pf.event_study()](/reference/did.estimation.event_study.qmd) : Fit a static or saturated event-study model.
    [pf.panelview()](/reference/did.visualize.panelview.qmd) : Inspect treatment timing before fitting.
    [Difference-in-differences tutorial](/tutorials/difference-in-differences.qmd) : Compare estimators and event-time plots.
    """
    FIT = LPDID(
        data=data,
        yname=yname,
        idname=idname,
        tname=tname,
        gname=gname,
        cluster="",
        vcov=vcov,
        pre_window=pre_window,
        post_window=post_window,
        never_treated=never_treated,
        att=att,
        xfml=xfml,
    )

    FIT.estimate()

    return FIT
