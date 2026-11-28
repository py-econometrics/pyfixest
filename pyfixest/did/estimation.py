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
    """
    Estimate Event Study Model.

    This function allows for the estimation of treatment effects using different
    estimators. It supports "twfe" for the two-way fixed effects estimator,
    "did2s" for Gardner's two-step DID2S estimator, and "saturated" for a
    saturated event-study specification with cohort-specific effects.

    Parameters
    ----------
    data : DataFrame
        The DataFrame containing all variables.
    yname : str
        The name of the dependent variable.
    idname : str
        The name of the id variable.
    tname : str
        Variable name for calendar period.
    gname : str
        Unit-specific time of initial treatment.
    cluster: Optional[str]
        The name of the cluster variable. If None, defaults to idname.
        With ``estimator="did2s"``, inference is fixed at estimation time, and
        post-estimation ``vcov()`` updates are rejected.
    xfml : str
        The formula for the regressors.
    estimator : str
        The estimator to use. Options are "did2s", "twfe", and "saturated".
    att : bool, optional
        If True, estimates the average treatment effect on the treated (ATT).
        If False, estimates the canonical event study design with all leads and
        lags. Default is True.

    Returns
    -------
    object
        A fitted model of class [Feols](/reference/estimation.models.feols_.Feols.qmd).
        With `estimator = "saturated"`, the fit additionally carries its
        [EventStudyDesign](/reference/did.saturated_twfe.EventStudyDesign.qmd) as
        `event_study_design` and provides the `aggregate()`, `iplot_aggregate()`,
        `iplot()`, and `test_treatment_heterogeneity()` methods.

    Examples
    --------
    ```{python}
    import pandas as pd
    import pyfixest as pf

    url = "https://raw.githubusercontent.com/py-econometrics/pyfixest/master/pyfixest/did/data/df_het.csv"
    df_het = pd.read_csv(url)

    fit_twfe = pf.event_study(
        df_het,
        yname="dep_var",
        idname="unit",
        tname="year",
        gname="g",
        estimator="twfe",
        att=True,
    )

    fit_twfe.tidy()

    # run saturated event study
    fit_twfe_saturated = pf.event_study(
        df_het,
        yname="dep_var",
        idname="unit",
        tname="year",
        gname="g",
        estimator="saturated",
    )

    fit_twfe_saturated.aggregate()
    fit_twfe_saturated.iplot_aggregate()
    ```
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

    fit.get_inference()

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
    """
    Estimate a Difference-in-Differences model using Gardner's two-step DID2S estimator.

    Parameters
    ----------
    data : pd.DataFrame
        The DataFrame containing all variables.
    yname : str
        The name of the dependent variable.
    first_stage : str
        The formula for the first stage, starting with '~'. It must not contain
        varying slopes such as `unit[year]`.
    second_stage : str
        The formula for the second stage, starting with '~'.
    treatment : str
        The name of the treatment variable.
    cluster : str
        The name of the cluster variable.
        Inference is fixed at estimation time, and
        post-estimation ``vcov()`` updates are rejected.
    weights : str, optional
        The name of the column in `data` that holds the analytic observation
        weights. They are used in both stages. Default is None, which weights
        all observations equally.

    Returns
    -------
    object
        A fitted model of class [Feols](/reference/estimation.models.feols_.Feols.qmd).

    Examples
    --------
    ```{python}
    import pandas as pd
    import numpy as np
    import pyfixest as pf

    url = "https://raw.githubusercontent.com/py-econometrics/pyfixest/master/pyfixest/did/data/df_het.csv"
    df_het = pd.read_csv(url)
    df_het.head()
    ```

    In a first step, we estimate a classical event study model:

    ```{python}
    # estimate the model
    fit = pf.did2s(
        df_het,
        yname="dep_var",
        first_stage="~ 0 | unit + year",
        second_stage="~i(rel_year, ref=-1.0)",
        treatment="treat",
        cluster="state",
    )

    fit.tidy().head()
    ```

    We can also inspect the model visually:

    ```{python}
    fit.iplot(figsize= [1200, 400], coord_flip=False).show()
    ```

    To estimate a pooled effect, we need to slightly update the second stage formula:

    ```{python}
    fit = pf.did2s(
        df_het,
        yname="dep_var",
        first_stage="~ 0 | unit + year",
        second_stage="~i(treat)",
        treatment="treat",
        cluster="state"
    )
    fit.tidy().head()
    ```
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
    fit.get_inference()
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
    """
    Local projections approach to estimation.

    Estimate a Difference-in-Differences / Event Study Model via the Local
    Projections Approach.

    Parameters
    ----------
    data : DataFrame
        The DataFrame containing all variables.
    yname : str
        The name of the dependent variable.
    idname : str
        The name of the id variable.
    tname : str
        Variable name for calendar period.
    gname : str
        Unit-specific time of initial treatment.
    vcov : str, dict, optional
        The type of inference to employ. Defaults to {"CRV1": idname}.
        Options include "iid", "hetero", or a dictionary like {"CRV1": idname}.
    pre_window : int, optional
        The earliest event time to estimate, given as a negative number. For
        example, `pre_window=-20` estimates event times -20 through -2 (event
        time -1 is the reference). It must equal an event time that occurs in
        the data. Default is the minimum event time in the data. Unused during
        estimation when `att=True` (still validated against observed event
        times).
    post_window : int, optional
        The latest event time to estimate, given as a non-negative number. For
        example, `post_window=20` estimates event times 0 through 20 (with
        `att=True`, the pooled ATT over these event times). It must equal an
        event time that occurs in the data. Default is the maximum event time
        in the data.
    never_treated : int, optional
        Value in gname indicating units never treated. Default is 0.
    att : bool, optional
        If True, estimates the pooled average treatment effect on the treated (ATT).
        Default is True.
    xfml : str, optional
        Formula for the regressors. Not yet supported.

    Returns
    -------
    DataFrame
        A DataFrame with the estimated coefficients.

    Examples
    --------
    ```{python}
    import pandas as pd
    import pyfixest as pf

    url = "https://raw.githubusercontent.com/py-econometrics/pyfixest/master/pyfixest/did/data/df_het.csv"
    df_het = pd.read_csv(url)

    fit = pf.lpdid(
        df_het,
        yname="dep_var",
        idname="unit",
        tname="year",
        gname="g",
        vcov={"CRV1": "state"},
        pre_window=-20,
        post_window=20,
        att=False
    )

    fit.tidy().head()
    fit.iplot(figsize= [1200, 400], coord_flip=False).show()
    ```

    To get the ATT, set `att=True`:

    ```{python}
    fit = pf.lpdid(
        df_het,
        yname="dep_var",
        idname="unit",
        tname="year",
        gname="g",
        vcov={"CRV1": "state"},
        pre_window=-20,
        post_window=20,
        att=True
    )
    fit.tidy()
    ```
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
