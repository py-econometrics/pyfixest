from __future__ import annotations

import warnings
from collections.abc import Mapping

import pandas as pd

from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.models._result_accessor_mixin import TidyColumnAccessors
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois


class FixestMulti(TidyColumnAccessors):
    """Fitted-model container returned by a multiple-estimation call.

    Returned by `pf.feols()`, `pf.fepois()`, `pf.feglm()`, or `pf.quantreg()`
    whenever one call fits several models—through multiple dependent variables,
    stepwise operators (`sw()`, `sw0()`, `csw()`, `csw0()`, `mvsw()`), sample
    splits (`split`/`fsplit`), or multiple quantiles. Obtain it from an
    estimation function rather than instantiating it directly.

    Reporting methods such as `etable()`, `summary()`, and `coefplot()` act on
    every fitted model in the container, while `fetch_model()` and `to_list()`
    extract individual fits.

    Attributes
    ----------
    all_fitted_models : dict[str, Feols]
        Fitted models keyed by model formula (with the sample or quantile
        appended for split fits and quantile processes). Values are `Feols`
        instances or subclasses (`Feiv`, `Feglm`, `Fepois`, `Quantreg`).

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    fits = pf.feols("Y ~ X1 | csw0(f1, f2)", data)

    pf.etable(fits)
    ```

    Retrieve one fitted model to work with it on its own:

    ```{python}
    fit = fits.fetch_model(0, print_fml=False)
    fit.tidy()
    ```
    """

    def __init__(
        self, *, formula_dict: Mapping[str | None, list[FixestFormula]]
    ) -> None:
        """Create an empty container; the estimation runner adds the fitted models.

        Parameters
        ----------
        formula_dict : Mapping[str | None, list[FixestFormula]]
            The parsed formulas keyed by fixed-effects spec, kept only for the
            deprecated `FixestFormulaDict` attribute.
        """
        self._formula_dict = formula_dict

        self.all_fitted_models: dict[str, Feols | Fepois | Feiv] = {}

    @property
    def FixestFormulaDict(self) -> Mapping[str | None, list[FixestFormula]]:
        """Return the deprecated mapping of parsed model formulas.

        Use `fit.model.parsed_formula` on the fits from `models.to_list()`
        instead. Reading this property emits `PyfixestDeprecationWarning`.

        Returns
        -------
        Mapping[str | None, list[Formula]]
            Parsed model formulas keyed by fixed-effect terms.
        """
        warnings.warn(
            "`FixestFormulaDict` is deprecated and will be removed in a future "
            "release. Use `fit.model.parsed_formula` on the models returned by "
            "`to_list()` instead.",
            PyfixestDeprecationWarning,
            stacklevel=2,
        )
        return self._formula_dict

    def summary(self, **kwargs):
        """Print a summary for all fitted models.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.summary()` with this container
            as `models`.

        Returns
        -------
        None
            Prints the summary to standard output.

        See Also
        --------
        [pf.summary()](/reference/report.summary.qmd).
        """
        from pyfixest.report import summary

        return summary(models=self, **kwargs)

    def etable(self, **kwargs):
        """Create a regression table for all fitted models.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.etable()` with this container
            as `models`.

        Returns
        -------
        pandas.DataFrame, GT, Document, str, or None
            Output selected by `type`: Great Tables object, `DataFrame`,
            document, or text (Markdown prints and returns `None`). See
            [pf.etable()](/reference/report.etable.qmd) for output formats and
            options.

        See Also
        --------
        [pf.etable()](/reference/report.etable.qmd).
        """
        from pyfixest.report import etable

        return etable(models=self, **kwargs)

    def coefplot(self, **kwargs):
        """Plot coefficients across all fitted models.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.coefplot()` with this container
            as `models`.

        Returns
        -------
        matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
            Plot object from the selected backend. See
            [pf.coefplot()](/reference/report.coefplot.qmd) for options and
            saving examples.

        See Also
        --------
        [pf.coefplot()](/reference/report.coefplot.qmd).
        """
        from pyfixest.report import coefplot

        return coefplot(models=self, **kwargs)

    def iplot(self, **kwargs):
        """Plot coefficients generated by `i()` terms across all fitted models.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to `pf.iplot()` with this container
            as `models`.

        Returns
        -------
        matplotlib.figure.Figure or lets_plot.plot.core.PlotSpec
            Plot object from the selected backend. See
            [pf.iplot()](/reference/report.iplot.qmd) for options and saving
            examples.

        See Also
        --------
        [pf.iplot()](/reference/report.iplot.qmd).
        """
        from pyfixest.report import iplot

        return iplot(models=self, **kwargs)

    def to_list(self) -> list[Feols | Fepois | Feiv]:
        """Return a list of all fitted models.

        Returns
        -------
        list
            Fitted models in `all_fitted_models` insertion order (`Feols` or a
            subclass such as `Feiv`, `Feglm`, `Fepois`, or `Quantreg`).
        """
        return list(self.all_fitted_models.values())

    def vcov(
        self,
        vcov: str | dict[str, str],
        vcov_kwargs: dict[str, str | int] | None = None,
    ):
        """Update the inference of all fitted models in place.

        Updates every fitted model in the container as its own `vcov()` does,
        or none of them. See
        [Feols.vcov()](/reference/estimation.models.feols_.Feols.vcov.qmd) for
        options and per-model restrictions.

        Parameters
        ----------
        vcov : str or dict[str, str]
            Variance estimator: `"iid"`, `"hetero"`, `"HC1"`, `"HC2"`, `"HC3"`,
            `"NW"`, `"DK"` (`"nid"` for quantile regression), or a dict such as
            `{"CRV1": "clustervar"}` or `{"CRV3": "clustervar"}`.
        vcov_kwargs : dict[str, str | int], optional
            Additional arguments for HAC variance estimators: `"lag"`,
            `"time_id"`, and `"panel_id"`.

        Returns
        -------
        FixestMulti
            The same container, with updated inference on each fit.

        Notes
        -----
        The inference of every fit is computed before any fit changes. If one
        fit rejects the requested variance estimator or fails to compute it,
        the error is raised and all fits keep their inference.
        """
        models = list(self.all_fitted_models.values())
        updates = [
            model._compute_vcov_update(vcov=vcov, vcov_kwargs=vcov_kwargs)
            for model in models
        ]
        for model, update in zip(models, updates, strict=True):
            if update is not None:
                model._publish_inference(update)
        return self

    def tidy(self) -> pd.DataFrame:
        """Return the coefficient tables of all fitted models as one DataFrame.

        Returns
        -------
        pandas.DataFrame
            A DataFrame indexed by `fml` (model formula) and `Coefficient`,
            with columns `Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`,
            `2.5%`, and `97.5%`. Split fits add a `Sample` column.
        """
        res = []
        for x in list(self.all_fitted_models.keys()):
            fxst = self.all_fitted_models[x]
            df = fxst.tidy().reset_index()
            df["fml"] = fxst.model.formula
            res.append(df)

        return pd.concat(res, axis=0).set_index(["fml", "Coefficient"])

    def confint(self) -> pd.DataFrame:
        """Return 95% confidence intervals for all fitted models.

        Uses a fixed significance level of 0.05 (95% coverage). For another
        significance level, call `confint(alpha=...)` on individual fits from
        `to_list()`.

        Returns
        -------
        pandas.DataFrame
            A DataFrame with columns `2.5%` and `97.5%`, indexed by `fml` and
            `Coefficient`.
        """
        return self.tidy()[["2.5%", "97.5%"]]

    def wildboottest(
        self,
        reps: int,
        cluster: str | None = None,
        param: str | None = None,
        weights_type: str = "rademacher",
        impose_null: bool = True,
        bootstrap_type: str = "11",
        seed: int | None = None,
        k_adj: bool = True,
        G_adj: bool = True,
    ) -> pd.DataFrame:
        """Run a wild bootstrap test across all fitted models.

        See [Feols.wildboottest()](/reference/estimation.models.feols_.Feols.wildboottest.qmd)
        for options and supported estimators. Currently raises `ValueError`
        when combining per-model results; call `fit.wildboottest()` on
        each fit from `to_list()` as a workaround.

        Parameters
        ----------
        reps : int
            Number of bootstrap replications.
        cluster : str, optional
            Name of the cluster variable. Defaults to `None` (uses each fit's
            cluster variable, or runs a heteroskedastic wild bootstrap if
            unclustered).
        param : str
            Name of the coefficient to test. Required; passing `None` raises
            `ValueError`.
        weights_type : str, optional
            Bootstrap weights: `"rademacher"` (default), `"mammen"`, `"webb"`,
            or `"norm"`. The heteroskedastic bootstrap supports only
            `"rademacher"` and `"norm"`.
        impose_null : bool, optional
            Whether to impose the null hypothesis on the bootstrap DGP.
            Defaults to `True`.
        bootstrap_type : str, optional
            Bootstrap type: `"11"` (default) or `"31"`; the heteroskedastic
            bootstrap also accepts `"21"`.
        seed : int, optional
            Random seed for reproducibility. Defaults to `None`.
        k_adj : bool, optional
            Whether to apply the small-sample correction for the number of
            observations and regressors (cluster bootstrap only). Defaults to
            `True`.
        G_adj : bool, optional
            Whether to apply the small-sample correction for the number of
            clusters (cluster bootstrap only). Defaults to `True`.

        Returns
        -------
        pandas.DataFrame
            Intended to return a DataFrame of bootstrapped t-statistics and
            p-values indexed by model formula (currently raises `ValueError`;
            see above).
        """
        res_df = pd.DataFrame()
        for x in list(self.all_fitted_models.keys()):
            fxst = self.all_fitted_models[x]

            boot_res = fxst.wildboottest(
                reps,
                cluster,
                param,
                weights_type,
                impose_null,
                bootstrap_type,
                seed,
                k_adj,
                G_adj,
            )

            pvalue = boot_res["Pr(>|t|)"]
            tstat = boot_res["t value"]

            result_dict = {
                "fml": x,
                "param": param,
                "t value": tstat,
                "Pr(>|t|)": pvalue,
            }

            res_df = pd.concat([res_df, pd.DataFrame(result_dict)], axis=1)

        res_df = res_df.T.set_index("fml")

        return res_df

    def fetch_model(
        self, i: int | str, print_fml: bool | None = True
    ) -> Feols | Fepois:
        """Return one fitted model by position or key.

        Parameters
        ----------
        i : int or str
            Position of the model, or its key in `all_fitted_models`, e.g.
            `"Y ~ X1 | f1"`. Any other string is parsed as an integer position,
            so `"0"` returns the first model.
        print_fml : bool, optional
            Whether to print the model formula (`Model: ...`). Defaults to
            `True`.

        Returns
        -------
        Feols
            The selected fitted model (`Feols` or a subclass).
        """
        keys = list(self.all_fitted_models.keys())
        if isinstance(i, str):
            if i in self.all_fitted_models:
                i = keys.index(i)
            else:
                try:
                    i = int(i)
                except ValueError:
                    raise KeyError(
                        f"No fitted model with key {i!r}. Available keys: {keys}."
                    ) from None

        if not keys:
            raise IndexError(
                "fetch_model() cannot select a model because there are no fitted models."
            )
        if not -len(keys) <= i < len(keys):
            raise IndexError(
                f"fetch_model() index {i} is outside the bounds for {len(keys)} fitted "
                f"models. Use an index from {-len(keys)} to {len(keys) - 1} or pass a model key."
            )
        key = keys[i]
        if print_fml:
            print("Model: ", key)
        model = self.all_fitted_models[key]
        return model
