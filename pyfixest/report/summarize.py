from __future__ import annotations

from contextlib import nullcontext
from numbers import Real
from typing import TYPE_CHECKING, cast

import maketables
import numpy as np
import pandas as pd

from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.internals.literals import InferenceType
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.report.utils import _post_processing_input_checks
from pyfixest.utils.dev_utils import _select_order_coefs

if TYPE_CHECKING:
    from docx.document import Document
    from great_tables import GT

ModelInputType = FixestMulti | Feols | Fepois | Feiv | list[Feols | Fepois | Feiv]

_METHOD_DISPLAY_NAMES: dict[str, str] = {
    "fepois": "Poisson",
    "feglm-logit": "Logit",
    "feglm-probit": "Probit",
    "feglm-gaussian": "Gaussian",
    "twfe": "TWFE",
    "did2s": "DID2S",
}


def _get_estimation_method_name(fxst: Feols) -> str:
    """Get the display name for an estimation method."""
    method = fxst.model.method
    if method == "feols":
        return "IV" if fxst.model.is_iv else "OLS"
    if "quantreg" in method:
        return f"quantreg: q = {fxst.options.quantile}"  # type: ignore
    if method in _METHOD_DISPLAY_NAMES:
        return _METHOD_DISPLAY_NAMES[method]
    raise ValueError(
        f"summary() does not support {method!r} fits yet; please report this "
        "pyfixest bug."
    )


def etable(
    models: ModelInputType,
    type: str = "gt",
    signif_code: list | None = None,
    coef_fmt: str | None = None,
    custom_stats: dict | None = None,
    custom_model_stats: dict | None = None,
    keep: list | str | None = None,
    drop: list | str | None = None,
    exact_match: bool | None = False,
    labels: dict | None = None,
    cat_template: str | None = None,
    show_fe: bool | None = True,
    felabels: dict | None = None,
    fe_present: str = "x",
    fe_absent: str = "-",
    notes: str = "",
    model_heads: list | None = None,
    head_order: str | None = "dh",
    file_name: str | None = None,
    docx_style: dict[str, object] | None = None,
    **kwargs,
) -> pd.DataFrame | GT | Document | str | None:
    r"""
    Generate a table summarizing the results of multiple regression models.

    This function uses the maketables package internally to create publication-ready
    regression tables. It supports various output formats including HTML (via Great Tables),
    markdown, LaTeX, Typst, and Word.

    Parameters
    ----------
    models : Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list
        A fitted model, a list of fitted models, or the `FixestMulti`
        result of multiple estimation.
        The models to be summarized in the table.
    type : str, optional
        Output format: `"df"` (pandas `DataFrame`), `"md"` (printed Markdown),
        `"html"` (HTML string), `"gt"` (Great Tables, default), `"tex"`
        (LaTeX), `"typst"` (Typst), or `"docx"` (editable Word document).
    signif_code : list, optional
        Significance levels for the stars. Default is `None`, which sets
        `[0.001, 0.01, 0.05]`. Must be a list of three increasing values between
        0 and 1; an empty list is not accepted. Note that stars are only
        rendered if `coef_fmt` includes `*` on a statistic token, for example
        `b*` or `b:.3f*`.
    coef_fmt : str, optional
        The format of the coefficient (b), standard error (se), t-stats (t), and
        p-value (p). Default is inherited from maketables.
        To render significance stars, include `*` on the relevant token, following
        maketables syntax, for example `"b:.3f* \n (se:.3f)"` with 3 decimal places.
        Spaces ` `, parentheses `()`, brackets `[]`, newlines `\n` are supported.
        For further available formatting rules, see `maketables.ETable`.
    custom_stats: dict, optional
        A dictionary of custom statistics that can be used in the `coef_fmt` string to be displayed
        in the coefficient cells analogously to `b`, `se` etc. The keys are the names of the custom
        statistics, and the values are lists of lists, where each inner list contains the custom
        statistic values for all coefficients each model.
        Note that `b`, `se`, `t`, or `p` are reserved and cannot be used as keys.
    custom_model_stats: dict, optional
        A dictionary of custom model statistics or model information displayed in a new line in the
        bottom panel of the table. The keys are the names of the statistics (i.e. entry in the first column)
        and the values are lists of the same length as the number of models. Default is `None`.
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
    labels: dict, optional
        A dictionary to relabel the variables. The keys in this dictionary are the
        original coefficient names, available from `fit.coef().index`;
        values are the names to display.
        Note that interaction terms will also be relabeled using the labels of the individual variables.
        The command is applied after the `keep` and `drop` commands.
    cat_template: str, optional
        Template to relabel categorical variables. `None` by default, which uses
        the maketables default "{variable}={value}" (e.g. the level
        `Admin` of `job` is shown as `job=Admin`). Other options include combinations of
        `{variable}` and `{value}`, e.g. `{variable}::{value}`,
        `{variable}--{value}`, `{variable}{value}` or just `{value}`.
    show_fe: bool, optional
        Whether to show the rows with fixed effects markers. Default is `True`.
    felabels: dict, optional
        A dictionary to relabel the fixed effects. Only needed if you want to relabel
        the FE lines with a different label than the one specified for the respective
        variable in the labels dictionary.
        The command is applied after the `keep` and `drop` commands.
    fe_present: str, optional
        Symbol shown when a fixed effect is present in a model (default `"x"`).
        Common alternatives include `"Y"`, `"YES"`, `"✓"`, or any custom string.
    fe_absent: str, optional
        Symbol shown when a fixed effect is absent from a model (default `"-"`).
        Common alternatives include `"N"`, `"NO"`, `"✗"`, `""`, or any custom string.
    notes: str, optional
        Custom table notes. Default shows the significance levels and the format of
        the coefficient cell.
    model_heads: list, optional
        Add custom headlines to models. Length of list must correspond to
        number of models. Default is `None`.
    head_order: str, optional
        Table header layout: `"dh"` (default), `"hd"`, `"d"`, `"h"`, or `""`.
        `"dh"` shows the dependent variable above `model_heads`; `"hd"` swaps
        them; `"d"` shows only the dependent variable and model numbers; `"h"`
        shows only `model_heads` and model numbers; `""` shows only model
        numbers.
    file_name: str, optional
        Path to save the output when `type` is `"gt"`, `"tex"`, `"typst"`, or
        `"docx"`. Default is `None` (return without saving).
    docx_style: dict, optional
        Word style overrides, used only when `type="docx"`. Passed to
        `maketables.MTable.make` as `docx_style`, e.g.
        `{"font_name": "Arial", "font_size_pt": 12, "notes_font_size_pt": 9}`.
        See `maketables.MTable.DEFAULT_DOCX_STYLE` for supported options.
        Default is `None` (uses `maketables` Word defaults).
    **kwargs
        Further keyword arguments forwarded to `maketables.ETable`. Common
        options include:

        - `caption`: table caption.
        - `tab_label`: label or anchor for LaTeX and HTML output.
        - `model_stats`: list of bottom-panel statistics in display order, e.g.
          `["N", "r2", "se_type"]` (include `"se_type"` to show the variance
          estimator).
        - `model_stats_labels`: dict of display labels for `model_stats` keys,
          e.g. `{"N": "Observations"}`.
        - `order`: explicit coefficient order, applied after `keep` and `drop`.
        - `digits`: decimal places, applied only when `coef_fmt` contains no
          format specifiers like `b:.3f`. Because the default `coef_fmt`
          includes specifiers, `digits` is ignored with a warning unless you
          also pass a `coef_fmt` without specifiers (e.g. `"b \n (se)"`).

        Unknown keyword arguments are silently ignored by `maketables`.

    Returns
    -------
    pandas.DataFrame, great_tables.GT, docx.document.Document, str, or None
        A `DataFrame` for `"df"`, a `GT` object for `"gt"`, a string for
        `"html"`, `"tex"`, or `"typst"`, or a Word `Document` for `"docx"`.
        Markdown (`"md"`) prints and returns `None`. Word output is returned
        even when saved via `file_name` so it can be edited with `python-docx`.

    Examples
    --------
    For more examples, see the [regression tables tutorial](/tutorials/regression-tables.qmd).

    ```{python}
    import pyfixest as pf

    # load data
    df = pf.get_data()
    fit1 = pf.feols("Y~X1 + X2 | f1", df)
    fit2 = pf.feols("Y~X1 + X2 | f1 + f2", df)

    pf.etable([fit1, fit2])
    ```

    ```{python}
    document = pf.etable(
        [fit1, fit2],
        type="docx",
        docx_style={"font_name": "Arial", "font_size_pt": 12},
    )
    # Save directly with file_name="results.docx", or edit the document first.
    document.add_paragraph("Additional discussion of the estimates.")
    ```

    See Also
    --------
    [summary()](/reference/report.summary.qmd) : Print model summaries.
    [coefplot()](/reference/report.coefplot.qmd) : Compare estimates graphically.
    [Regression tables tutorial](/tutorials/regression-tables.qmd) : Formatting and export examples.
    """
    # Apply pyfixest default for signif_code (different from maketables default)
    if signif_code is None:
        signif_code = [0.001, 0.01, 0.05]

    if not isinstance(signif_code, list):
        raise TypeError(
            f"signif_code must be a list of length 3; got {signif_code!r}. "
            "For example, pass [0.001, 0.01, 0.05]."
        )
    if len(signif_code) != 3:
        raise ValueError(
            f"signif_code must be a list of length 3; got {len(signif_code)} entries. "
            "For example, pass [0.001, 0.01, 0.05]."
        )
    for index, threshold in enumerate(signif_code):
        if not isinstance(threshold, Real):
            raise TypeError(f"signif_code[{index}] must be numeric; got {threshold!r}.")
        if not 0 < threshold < 1:
            raise ValueError(
                f"All values of signif_code must be between 0 and 1, exclusive; "
                f"got signif_code[{index}]={threshold!r}."
            )
    if not signif_code[0] < signif_code[1] < signif_code[2]:
        raise ValueError(
            f"signif_code must be in increasing order; got {signif_code!r}. "
            "For example, pass [0.001, 0.01, 0.05]."
        )

    formats = ("df", "md", "html", "gt", "tex", "typst", "docx")
    if type not in formats:
        raise ValueError(f"etable() type must be one of {formats!r}; got {type!r}.")

    models_list = _post_processing_input_checks(models)
    n_models = len(models_list)

    if model_heads is not None and len(model_heads) != n_models:
        raise ValueError(
            f"model_heads must have the same length as models. Got {len(model_heads)} "
            f"headings for {n_models} fitted models. Pass one heading per fitted model."
        )

    if head_order not in ("dh", "hd", "d", "h", ""):
        raise ValueError(
            f"head_order must be one of 'd', 'h', 'dh', 'hd', ''; got {head_order!r}. "
            "See https://pyfixest.org/tutorials/regression-tables.html#custom-model-headlines"
        )

    if custom_model_stats is not None:
        if not isinstance(custom_model_stats, dict):
            raise TypeError("custom_model_stats must map statistic names to lists.")
        for stat, values in custom_model_stats.items():
            if not isinstance(stat, str):
                raise TypeError(
                    f"custom_model_stats keys must be strings; got {stat!r}."
                )
            if not isinstance(values, list):
                raise TypeError(
                    f"custom_model_stats[{stat!r}] must be a list with one value per model."
                )
            if len(values) != n_models:
                raise ValueError(
                    f"custom_model_stats[{stat!r}] has {len(values)} values for "
                    f"{n_models} fitted models. Pass one value per fitted model."
                )

    if keep:
        # maketables selects the coefficients; this only warns about patterns
        # that match none.
        coefnames = [name for model in models_list for name in model.coef().index]
        _select_order_coefs(coefnames, keep, drop, exact_match)

    # maketables adds strings to the coefficient column, which stays numeric when a
    # model has no coefficients. Only the str dtype of pandas 3 rejects that.
    has_empty_model = any(model._X_is_empty for model in models_list)
    with (
        pd.option_context("future.infer_string", False)
        if has_empty_model
        else nullcontext()
    ):
        table = maketables.ETable(
            models=models_list,
            signif_code=signif_code,
            coef_fmt=coef_fmt,
            custom_stats=custom_stats,
            custom_model_stats=custom_model_stats,
            keep=keep if keep else [],
            drop=drop if drop else [],
            exact_match=exact_match,
            labels=labels,
            cat_template=cat_template,
            show_fe=show_fe,
            felabels=felabels,
            fe_present=fe_present,
            fe_absent=fe_absent,
            notes=notes,
            model_heads=model_heads,
            head_order=head_order,
            **kwargs,
        )

    if type == "df":
        return table.df
    elif type == "md":
        result = table.df.to_markdown()
        print(result)
        return None
    elif type == "tex":
        result = cast("str", table.make(type="tex"))
        if file_name is not None:
            with open(file_name, "w") as f:
                f.write(result)
        return result
    elif type == "html":
        return table.make(type="html")
    elif type == "gt":
        gt = cast("GT", table.make(type="gt"))
        if file_name is not None:
            with open(file_name, "w") as f:
                f.write(gt.as_raw_html())
        return gt
    elif type == "docx":
        document = cast("Document", table.make(type="docx", docx_style=docx_style))
        if file_name is not None:
            document.save(file_name)
        return document
    elif type == "typst":
        result = cast("str", table.make(type="typst"))
        if file_name is not None:
            with open(file_name, "w") as f:
                f.write(result)
        return result

    return None


def summary(
    models: ModelInputType,
    digits: int = 3,
    inference_type: InferenceType = "regular",
) -> None:
    r"""
    Print a summary for each fitted model.

    For each model, this method prints a header indicating the fixed-effects and the
    dependent variable, followed by a table of coefficient estimates with standard
    errors, t-values, and p-values.

    Parameters
    ----------
    models : Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list
        A fitted model, a list of fitted models, or the `FixestMulti`
        result of multiple estimation.
    digits : int, optional
        The number of decimal places to round the summary statistics to. Default is 3.
    inference_type : {"regular"}, optional
        Type of coefficient-wise inference to report, handled the same way as in
        `tidy()`. Only `"regular"` is currently available. Defaults to `"regular"`.

    Returns
    -------
    None
        Prints each model summary; use `fit.tidy()` to obtain a `DataFrame`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    # load data
    df = pf.get_data()
    fit1 = pf.feols("Y~X1 + X2 | f1", df)
    fit2 = pf.feols("Y~X1 + X2 | f1 + f2", df)
    fit3 = pf.feols("Y~X1 + X2 | f1 + f2 + f3", df)

    pf.summary([fit1, fit2, fit3])
    ```

    See Also
    --------
    [etable()](/reference/report.etable.qmd) : Return or export a formatted regression table.
    [fit.tidy()](/reference/estimation.models.feols_.Feols.tidy.qmd) : Return the coefficient table as a `DataFrame`.
    [Fitted models](/reference-guide/fitted-models.qmd) : Find the next operation on a fit.
    """
    models = _post_processing_input_checks(models)

    for fxst in list(models):
        depvar = fxst.model.depvar

        df = fxst.tidy(inference_type=inference_type).round(digits)

        estimation_method = _get_estimation_method_name(fxst)
        print("###")
        print("")
        print("Estimation: ", estimation_method)
        depvar_fixef = f"Dep. var.: {depvar}"
        if fxst.model.has_fixef:
            depvar_fixef += f", Fixed effects: {fxst.model.fixef}"
        print(depvar_fixef)
        sample_split = fxst.model.sample_split
        if sample_split is None:
            # An unsplit fit reports the full sample, with no split variable.
            print("sample: None = all")
        else:
            sample = "all" if sample_split.value is None else sample_split.value
            print(f"sample: {sample_split.var} = {sample}")
        print("Inference: ", fxst.variance_covariance.spec.vcov_type_detail)
        print("Observations: ", fxst.sample_info.n_obs)
        print("")
        print(df.to_markdown(floatfmt=f".{digits}f"))
        print("---")

        to_print = ""

        fitstat = fxst.fitstat
        if not np.isnan(fitstat.rmse):
            to_print += f"RMSE: {np.round(fitstat.rmse, digits)} "
        if not np.isnan(fitstat.r2):
            to_print += f"R2: {np.round(fitstat.r2, digits)} "
        if not np.isnan(fitstat.r2_within):
            to_print += f"R2 Within: {np.round(fitstat.r2_within, digits)} "
        if not np.isnan(fitstat.deviance):
            to_print += f"Deviance: {np.round(fitstat.deviance, digits)} "

        print(to_print)
