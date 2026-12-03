# pf.etable()

Access as `pf.etable(...)` after `import pyfixest as pf`.

``` python
pf.etable(
    models,
    type='gt',
    signif_code=None,
    coef_fmt=None,
    custom_stats=None,
    custom_model_stats=None,
    keep=None,
    drop=None,
    exact_match=False,
    labels=None,
    cat_template=None,
    show_fe=True,
    felabels=None,
    fe_present='x',
    fe_absent='-',
    notes='',
    model_heads=None,
    head_order='dh',
    file_name=None,
    docx_style=None,
    **kwargs,
)
```

Generate a table summarizing the results of multiple regression models.

This function uses the maketables package internally to create publication-ready regression tables. It supports various output formats including HTML (via Great Tables), markdown, LaTeX, Typst, and Word.

## Quick example

For more examples, see the [regression tables tutorial](../tutorials/regression-tables.llms.md).

``` python
import pyfixest as pf

# load data
df = pf.get_data()
fit1 = pf.feols("Y~X1 + X2 | f1", df)
fit2 = pf.feols("Y~X1 + X2 | f1 + f2", df)

pf.etable([fit1, fit2])
```

[TABLE]

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| models | Feols, Fepois, Feiv, Feglm, Quantreg, FixestMulti, or list | A fitted model, a list of fitted models, or the `FixestMulti` result of multiple estimation. The models to be summarized in the table. | *required* |
| type | str | Output format: `"df"` (pandas `DataFrame`), `"md"` (printed Markdown), `"html"` (HTML string), `"gt"` (Great Tables, default), `"tex"` (LaTeX), `"typst"` (Typst), or `"docx"` (editable Word document). | `'gt'` |
| signif_code | list | Significance levels for the stars. Default is `None`, which sets `[0.001, 0.01, 0.05]`. Must be a list of three increasing values between 0 and 1; an empty list is not accepted. Note that stars are only rendered if `coef_fmt` includes `*` on a statistic token, for example `b*` or `b:.3f*`. | `None` |
| coef_fmt | str | The format of the coefficient (b), standard error (se), t-stats (t), and p-value (p). Default is inherited from maketables. To render significance stars, include `*` on the relevant token, following maketables syntax, for example `"b:.3f* \n (se:.3f)"` with 3 decimal places. Spaces , parentheses `()`, brackets `[]`, newlines `\n` are supported. For further available formatting rules, see `maketables.ETable`. | `None` |
| custom_stats | dict \| None | A dictionary of custom statistics that can be used in the `coef_fmt` string to be displayed in the coefficient cells analogously to `b`, `se` etc. The keys are the names of the custom statistics, and the values are lists of lists, where each inner list contains the custom statistic values for all coefficients each model. Note that `b`, `se`, `t`, or `p` are reserved and cannot be used as keys. | `None` |
| custom_model_stats | dict \| None | A dictionary of custom model statistics or model information displayed in a new line in the bottom panel of the table. The keys are the names of the statistics (i.e. entry in the first column) and the values are lists of the same length as the number of models. Default is `None`. | `None` |
| keep | str or list of str | Coefficient names or regular-expression patterns to retain, in the requested pattern order. For example, “X1” matches names containing X1 and “^X” matches names starting with X. `None` retains all coefficients. Use `exact_match=True` to match complete coefficient names. | `None` |
| drop | list \| str \| None | The pattern for excluding coefficient names. You can pass a string (one pattern) or a list (multiple patterns). Syntax is the same as for `keep`. Default is keeping all coefficients. Parameter `keep` and `drop` can be used simultaneously. | `None` |
| exact_match | bool \| None | Whether to use exact match for `keep` and `drop`. Default is `False`. If `True`, the pattern will be matched exactly to the coefficient name instead of using regular expressions. | `False` |
| labels | dict \| None | A dictionary to relabel the variables. The keys in this dictionary are the original coefficient names, available from `fit.coef().index`; values are the names to display. Note that interaction terms will also be relabeled using the labels of the individual variables. The command is applied after the `keep` and `drop` commands. | `None` |
| cat_template | str \| None | Template to relabel categorical variables. `None` by default, which uses the maketables default “{variable}={value}” (e.g. `job[T.Admin]` is shown as `job=Admin`). Other options include combinations of `{variable}` and `{value}`, e.g. `{variable}::{value}`, `{variable}--{value}`, `{variable}{value}` or just `{value}`. | `None` |
| show_fe | bool \| None | Whether to show the rows with fixed effects markers. Default is `True`. | `True` |
| felabels | dict \| None | A dictionary to relabel the fixed effects. Only needed if you want to relabel the FE lines with a different label than the one specified for the respective variable in the labels dictionary. The command is applied after the `keep` and `drop` commands. | `None` |
| fe_present | str | Symbol shown when a fixed effect is present in a model (default `"x"`). Common alternatives include `"Y"`, `"YES"`, `"✓"`, or any custom string. | `'x'` |
| fe_absent | str | Symbol shown when a fixed effect is absent from a model (default `"-"`). Common alternatives include `"N"`, `"NO"`, `"✗"`, `""`, or any custom string. | `'-'` |
| notes | str | Custom table notes. Default shows the significance levels and the format of the coefficient cell. | `''` |
| model_heads | list \| None | Add custom headlines to models. Length of list must correspond to number of models. Default is `None`. | `None` |
| head_order | str \| None | Table header layout: `"dh"` (default), `"hd"`, `"d"`, `"h"`, or `""`. `"dh"` shows the dependent variable above `model_heads`; `"hd"` swaps them; `"d"` shows only the dependent variable and model numbers; `"h"` shows only `model_heads` and model numbers; `""` shows only model numbers. | `'dh'` |
| file_name | str \| None | Path to save the output when `type` is `"gt"`, `"tex"`, `"typst"`, or `"docx"`. Default is `None` (return without saving). | `None` |
| docx_style | dict\[str, object\] \| None | Word style overrides, used only when `type="docx"`. Passed to `maketables.MTable.make` as `docx_style`, e.g. `{"font_name": "Arial", "font_size_pt": 12, "notes_font_size_pt": 9}`. See `maketables.MTable.DEFAULT_DOCX_STYLE` for supported options. Default is `None` (uses `maketables` Word defaults). | `None` |
| \*\*kwargs |  | Further keyword arguments forwarded to `maketables.ETable`. Common options include: - `caption`: table caption. - `tab_label`: label or anchor for LaTeX and HTML output. - `model_stats`: list of bottom-panel statistics in display order, e.g. `["N", "r2", "se_type"]` (include `"se_type"` to show the variance estimator). - `model_stats_labels`: dict of display labels for `model_stats` keys, e.g. `{"N": "Observations"}`. - `order`: explicit coefficient order, applied after `keep` and `drop`. - `digits`: decimal places, applied only when `coef_fmt` contains no format specifiers like `b:.3f`. Because the default `coef_fmt` includes specifiers, `digits` is ignored with a warning unless you also pass a `coef_fmt` without specifiers (e.g. `"b \n (se)"`). Unknown keyword arguments are silently ignored by `maketables`. | `{}` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.DataFrame, great_tables.GT, docx.document.Document, str, or None | A `DataFrame` for `"df"`, a `GT` object for `"gt"`, a string for `"html"`, `"tex"`, or `"typst"`, or a Word `Document` for `"docx"`. Markdown (`"md"`) prints and returns `None`. Word output is returned even when saved via `file_name` so it can be edited with `python-docx`. |

## Examples

``` python
document = pf.etable(
    [fit1, fit2],
    type="docx",
    docx_style={"font_name": "Arial", "font_size_pt": 12},
)
# Save directly with file_name="results.docx", or edit the document first.
document.add_paragraph("Additional discussion of the estimates.")
```

    <docx.text.paragraph.Paragraph at 0x7f8c031c4a40>

## See Also

[summary()](../reference/report.summary.llms.md) : Print model summaries. [coefplot()](../reference/report.coefplot.llms.md) : Compare estimates graphically. [Regression tables tutorial](../tutorials/regression-tables.llms.md) : Formatting and export examples.
