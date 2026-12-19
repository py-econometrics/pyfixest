import re
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence, ValuesView

from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.utils.dev_utils import _find_stack_level

ModelInputType = FixestMulti | Feols | Fepois | Feiv | list[Feols | Fepois | Feiv]


def _check_label_keys_in_covars(label_keys: list[str], covariate_names: list[str]):
    for label_key in label_keys:
        if label_key not in covariate_names:
            warnings.warn(
                f"The `labels` key '{label_key}' is not the name of a plotted coefficient.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )


def _relabel_expvar(
    varname: str, labels: dict, interaction_symbol: str, cat_template=""
):
    """
    Relabel a variable name using the labels dictionary
    Also automatically relabel interaction terms using the labels of the individual variables
    and categorical variables using the cat_template.

    Parameters
    ----------
    varname: str
        The varname in the regression.
    labels: dict
        A dictionary to relabel the variables. The keys are the original variable names and the values the new names.
    interaction_symbol: str
        The symbol to use for displaying the interaction term.
    cat_template: str
        Template to relabel categorical variables. When empty, the function will not relabel categorical variables.
        You can use {variable}, {value}, or {value_int} placeholders.
        e.g. "{variable}::{value_int}" if you want to force integer format when possible.

    Returns
    -------
    str
        The relabeled variable
    """
    warnings.warn(
        "The function `_relabel_expvar` is deprecated, please rely on the `labels` and `cat_template` arguments of `pf.etable()` instead. ",
        DeprecationWarning,
        stacklevel=2,
    )

    if (
        not labels
        and cat_template != ""
        and ("C(" in varname or "[" in varname or "::" in varname)
    ):
        v = _rename_categorical(varname, template=cat_template, labels=labels)
    else:
        v = labels.get(varname, varname)

    return v.replace(interaction_symbol, ":")


def _rename_categorical(
    col_name, template="{variable}::{value}", labels: dict | None = None
):
    """
    Rename categorical variables, optionally converting floats to ints in the category label.

    Parameters
    ----------
    col_name : str
        A single coefficient string (e.g. "C(var)[T.1]").
    template: str, optional
        String template for formatting. You can use {variable}, {value}, or {value_int} placeholders.
        e.g. "{variable}::{value_int}" if you want to force integer format when possible.
    labels: dict, optional
        Dictionary that replaces variable names with user-specified labels.

    Returns
    -------
    str
        The renamed categorical variable.
    """
    warnings.warn(
        "The function `_relabel_expvar` is deprecated, please rely on the `labels` and `cat_template` arguments of `pf.etable()` instead. ",
        DeprecationWarning,
        stacklevel=2,
    )

    # Here two patterns are used to extract the variable and level
    # Note the second pattern matches the notation when the variable is categorical at the outset
    if col_name.startswith("C("):
        pattern = r"C\(([^,]+)(?:,[^]]+)?\)\[(?:T\.)?([^]]+)\]"
    elif "::" in col_name:
        pattern = r"(.+?)::(.+)"
    else:
        pattern = r"([^[]+)\[(?:T\.)?([^]]+)\]"
    if labels is None:
        labels = {}
    match = re.search(pattern, col_name)
    if match:
        variable = match.group(1)
        variable = labels.get(variable, variable)
        value_raw = match.group(2)

        # Try parsing as float so that e.g. "2.0" can become "2"
        value_int = value_raw
        try:
            numeric_val = float(value_raw)
            value_int = int(numeric_val) if numeric_val.is_integer() else numeric_val
        except ValueError:
            pass

        return template.format(variable=variable, value=value_raw, value_int=value_int)
    else:
        return col_name


def rename_categoricals(
    coef_names_list: list, template="{variable}::{value}", labels: dict | None = None
) -> dict:
    """
    Rename the categorical variables in the coef_names_list.

    Parameters
    ----------
    coef_names_list: list
        The list of coefficient names.
    template: str
        The template to use for renaming the categorical variables.
        You can use {variable}, {value}, or {value_int} placeholders.
        e.g. "{variable}::{value_int}" if you want to force integer format when possible.
        or "{value_int}" if you only want to display integers
    labels: dict
        A dictionary with the variable names as keys and the new names as values.

    Returns
    -------
    dict
        A dictionary with the renamed variables.

    Examples
    --------
    rename_categorical(["C(var)[T.1]", "C(var)[T.2]", "C(var2)[T.1]", "C(var2)[T.2]"])
    {'C(var)[T.1]': 'var::1', 'C(var)[T.2]': 'var::2', 'C(var2)[T.1]': 'var2::1', 'C(var2)[T.2]': 'var2::2'}
    """
    warnings.warn(
        "The function `_relabel_expvar` is deprecated as we have adjusted the naming of variables interacted via the i() operator with pyfixest 0.50. "
        "For regression tables, please rely on the `labels` and `cat_template` arguments of `pf.etable()` instead. ",
        PyfixestDeprecationWarning,
        stacklevel=2,
    )

    return {
        col: _rename_categorical(col, template=template, labels=labels)
        for col in coef_names_list
    }


def _rename_event_study_coefs(col_name: str):
    warnings.warn(
        "The function `_relabel_expvar` is deprecated as we have adjusted the naming of variables interacted via the i() operator with pyfixest 0.50. "
        "For regression tables, please rely on the `labels` and `cat_template` arguments of `pf.etable()` instead. ",
        DeprecationWarning,
        stacklevel=2,
    )

    pattern = r"C\(([^,]+)(?:,[^]]+)?\)\[T\.(-?\d+(?:\.\d+)?)\]"
    match = re.search(pattern, col_name)

    if match:
        variable = match.group(1)
        level = match.group(2)
        result = f"{variable}::{level}"
        return result
    else:
        return col_name


def rename_event_study_coefs(coef_names_list: list):
    """
    Rename the event study coefficients in the coef_names_list.

    Parameters
    ----------
    coef_names_list: list
        The list of coefficient names to rename.

    Returns
    -------
    dict
        A dictionary with the renamed variables ready to be passed
        to the "labels" argument of coefplot() and iplot().

    Examples
    --------
    rename_event_study_coefs(["C(rel_year, contr.treatment(base=-1.0))[T.-20.0]", "C(rel_year, contr.treatment(base=-1.0))[T.-19.0]", "Intercept"])
        {
            'C(rel_year, contr.treatment(base=-1.0))[T.-20.0]': 'rel_year::-20.0',
            'C(rel_year, contr.treatment(base=-1.0))[T.-19.0]': 'rel_year::-19.0',
            'Intercept': 'Intercept'
        }
    """
    warnings.warn(
        "The function `_relabel_expvar` is deprecated as we have adjusted the naming of variables interacted via the i() operator with pyfixest 0.50. "
        "For regression tables, please rely on the `labels` and `cat_template` arguments of `pf.etable()` instead. ",
        PyfixestDeprecationWarning,
        stacklevel=2,
    )

    return {col: _rename_event_study_coefs(col) for col in coef_names_list}


def _post_processing_input_checks(
    models: ModelInputType,
) -> list[Feols | Fepois | Feiv]:
    """Validate and normalize fitted model inputs to a non-empty list.

    Parameters
    ----------
    models : Feols, Fepois, Feiv, FixestMulti, or list
        Fitted model, `FixestMulti`, or list of fitted models.

    Returns
    -------
    list[Feols | Fepois | Feiv]
        Validated non-empty list of fitted models.

    Raises
    ------
    TypeError
        If `models` or an element of `models` is not a fitted model.
    ValueError
        If `models` contains no fitted models.
    """
    models_list: list[Feols | Fepois | Feiv] = []

    if isinstance(models, (Feols, Fepois, Feiv)):
        models_list = [models]
    elif isinstance(models, FixestMulti):
        models_list = models.to_list()
    elif isinstance(models, (list, ValuesView)):
        for position, model in enumerate(models):
            if not isinstance(model, (Feols, Fepois, Feiv)):
                raise TypeError(
                    f"models[{position}] must be a fitted model; got {type(model).__name__}."
                )
            models_list.append(model)
    else:
        raise TypeError(
            f"models must be a fitted model, a FixestMulti, or a list of fitted models; "
            f"got {type(models).__name__}. Pass the result of a call such as feols()."
        )

    if not models_list:
        raise ValueError(
            "models must contain at least one fitted model; got none. "
            "Pass the result of a call such as feols()."
        )

    return models_list


def _plot_model_labels(
    models: Sequence[Feols | Fepois | Feiv],
    *,
    rename_models: Mapping[str, str] | None = None,
) -> list[str]:
    """Compute final plot labels in model order.

    Duplicate model names are disambiguated as ``"Model {i}: {name}"`` with a
    warning. When ``rename_models`` is given, keys are checked against the
    original ``model.model.model_name`` values (warning on unknown keys) and
    then applied to the disambiguated labels.
    """
    model_names = [model.model.model_name for model in models]
    count_by_model_name = Counter(model_names)
    seen_by_model_name: Counter[str] = Counter()
    disambiguated_labels: list[str] = []

    for model_name in model_names:
        if count_by_model_name[model_name] > 1:
            duplicate_index = seen_by_model_name[model_name]
            seen_by_model_name[model_name] += 1
            disambiguated_label = f"Model {duplicate_index}: {model_name}"
            warnings.warn(
                f"The model name '{model_name}' is duplicated in `models`; "
                f"distinguishing this model as '{disambiguated_label}'. "
                f"Use '{disambiguated_label}' as the key in `rename_models` to rename it.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )
        else:
            disambiguated_label = model_name
        disambiguated_labels.append(disambiguated_label)

    if rename_models is None:
        return disambiguated_labels

    unknown_model_names = set(rename_models.keys()) - set(model_names)
    if unknown_model_names:
        warnings.warn(
            f"""
                    The following model names specified in rename_models are not found in the models:
                    {unknown_model_names}
                    """,
            UserWarning,
            stacklevel=_find_stack_level(),
        )

    return [rename_models.get(label, label) for label in disambiguated_labels]
