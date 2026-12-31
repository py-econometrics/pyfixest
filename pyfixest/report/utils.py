import warnings
from collections import Counter
from collections.abc import Iterable, ValuesView

from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.model_spec import coefficient_parts
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.utils.dev_utils import _find_stack_level

ModelInputType = FixestMulti | Feols | Fepois | Feiv | list[Feols | Fepois | Feiv]


def _check_label_keys_in_covars(label_keys: list[str], covariate_names: list[str]):
    for label_key in label_keys:
        if not any(label_key in name for name in covariate_names):
            warnings.warn(
                f"The `labels` key '{label_key}' is not part of the name of a plotted coefficient.",
                UserWarning,
                stacklevel=_find_stack_level(),
            )


def _coefficient_labels(
    models: Iterable[Feols],
    names: Iterable[str],
    *,
    labels: dict[str, str] | None,
    cat_template: str | None,
) -> list[str]:
    """Return the texts that a plot shows for the coefficients `names` of `models`.

    `labels` replaces whole names, or the variables in them. `cat_template` sets
    how a level of a categorical variable is written, by default as `f1=2`. An
    empty template keeps the name.
    """
    labels = labels or {}
    template = "{variable}={value}" if cat_template is None else cat_template
    parts_by_name: dict[str, list[tuple[str, object]]] = {}
    for model in models:
        if model.model.model_spec is not None and template:
            parts_by_name |= coefficient_parts(model.model.model_spec)

    def part_label(variable: str, level: object) -> str:
        variable = labels.get(variable, variable)
        if level is None:
            return variable
        value = str(level)
        return template.format(
            variable=variable, value=value, value_int=value.removesuffix(".0")
        )

    return [
        labels[name]
        if name in labels
        else ":".join(part_label(*part) for part in parts_by_name.get(name, ())) or name
        for name in names
    ]


def _post_processing_input_checks(
    models: ModelInputType,
    check_duplicate_model_names: bool = False,
    rename_models: dict[str, str] | None = None,
) -> list[Feols | Fepois | Feiv]:
    """
    Perform input checks for post-processing models.

    Parameters
    ----------
        models : Union[List[Union[Feols, Fepois, Feiv]], FixestMulti]
                The models to be checked. This can either be a list of models
                (Feols, Fepois, Feiv) or a single FixestMulti object.
        check_duplicate_model_names : bool, optional
                Whether to check for duplicate model names. Default is False.
                Mostly used to avoid overlapping models in plots created via
                pf.coefplot() and pf.iplot().
        rename_models : dict, optional
                A dictionary to rename the models. The keys are the original model names
                and the values are the new model names.

    Returns
    -------
        List[Union[Feols, Fepois]]
            A list of checked and validated models. The returned list contains only
            Feols and Fepois types.

    Raises
    ------
        TypeError: If the models argument is not of the expected type.
        ValueError: If the models argument contains no models.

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

    if check_duplicate_model_names or rename_models is not None:
        all_model_names = [model.model.model_name for model in models_list]

    if check_duplicate_model_names:
        # create model_name_plot attribute to differentiate between models with the
        # same model_name / model formula
        for model in models_list:
            model._model_name_plot = model.model.model_name

        counter = Counter(all_model_names)
        duplicate_model_names = [item for item, count in counter.items() if count > 1]

        for duplicate_model in duplicate_model_names:
            duplicates = [
                model
                for model in models_list
                if model.model.model_name == duplicate_model
            ]
            for i, model in enumerate(duplicates):
                model._model_name_plot = f"Model {i}: {model.model.model_name}"
                warnings.warn(
                    f"The model name '{model.model.model_name}' is duplicated for models in the `models` you provided. To avoid overlapping model names / plots, the _model_name_plot attribute has been changed to '{model._model_name_plot}'.",
                    UserWarning,
                    stacklevel=_find_stack_level(),
                )

        if rename_models is not None:
            model_name_diff = set(rename_models.keys()) - set(all_model_names)
            if model_name_diff:
                warnings.warn(
                    f"""
                    The following model names specified in rename_models are not found in the models:
                    {model_name_diff}
                    """,
                    UserWarning,
                    stacklevel=_find_stack_level(),
                )

    return models_list
