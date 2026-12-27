from __future__ import annotations

import warnings
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pandas as pd

from pyfixest.estimation.config import EstimationConfig
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import DemeanCache
from pyfixest.estimation.internals.literals import EstimationMethod
from pyfixest.estimation.internals.model_state import SampleSplit
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.plan_ import (
    MODEL_REGISTRY,
    EstimatorCallable,
    ModelSpec,
    fit_spec,
)
from pyfixest.utils.dev_utils import _find_stack_level, _narwhals_to_pandas


def _prepare_data(config: EstimationConfig) -> pd.DataFrame:
    """Convert input data to pandas with a clean RangeIndex.

    Reindexing is required because formulaic's model matrix starts from 0:N
    and downstream `dropna()` calls would otherwise produce mis-aligned indices.
    """
    data = _narwhals_to_pandas(config.data)
    if config.options.copy_data:
        data = data.copy()
    data = data.reset_index(drop=True)
    return data


def _split_plan(config: EstimationConfig) -> tuple[bool, bool, str | None]:
    """Derive `(run_full, run_split, splitvar)` from the split/fsplit options."""
    split = config.split
    fsplit = config.fsplit
    run_split = split is not None or fsplit is not None
    run_full = not (split and not fsplit)
    splitvar: str | None = (split or fsplit) if run_split else None
    return run_full, run_split, splitvar


@dataclass(frozen=True)
class _FormulaPlan:
    """Grouped model formulas and dispatch flags for one estimation call.

    `formula_dict` maps each fixed-effect key (`None` when there are no fixed
    effects) to the model formulas sharing it. `is_iv` is True when any model
    formula has an instrument block. `is_multiple_estimation` is True when the
    call fits more than one model, through multiple formulas, a sample split,
    or multiple quantiles.
    """

    formula_dict: dict[str | None, list[Formula]]
    is_iv: bool
    is_multiple_estimation: bool


def _plan_formulas(config: EstimationConfig) -> _FormulaPlan:
    """Group model formulas by fixed effects and detect IV and multiple estimation."""
    run_split = config.split is not None or config.fsplit is not None
    formula_dictionary: dict[str | None, list[Formula]] = {}
    for formula in config.formulas:
        key = formula.fixed_effects_key
        formula_dictionary.setdefault(key, []).append(formula)
    process = config.quantile_process
    is_multiple_estimation = (
        sum(len(v) for v in formula_dictionary.values()) > 1
        or run_split
        or (process is not None and len(process.quantiles) > 1)
    )
    is_iv = any(
        f.is_instrumental_variable
        for formulas in formula_dictionary.values()
        for f in formulas
    )
    return _FormulaPlan(
        formula_dict=formula_dictionary,
        is_iv=is_iv,
        is_multiple_estimation=is_multiple_estimation,
    )


def _resolve_estimator(
    method: EstimationMethod, *, is_iv: bool, fits_quantile_process: bool
) -> EstimatorCallable:
    """Pick the callable that fits the models of `method`."""
    entry = MODEL_REGISTRY[method]
    if is_iv:
        if entry.estimate_iv is None:
            raise NotImplementedError(
                f"IV estimation is not supported for {entry.estimator}. "
                "Use feols() if the intended model is linear IV. "
                "See https://pyfixest.org/tutorials/instrumental-variables.html"
            )
        return entry.estimate_iv
    if fits_quantile_process:
        if entry.estimate_quantile_process is None:
            raise TypeError(f"{method!r} models cannot fit a quantile process.")
        return entry.estimate_quantile_process
    return entry.estimate


def _build_all_splits(
    *,
    run_full: bool,
    run_split: bool,
    splitvar: str | None,
    data: pd.DataFrame,
) -> list[SampleSplit | None]:
    """List the sample splits in the order the runner will visit them.

    An unsplit estimation has the single split ``None``. Otherwise the
    full sample comes first if requested, followed by the sorted unique
    values of the split column.
    """
    if not run_split:
        return [None]
    if splitvar is None:
        raise RuntimeError("Sample splitting was requested without a split column.")
    all_splits: list[SampleSplit | None] = []
    if run_full:
        all_splits.append(SampleSplit(var=splitvar, value=None))
    all_splits.extend(
        SampleSplit(var=splitvar, value=value)
        for value in data[splitvar].dropna().drop_duplicates().sort_values().tolist()
    )
    return all_splits


def _sample_of(data: pd.DataFrame, sample_split: SampleSplit | None) -> pd.DataFrame:
    """Select the rows of `data` that the models of one sample split are fitted on."""
    if sample_split is None:
        return data
    if sample_split.value is None:
        return data.loc[data[sample_split.var].notnull()]
    return data.loc[data[sample_split.var] == sample_split.value]


def _expand_specs(
    *,
    config: EstimationConfig,
    estimate: EstimatorCallable,
    formula_dict: Mapping[str | None, list[Formula]],
    data: pd.DataFrame,
    splits: list[SampleSplit | None],
) -> Iterator[ModelSpec]:
    """Yield one `ModelSpec` per model the user's call expands into.

    Specs with the same `cache_key` must be adjacent, because the runner holds
    one demean cache at a time. The specs of one sample split share its rows,
    which are selected when the first of them is requested.
    """
    entry = MODEL_REGISTRY[config.method]
    if not isinstance(config.options, entry.options_cls):
        raise TypeError(
            f"{config.method!r} models take {entry.options_cls.__name__}; "
            f"got {type(config.options).__name__}."
        )

    for sample_split in splits:
        sample = _sample_of(data, sample_split)
        for fixef_key, formulas in formula_dict.items():
            for formula in formulas:
                yield ModelSpec(
                    method=config.method,
                    estimate=estimate,
                    formula=formula,
                    fixef_key=fixef_key,
                    data=sample,
                    options=config.options,
                    sample_split=sample_split,
                    quantile_process=config.quantile_process,
                )


@contextmanager
def _name_model_in_errors(
    formula: Formula, *, sample_split: SampleSplit | None
) -> Generator[None]:
    """Add a note that names the model and its sample split to an error."""
    try:
        yield
    except Exception as exc:
        if sample_split is not None:
            sample = (
                "all nonmissing rows"
                if sample_split.value is None
                else repr(sample_split.value)
            )
            exc.add_note(
                f"While fitting {formula.render()!r} for "
                f"{sample_split.var!r} = {sample}."
            )
        raise


def run_estimation(config: EstimationConfig) -> Feols | Fepois | Feiv | FixestMulti:
    """Fit every model in `config` and unwrap a single fitted model.

    Each fitted model is constructed without the state its `store_data` and
    `lean` options omit, so a multiple estimation never holds every fitted
    model's full state at once.
    """
    plan = _plan_formulas(config)
    estimate = _resolve_estimator(
        method=config.method,
        is_iv=plan.is_iv,
        fits_quantile_process=config.quantile_process is not None,
    )
    data = _prepare_data(config)
    run_full, run_split, splitvar = _split_plan(config)

    fixest = FixestMulti(formula_dict=plan.formula_dict)

    all_splits = _build_all_splits(
        run_full=run_full,
        run_split=run_split,
        splitvar=splitvar,
        data=data,
    )

    specs = _expand_specs(
        config=config,
        estimate=estimate,
        formula_dict=plan.formula_dict,
        data=data,
        splits=all_splits,
    )

    _NO_CACHE_KEY: Any = object()
    prev_cache_key: Any = _NO_CACHE_KEY
    demean_cache = DemeanCache()
    duplicate_model_names: list[str] = []

    for spec in specs:
        if spec.cache_key != prev_cache_key:
            demean_cache = DemeanCache()
            prev_cache_key = spec.cache_key

        with _name_model_in_errors(spec.formula, sample_split=spec.sample_split):
            fits = fit_spec(spec, demean_cache=demean_cache, vcov=config.vcov)

        for fit in fits:
            model_name = fit.model.model_name
            if model_name in fixest.all_fitted_models:
                duplicate_model_names.append(model_name)
            fixest.all_fitted_models[model_name] = fit

    if duplicate_model_names:
        # Formulaic drops repeated terms, so steps such as `csw(X1, X1)` or a
        # step repeating the endogenous variable render to the same model.
        warnings.warn(
            "Several multiple estimation steps parse to the same model after "
            "repeated terms are dropped; only one model is returned for each of: "
            f"{sorted(set(duplicate_model_names))}.",
            UserWarning,
            stacklevel=_find_stack_level(),
        )

    if plan.is_multiple_estimation:
        return fixest
    return fixest.fetch_model(0, print_fml=False)
