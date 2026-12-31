from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

import pandas as pd

from pyfixest.estimation.config import EstimationConfig
from pyfixest.estimation.estimators.ols import demean_batch
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.formula.batch import ModelMatrixBatch
from pyfixest.estimation.formula.model_matrix import create_model_matrices
from pyfixest.estimation.formula.parse import Formula
from pyfixest.estimation.internals.demean_ import PreconditionerCache
from pyfixest.estimation.internals.literals import EstimationMethod
from pyfixest.estimation.internals.model_state import SampleSplit, VcovSpec
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.plan_ import (
    MODEL_REGISTRY,
    EstimatorCallable,
    ModelSpec,
)
from pyfixest.utils.dev_utils import _narwhals_to_pandas


def _prepare_data(config: EstimationConfig) -> pd.DataFrame:
    """Convert input data to pandas with a clean RangeIndex.

    Reindexing is required because the model matrix labels its rows from 0:N
    and downstream `dropna()` calls would otherwise produce mis-aligned indices.
    """
    data = _narwhals_to_pandas(config.data)
    if config.options.copy_data:
        data = data.copy()
        data.index = pd.RangeIndex(len(data))
        return data
    # Under pandas 2, this is a full copy: without it, a later edit of the input
    # would change the data of the fits.
    return data.reset_index(drop=True)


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
) -> Iterator[list[ModelSpec]]:
    """Yield the `ModelSpec`s of the call, one list per sample split.

    The specs of one sample split share its rows, which are selected when the
    first of them is requested.
    """
    entry = MODEL_REGISTRY[config.method]
    if not isinstance(config.options, entry.options_cls):
        raise TypeError(
            f"{config.method!r} models take {entry.options_cls.__name__}; "
            f"got {type(config.options).__name__}."
        )

    for sample_split in splits:
        sample = _sample_of(data, sample_split)
        yield [
            ModelSpec(
                method=config.method,
                estimate=estimate,
                formula=formula,
                data=sample,
                options=config.options,
                sample_split=sample_split,
                quantile_process=config.quantile_process,
            )
            for formulas in formula_dict.values()
            for formula in formulas
        ]


@contextmanager
def _name_model_in_errors(
    model: str, *, sample_split: SampleSplit | None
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
                f"While fitting {model!r} for {sample_split.var!r} = {sample}."
            )
        raise


def _fit_by_batch(specs: list[ModelSpec], *, vcov: VcovSpec) -> list[Feols]:
    """Fit the models of one sample split.

    All formulas are evaluated in one call, on the rows that all of them can use.
    The models with the same fixed effects form a batch. For OLS and IV, the
    columns of all models of a batch are demeaned in one call, which is usually
    faster than one call per model. The models of a batch are then fitted one
    after the other. A quantile process counts as one model of its batch: its
    formula is evaluated once, and every quantile gets its own copy of the model
    matrix. The fitted models come back in the order of `specs`.
    """
    first = specs[0]
    sample_split = first.sample_split
    options = first.options
    name_in_errors = partial(_name_model_in_errors, sample_split=sample_split)
    if len(first.data) == 0:
        with name_in_errors(first.formula.render()):
            # Raises: the estimator reports the missing rows.
            first.estimate(
                first,
                model_matrices=None,
                demeaned=None,
                preconditioner_cache=PreconditionerCache(),
                vcov=vcov,
            )

    fits_by_spec_index: dict[int, tuple[Feols, ...]] = {}
    model_matrices_by_batch = create_model_matrices(
        [spec.formula for spec in specs],
        first.data,
        weights=options.weights,
        offset=options.offset,
        drop_singletons=options.drop_singletons,
        drop_intercept=options.drop_intercept,
    )
    while True:
        with name_in_errors(", ".join(spec.formula.render() for spec in specs)):
            model_matrices = next(model_matrices_by_batch, None)
        if model_matrices is None:
            break
        batch = ModelMatrixBatch(model_matrices)
        demeaned = None
        if MODEL_REGISTRY[first.method].demeans_batch:
            spec = specs[batch.model_positions[0]]
            with name_in_errors(spec.formula.render()):
                demeaned = demean_batch(batch, spec=spec, vcov=vcov)
        preconditioner_cache = PreconditionerCache()
        for spec_index in batch.model_positions:
            spec = specs[spec_index]
            model_matrix = batch.model_matrix(spec_index)
            # The models of a quantile process share neither arrays nor formula state.
            copies = [deepcopy(model_matrix) for _ in range(spec.n_models - 1)]
            with name_in_errors(spec.formula.render()):
                fits_by_spec_index[spec_index] = spec.estimate(
                    spec,
                    model_matrices=[model_matrix, *copies],
                    demeaned=demeaned,
                    preconditioner_cache=preconditioner_cache,
                    vcov=vcov,
                )
    return [
        fit
        for spec_index in range(len(specs))
        for fit in fits_by_spec_index[spec_index]
    ]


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

    for specs in _expand_specs(
        config=config,
        estimate=estimate,
        formula_dict=plan.formula_dict,
        data=data,
        splits=all_splits,
    ):
        for fit in _fit_by_batch(specs, vcov=config.vcov):
            fixest.all_fitted_models[fit.model.model_name] = fit

    if plan.is_multiple_estimation:
        return fixest
    return fixest.fetch_model(0, print_fml=False)
