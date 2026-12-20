"""Two invariants of a fitted model, whatever its estimator and storage options.

1. Every component the model declares is present, or the storage options omitted it.
2. `vcov()` is the only public method that changes the fit (ADR 0008).

`MISSING_COMPONENTS` and `WRITERS` list today's exceptions. A test also fails when
a listed exception no longer occurs, so whoever fixes one deletes its entry.
"""

import io
import pickle
import warnings
from copy import deepcopy
from inspect import getmembers, isfunction
from types import FunctionType, MethodType

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import pyfixest as pf
from pyfixest.errors import (
    EmptyVcovError,
    FeatureDeprecationError,
    MissingModelDataError,
)
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.quantreg.quantreg_ import Quantreg

matplotlib.use("Agg")  # Use a non-interactive backend

SHARED = {
    "capabilities",
    "coeftable",
    "collinearity",
    "fitstat",
    "fitted_values",
    "fixef_counts",
    "model",
    "model_matrix",
    "observation_weights",
    "options",
    "sample_info",
    "variance_covariance",
}
OLS = SHARED | {"within_data", "sandwich", "wald"}
IV = SHARED | {"within_data", "sandwich", "first_stage", "collinearity_instruments"}
GLM = SHARED | {"working_state", "sandwich", "convergence"}
QUANTILE = SHARED | {"within_data", "solution"}

# case -> (estimation function, formula, its options, declared components)
CASES = {
    "OLS": (pf.feols, "y ~ treat + x + i(period)", {}, OLS),
    "OLS with fixed effects": (pf.feols, "y ~ treat + x | group", {}, OLS),
    "fixed effects only": (pf.feols, "y ~ 1 | group", {}, OLS - {"sandwich"}),
    "IV": (pf.feols, "y ~ x + [endog ~ z] | group", {}, IV),
    "separated Poisson": (pf.fepois, "count ~ treat + x | group", {}, GLM),
    "logit": (pf.feglm, "treat ~ x + z | group", {"family": "logit"}, GLM),
    "Gaussian GLM": (pf.feglm, "y ~ x | group", {"family": "gaussian"}, GLM),
    "quantile regression": (pf.quantreg, "y ~ x", {}, QUANTILE),
    "quantile process": (pf.quantreg, "y ~ x", {"quantile": [0.3, 0.7]}, QUANTILE),
}
STORAGE = {"default": {}, "lean": {"lean": True}, "no data": {"store_data": False}}

# Goes once fits without coefficients carry empty inference components.
MISSING_COMPONENTS = {
    "fixed effects only": {"variance_covariance", "coeftable", "wald"}
}

# Steps that build a fit rather than use one. They go once each estimator returns
# complete state and the fit is constructed from it.
ESTIMATION_STEPS = {
    "prepare_model_matrix",
    "get_fit",
    "residualize",
    "to_array",
    "drop_multicol_vars",
    "fit_qreg_fn",
    "fit_qreg_pfn",
}
PUBLIC_METHODS = {
    name
    for estimator in (Feols, Feiv, Fepois, Quantreg)
    for name, _ in getmembers(estimator, isfunction)
    if not name.startswith("_")
} - {"vcov", *ESTIMATION_STEPS}


def _ritest(fit, data):
    return fit.ritest(
        "treat", reps=3, choose_algorithm="slow", store_ritest_statistics=True
    )


def _plot_ritest(fit, data):
    _ritest(fit, data)
    return fit.plot_ritest(plot_backend="matplotlib")


# Calls of the methods that need arguments, or that only write with some.
CALLS = {
    "ccv": lambda fit, data: fit.ccv("treat", cluster="group", n_splits=1, seed=1),
    # plot labels change only when two of the models share a name
    "coefplot": lambda fit, data: pf.coefplot([fit, fit], plot_backend="matplotlib"),
    "iplot": lambda fit, data: pf.iplot([fit, fit], plot_backend="matplotlib"),
    "decompose": lambda fit, data: fit.decompose(decomp_var="treat", only_coef=True),
    "etable": lambda fit, data: fit.etable(type="df"),
    "plot_ritest": _plot_ritest,
    "predict": lambda fit, data: fit.predict(newdata=data),
    "ritest": _ritest,
    "tidy": lambda fit, data: fit.tidy(alpha=0.1),
    "update": lambda fit, data: fit.update(np.ones((1, len(fit.coef()))), np.ones(1)),
    "wildboottest": lambda fit, data: fit.wildboottest(9, param="treat", seed=1),
}

# method -> attributes it stores today, with what stops it
WRITERS = {
    "coefplot": {"_model_name_plot"},  # #2344
    "iplot": {"_model_name_plot"},  # #2344
    "decompose": {"GelbachDecompositionResults"},  # #2343
    "fixef": {"fixef_estimates"},  # #2346
    "predict": {"fixef_estimates"},  # #2346
    # only with `store_ritest_statistics=True`, which #2345 deprecates
    "ritest": {"ritest_statistics"},
    "plot_ritest": {"ritest_statistics"},  # by the ritest() call above
}

# What a method raises for a fit it does not support.
REJECTIONS = (
    EmptyVcovError,
    MissingModelDataError,
    NotImplementedError,
    ValueError,
)


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    """Return 160 rows in 8 groups; the first group has only zero counts."""
    rng = np.random.default_rng(3)
    n = 160
    x, z, noise = rng.normal(size=(3, n))
    group = np.repeat(np.arange(8), n // 8)
    treat = rng.integers(0, 2, size=n)
    return pd.DataFrame(
        {
            "y": treat + x + z + noise + group + rng.normal(size=n),
            "count": rng.poisson(2, size=n) * (group > 0),
            "treat": treat,
            "x": x,
            "z": z,
            "endog": z + noise,
            "group": group,
            "period": np.tile(np.arange(4), n // 4),
        }
    )


@pytest.fixture(scope="module")
def fits(data) -> dict[tuple[str, str], list[Feols]]:
    """Fit every case under every storage option and list its fitted models."""
    fits = {}
    for case, (estimate, formula, options, _) in CASES.items():
        for storage, storage_options in STORAGE.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimate(formula, data, **options, **storage_options)
            is_multiple = isinstance(result, FixestMulti)
            fits[case, storage] = result.to_list() if is_multiple else [result]
    return fits


@pytest.mark.parametrize("storage", STORAGE)
@pytest.mark.parametrize("case", CASES)
def test_declared_components_are_present_or_omitted_by_storage_options(
    fits, case, storage
):
    for fit in fits[case, storage]:
        missing = set()
        for component in CASES[case][-1]:
            try:
                require_retained(fit, "test", component)
            except MissingModelDataError:
                pass  # omitted by the storage options
            except AttributeError:
                missing.add(component)
        assert missing == MISSING_COMPONENTS.get(case, set())


class _ValuePickler(pickle.Pickler):
    """Pickle equal state to equal bytes."""

    def __init__(self, file):
        super().__init__(file)
        self.fast = True  # no memo, which would also record shared references

    def persistent_id(self, obj):
        # Fits hold lambdas and their own bound methods, which do not pickle.
        return id(obj) if isinstance(obj, (FunctionType, MethodType)) else None


def _state(fit: Feols) -> dict[str, tuple[int, bytes]]:
    """Record the identity and the value of every attribute stored on the fit."""
    state = {}
    for name, value in vars(fit).items():
        buffer = io.BytesIO()
        _ValuePickler(buffer).dump(value)
        state[name] = (id(value), buffer.getvalue())
    return state


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", sorted(PUBLIC_METHODS))
def test_only_vcov_changes_a_fit(fits, data, method):
    call = CALLS.get(method, lambda fit, data: getattr(fit, method)())
    written = {}
    has_run = False
    for (case, storage), models in fits.items():
        fit = deepcopy(models[0])
        if not hasattr(fit, method):
            continue
        before = _state(fit)
        try:
            call(fit, data)
            has_run = True
        except FeatureDeprecationError:
            has_run = True
        except REJECTIONS:
            pass
        except (AttributeError, TypeError):
            # summary(), for example, reads the components such a fit lacks.
            assert case in MISSING_COMPONENTS
        after = _state(fit)
        for name in before.keys() | after.keys():
            if before.get(name) != after.get(name):
                written.setdefault(name, (case, storage))
    plt.close("all")

    assert has_run, f"{method}() rejected every fit; check its arguments in CALLS"
    assert written.keys() == WRITERS.get(method, set()), (
        f"{method}() changed {written}; expected {WRITERS.get(method, 'no change')}"
    )
