"""Two invariants of a fitted model, whatever its estimator and retention options.

1. Every component the model declares is present, or the retention options omit it,
   and it stores no public attribute beyond those.
2. `vcov()` is the only public method that changes the fit (ADR 0008).

`MISSING_COMPONENTS` and `WRITERS` list today's exceptions. A test also fails when
a listed exception no longer occurs, so whoever fixes one deletes its entry.
"""

import io
import pickle
import warnings
from contextlib import nullcontext, suppress
from copy import deepcopy
from dataclasses import astuple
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
    PyfixestDeprecationWarning,
)
from pyfixest.estimation.FixestMulti_ import FixestMulti
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.models.feiv_ import Feiv
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.models.fepois_ import Fepois
from pyfixest.estimation.quantreg.quantreg_ import Quantreg

matplotlib.use("Agg")  # Use a non-interactive backend

# `_data` and `_u_hat` are private, but the retention options omit them too.
SHARED = {
    "_data",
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
    "wald",
}
OLS = SHARED | {"_u_hat", "within_data", "sandwich"}
IV = OLS | {"first_stage", "collinearity_instruments"}
GLM = SHARED | {"working_state", "sandwich", "convergence"}
QUANTILE = SHARED | {"_u_hat", "within_data", "solution"}

# case -> (estimation function, formula, its options, declared components)
CASES = {
    "OLS": (pf.feols, "y ~ treat + x + i(period)", {}, OLS),
    "OLS with fixed effects": (pf.feols, "y ~ treat + x | group", {}, OLS),
    "fixed effects only": (pf.feols, "y ~ 1 | group", {}, OLS - {"sandwich"}),
    "IV": (pf.feols, "y ~ x + [endog ~ z] | group", {}, IV),
    "separated Poisson": (pf.fepois, "count ~ treat + x | group", {}, GLM),
    "Poisson, fixed effects only": (pf.fepois, "count ~ 1 | group", {}, GLM),
    "logit": (pf.feglm, "treat ~ x + z | group", {"family": "logit"}, GLM),
    "logit, fixed effects only": (
        pf.feglm,
        "treat ~ 1 | group",
        {"family": "logit"},
        GLM,
    ),
    "Gaussian GLM": (pf.feglm, "y ~ x | group", {"family": "gaussian"}, GLM),
    "quantile regression": (pf.quantreg, "y ~ x", {}, QUANTILE),
    "quantile process": (pf.quantreg, "y ~ x", {"quantile": [0.3, 0.7]}, QUANTILE),
}
# retention -> (its options, components they omit)
RETENTION = {
    "default": ({}, set()),
    "store_data=False": ({"store_data": False}, {"_data", "model_matrix"}),
    "lean=True": (
        {"lean": True},
        {
            "_data",
            "_u_hat",
            "fitted_values",
            "model_matrix",
            "observation_weights",
            "sandwich",
            "solution",
            "within_data",
            "working_state",
        },
    ),
}

# Public attributes outside the declared components: every fit has them, and they
# are `None` if the solve built or used none.
MAY_BE_NONE = {"preconditioner"}

# Goes once fits without coefficients carry empty inference components.
MISSING_COMPONENTS = {
    case: {"variance_covariance", "coeftable", "wald"}
    for case in CASES
    if case.endswith("fixed effects only")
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
}
assert ESTIMATION_STEPS <= PUBLIC_METHODS, "drop the removed estimation step"

# Calls of the methods that need arguments, or that only write with some.
CALLS = {
    "ccv": lambda fit, data: fit.ccv("treat", cluster="group", n_splits=1, seed=1),
    # plot labels change only when two of the models share a name
    "coefplot": lambda fit, data: pf.coefplot([fit, fit], plot_backend="matplotlib"),
    "iplot": lambda fit, data: pf.iplot([fit, fit], plot_backend="matplotlib"),
    "decompose": lambda fit, data: fit.decompose(decomp_var="treat", only_coef=True),
    "etable": lambda fit, data: fit.etable(type="df"),
    "plot_ritest": lambda fit, data: fit.plot_ritest(plot_backend="matplotlib"),
    "predict": lambda fit, data: (fit.predict(newdata=data), fit.predict()),
    "ritest": lambda fit, data: fit.ritest(
        "treat", reps=3, choose_algorithm="slow", store_ritest_statistics=True
    ),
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
    """Fit every case under every retention option and list its fitted models."""
    fits = {}
    for case, (estimate, formula, options, _) in CASES.items():
        for retention, (retention_options, _) in RETENTION.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimate(formula, data, **options, **retention_options)
            is_multiple = isinstance(result, FixestMulti)
            fits[case, retention] = result.to_list() if is_multiple else [result]
    return fits


@pytest.mark.parametrize("retention", RETENTION)
@pytest.mark.parametrize("case", CASES)
def test_declared_components_are_present_or_omitted_by_retention_options(
    fits, case, retention
):
    declared = CASES[case][-1]
    for fit in fits[case, retention]:
        omitted, missing = set(), set()
        for component in declared:
            try:
                require_retained(fit, "test", component)
                assert getattr(fit, component) is not None, component
            except MissingModelDataError:
                omitted.add(component)
                assert not hasattr(fit, component), component
            except AttributeError:
                missing.add(component)
        assert omitted == declared & RETENTION[retention][-1]
        assert missing == MISSING_COMPONENTS.get(case, set())
        public = {name for name in vars(fit) if not name.startswith("_")}
        assert public <= declared | MAY_BE_NONE, "declare the new component"


class _ValuePickler(pickle.Pickler):
    """Pickle equal state to equal bytes."""

    def __init__(self, file):
        super().__init__(file)
        self.fast = True  # no memo, which would also record shared references

    def persistent_id(self, obj):
        # Fits hold lambdas and their own bound methods, which do not pickle.
        return id(obj) if isinstance(obj, (FunctionType, MethodType)) else None


def _state(fit: Feols) -> dict[str, tuple[object, bytes]]:
    """Record every attribute stored on the fit and its current value."""
    state = {}
    for name, value in vars(fit).items():
        buffer = io.BytesIO()
        _ValuePickler(buffer).dump(value)
        state[name] = (value, buffer.getvalue())
    return state


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", sorted(PUBLIC_METHODS - ESTIMATION_STEPS - {"vcov"}))
def test_only_vcov_changes_a_fit(fits, data, method):
    call = CALLS.get(method, lambda fit, data: getattr(fit, method)())
    written = {}
    has_run = False
    for (case, retention), models in fits.items():
        fit = deepcopy(models[0])
        if not hasattr(fit, method):
            continue
        if method == "plot_ritest":  # plots what ritest() stored
            with suppress(*REJECTIONS):
                CALLS["ritest"](fit, data)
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
            old, old_value = before.get(name, (None, None))
            new, new_value = after.get(name, (None, None))
            if old is not new or old_value != new_value:
                written.setdefault(name, (case, retention))
    plt.close("all")

    assert has_run, f"{method}() rejected every fit; check its arguments in CALLS"
    assert written.keys() == WRITERS.get(method, set()), (
        f"{method}() changed {written}; expected {WRITERS.get(method, 'no change')}"
    )


@pytest.mark.parametrize("retention", RETENTION)
@pytest.mark.parametrize("case", CASES)
def test_deprecated_get_performance_keeps_the_fit_statistics(fits, case, retention):
    """The alias computes `fitstat` again and stores it, so it must be the same."""
    fit = deepcopy(fits[case, retention][0])
    before = _state(fit)
    # Computing statistics reads state that the retention options omit. IV, quantile
    # and fixed-effects-only fits have none to compute, so the call always works.
    has_statistics = np.isfinite(astuple(fit.fitstat)).any()
    may_fail = retention != "default" and has_statistics
    with (
        suppress(AttributeError) if may_fail else nullcontext(),
        pytest.warns(PyfixestDeprecationWarning, match="get_performance"),
    ):
        fit.get_performance()
    after = _state(fit)
    assert [name for name in after if after[name][1] != before[name][1]] == []
