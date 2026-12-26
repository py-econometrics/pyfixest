from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pyhdfe
import pytest
from within import Effect, PreconditionerConfig, Solver
from within.config import Staleness

import pyfixest as pf
import pyfixest.demeaners as demeaners
from pyfixest.core import demean as demean_rs
from pyfixest.core.demean import demean_within, within_preconditioner_name
from pyfixest.demeaners import LsmrDemeaner, MapDemeaner, _resolve_preconditioner
from pyfixest.estimation.internals.demean_ import DemeanCache, DemeanedData
from pyfixest.estimation.numba.demean_nb import demean as demean_numba
from tests._torch_test_utils import HAS_TORCH, torch_param

GENERIC_DEMEAN_FUNCS = [
    pytest.param(demean_numba, id="demean_numba"),
    pytest.param(demean_rs, id="demean_rs"),
]

if HAS_TORCH:
    from pyfixest.estimation.torch.demean_torch_ import demean_torch

    GENERIC_DEMEAN_FUNCS.append(pytest.param(demean_torch, id="demean_torch"))


MODEL_DEMEANERS = [
    pytest.param(MapDemeaner(backend="numba"), id="numba"),
    pytest.param(MapDemeaner(backend="rust"), id="rust"),
    pytest.param(LsmrDemeaner(), id="within"),
]

if HAS_TORCH:
    MODEL_DEMEANERS.append(
        pytest.param(
            LsmrDemeaner(backend="torch", device="cpu"),
            id="lsmr_torch_cpu",
        )
    )


TORCH_DEVICE_DEMEANERS = [
    torch_param(("demean_torch_cpu", 1e-6, 1e-8), id="demean_torch_cpu"),
    torch_param(("demean_torch_mps", 1e-3, 1e-3), id="demean_torch_mps", require="mps"),
    torch_param(
        ("demean_torch_cuda", 1e-6, 1e-8), id="demean_torch_cuda", require="cuda"
    ),
    torch_param(
        ("demean_torch_cuda32", 1e-3, 1e-3),
        id="demean_torch_cuda32",
        require="cuda",
    ),
]


@pytest.fixture(scope="module")
def demean_data():
    rng = np.random.default_rng(929291)

    n_obs = 1_000
    n_cols = 10
    x = rng.normal(0, 1, n_cols * n_obs).reshape((n_obs, n_cols))
    f1 = rng.choice(list(range(n_cols)), n_obs).reshape((n_obs, 1))
    f2 = rng.choice(list(range(n_cols)), n_obs).reshape((n_obs, 1))
    flist = np.concatenate((f1, f2), axis=1).astype(np.uint64)
    weights = rng.uniform(0, 1, n_obs)

    return x, flist, weights


@pytest.mark.parametrize("demean_func", GENERIC_DEMEAN_FUNCS)
def test_demean(benchmark, demean_func, demean_data):
    x, flist, weighted = demean_data

    # without weights
    weights = np.ones(x.shape[0])
    algorithm = pyhdfe.create(flist)
    res_pyhdfe = algorithm.residualize(x)
    res_pyfixest, _ = demean_func(x, flist, weights, tol=1e-10)
    assert np.allclose(res_pyhdfe[10, 0:], res_pyfixest[10, 0:], rtol=1e-06, atol=1e-08)

    # with weights
    algorithm = pyhdfe.create(flist)
    res_pyhdfe = algorithm.residualize(x, weighted.reshape((x.shape[0], 1)))
    res_pyfixest, _ = benchmark(demean_func, x, flist, weighted, tol=1e-10)
    assert np.allclose(res_pyhdfe[10, 0:], res_pyfixest[10, 0:], rtol=1e-06, atol=1e-08)


@pytest.mark.parametrize(("backend_name", "rtol", "atol"), TORCH_DEVICE_DEMEANERS)
def test_torch_device_backends_match_pyhdfe(backend_name, rtol, atol, demean_data):
    from pyfixest.estimation.torch.demean_torch_ import (
        demean_torch_cpu,
        demean_torch_cuda,
        demean_torch_cuda32,
        demean_torch_mps,
    )

    backend_map = {
        "demean_torch_cpu": demean_torch_cpu,
        "demean_torch_mps": demean_torch_mps,
        "demean_torch_cuda": demean_torch_cuda,
        "demean_torch_cuda32": demean_torch_cuda32,
    }

    x, flist, weights = demean_data
    demean_func = backend_map[backend_name]

    algorithm = pyhdfe.create(flist)
    res_pyhdfe = algorithm.residualize(x)
    res_torch, success = demean_func(x, flist, np.ones(x.shape[0]), tol=1e-10)
    assert success, f"{backend_name} did not converge on unweighted demeaning"
    np.testing.assert_allclose(res_torch, res_pyhdfe, rtol=rtol, atol=atol)

    res_pyhdfe = algorithm.residualize(x, weights.reshape((x.shape[0], 1)))
    res_torch, success = demean_func(x, flist, weights, tol=1e-10)
    assert success, f"{backend_name} did not converge on weighted demeaning"
    np.testing.assert_allclose(res_torch, res_pyhdfe, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("demeaner", "rtol", "atol"),
    [
        pytest.param(
            LsmrDemeaner(),
            1e-6,
            1e-7,
            id="within-default",
        ),
        (
            LsmrDemeaner(preconditioner="additive"),
            1e-6,
            1e-8,
        ),
        (
            LsmrDemeaner(
                fixef_atol=1e-10,
                fixef_btol=1e-10,
            ),
            1e-6,
            1e-8,
        ),
        (
            LsmrDemeaner(
                preconditioner="off",
                fixef_atol=1e-10,
                fixef_btol=1e-10,
                fixef_maxiter=10_000,
            ),
            1e-6,
            1e-8,
        ),
    ],
)
def test_within_solver_variants_match_pyhdfe(demeaner, rtol, atol, demean_data):
    x, flist, weights = demean_data

    algorithm = pyhdfe.create(flist)
    expected_unweighted = algorithm.residualize(x)
    result_unweighted, success, _ = demeaner.demean(
        x=x,
        flist=flist,
        weights=np.ones(x.shape[0]),
    )
    assert success
    # On this unit-scale fixture, adaptive's default stopping tolerance (1e-8)
    # leaves maximum absolute errors of about 8e-8 unweighted and 6e-8 weighted.
    # It is not an elementwise error bound: allow 1e-7 near zero for the default
    # case, retaining rtol=1e-6. The tighter adaptive solve still uses atol=1e-8.
    np.testing.assert_allclose(
        result_unweighted,
        expected_unweighted,
        rtol=rtol,
        atol=atol,
        err_msg="Unweighted demeaned values differ from pyhdfe",
    )

    expected_weighted = algorithm.residualize(x, weights.reshape((x.shape[0], 1)))
    result_weighted, success, _ = demeaner.demean(
        x=x,
        flist=flist,
        weights=weights,
    )
    assert success
    np.testing.assert_allclose(
        result_weighted,
        expected_weighted,
        rtol=rtol,
        atol=atol,
        err_msg="Weighted demeaned values differ from pyhdfe",
    )


def test_demean_within_returns_preconditioner_for_reuse(demean_data):
    x, flist, weights = demean_data

    result, success, preconditioner = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
    )
    assert success
    assert isinstance(preconditioner, pf.Preconditioner)
    assert preconditioner.nrows == preconditioner.ncols

    # Reusing the preconditioner yields the same demeaned output.
    result_reused, success_reused, preconditioner_reused = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
        preconditioner=preconditioner,
    )
    assert success_reused
    assert preconditioner_reused is not None
    # Structural match: reused returns a wrapper around the same factorization
    # (same variant and DOF count) but not the same Python object — pyo3
    # round-trips produce fresh wrappers, matching upstream's value semantics.
    assert preconditioner_reused is not preconditioner
    assert preconditioner_reused.config == preconditioner.config
    assert preconditioner_reused.nrows == preconditioner.nrows
    assert preconditioner_reused.ncols == preconditioner.ncols
    assert (
        preconditioner_reused.build_duration_seconds
        == preconditioner.build_duration_seconds
    )
    # Solve-equivalence is the load-bearing correctness check: same factorization
    # applied to the same data must yield bitwise-identical demeaned output.
    np.testing.assert_allclose(result_reused, result, rtol=1e-10, atol=1e-10)


def test_demean_within_preconditioner_reports_build_time(demean_data):
    """The preconditioner must report its build time in seconds as a float.
    If the preconditioner is reused, we still report the initial build time,
    and not a new build time of approximately 0.
    """
    x, flist, weights = demean_data

    _, success, preconditioner = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
    )
    assert success
    assert preconditioner is not None

    build_time = preconditioner.build_duration_seconds
    assert isinstance(build_time, float)
    assert build_time >= 0.0

    # the build time survives preconditioner reuse unchagned
    # 1) directly feed preconditioner
    _, success_reused, preconditioner_reused = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
        preconditioner=preconditioner,
    )
    assert success_reused
    assert preconditioner_reused is not None
    assert preconditioner_reused.build_duration_seconds == build_time

    # 2) load cached preconditioner
    # The build cost survives serialization unchanged.
    restored = pickle.loads(pickle.dumps(preconditioner))
    assert restored.build_duration_seconds == build_time
    _, success_reused, preconditioner_reused = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
        preconditioner=restored,
    )
    assert success_reused
    assert preconditioner_reused is not None
    assert preconditioner_reused.build_duration_seconds == build_time


def test_demean_within_preconditioner_pickle_roundtrip(demean_data):
    x, flist, weights = demean_data

    result, success, preconditioner = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
    )
    assert success
    assert preconditioner is not None

    restored = pickle.loads(pickle.dumps(preconditioner))
    assert isinstance(restored, pf.Preconditioner)
    assert restored.nrows == preconditioner.nrows
    assert restored.ncols == preconditioner.ncols

    result_reused, success_reused, _ = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
        preconditioner=restored,
    )
    assert success_reused
    np.testing.assert_allclose(result_reused, result, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "demeaner,backend",
    [(MapDemeaner(), "MAP"), (LsmrDemeaner(backend="torch"), "torch LSMR")],
)
def test_demeaner_rejects_explicit_effects(demean_data, demeaner, backend):
    x, flist, weights = demean_data
    effects = [
        Effect(
            levels=np.ascontiguousarray(flist[:, column], dtype=np.uint32),
            intercept=True,
            slopes=[np.ascontiguousarray(x[:, 0])] if column == 0 else [],
        )
        for column in range(flist.shape[1])
    ]

    with pytest.raises(
        TypeError, match=rf"not supported by the {backend}.*LsmrDemeaner"
    ):
        demeaner.demean(x=x, flist=effects, weights=weights)


def test_demean_within_rejects_invalid_preconditioner():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 2))
    flist = np.column_stack(
        [rng.integers(0, 3, size=20), rng.integers(0, 3, size=20)]
    ).astype(np.uint32)
    weights = np.ones(20)

    with pytest.raises(TypeError):
        demean_within(
            x=x,
            flist=flist,
            weights=weights,
            preconditioner=object(),  # type: ignore[arg-type]
        )


def test_demean_within_rejects_unknown_preconditioner_string():
    """Unknown string preconditioners must raise on every FE-count path.

    Regression test: pre-fix, the single-FE MAP fallback bypassed string
    validation and silently accepted garbage like ``preconditioner="bogus"``.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 2))
    weights = np.ones(20)

    single = np.asfortranarray(rng.integers(0, 3, size=(20, 1)).astype(np.uint32))
    multi = np.asfortranarray(
        np.column_stack(
            [rng.integers(0, 3, size=20), rng.integers(0, 3, size=20)]
        ).astype(np.uint32)
    )
    for flist in (single, multi):
        with pytest.raises(ValueError, match="bogus"):
            demean_within(
                x=x,
                flist=flist,
                weights=weights,
                preconditioner="bogus",
            )


def test_demean_within_rejects_mismatched_preconditioner(demean_data):
    """Reusing a preconditioner built for a smaller FE design must raise."""
    x, flist, weights = demean_data

    # Build a preconditioner on a *smaller* 2-FE design (fewer levels per factor).
    flist_small = (flist % 5).astype(np.uint32, copy=False)
    _, _, small_pre = demean_within(
        x=x,
        flist=flist_small,
        weights=weights,
    )
    assert small_pre is not None

    with pytest.raises(ValueError, match="DOF"):
        demean_within(
            x=x,
            flist=flist.astype(np.uint32, copy=False),
            weights=weights,
            preconditioner=small_pre,
        )


@pytest.mark.parametrize(
    "preconditioner",
    [
        "adaptive",
        "additive",
        "diagonal",
    ],
)
def test_lsmr_within_reuses_cached_preconditioner(preconditioner, demean_data):
    """End-to-end coverage of ``LsmrDemeaner.demean``'s preconditioner-reuse policy.

    Context
    -------
    `LsmrDemeaner.demean`` is the strategy entry point that the model-side
    `DemeanCache` calls to demean working data on each iteration. The
    `cached_preconditioner` argument is the callsite-supplied
    factorization that turns IWLS's "build the factorization once, reuse it
    across iterations" claim into reality. The method returns the
    preconditioner actually used so the cache can hold onto it for the next
    solve. This test exercises that contract directly, bypassing the model
    classes and the cache so failures point at the reuse logic instead of
    the IWLS loop.

    Three behaviours are pinned down:

    Leg 1 — first call reports the freshly built preconditioner
        With no `cached_preconditioner`, `LsmrDemeaner(backend="within")`
        builds the requested factorization. The method must return it as
        the third tuple element so the caller can hold onto it.

    Leg 2 — subsequent calls reuse the supplied preconditioner under changed
    weights (the IWLS hot path)
        IWLS changes the working weights at every iteration (`W := W * mu`).
        A pure implementation would rebuild the preconditioner each time,
        which is the expensive step. Passing the first-iteration factorization
        back in via `cached_preconditioner` lets us reuse it even though
        the weights — and therefore the true normal-equations operator — have
        changed. The factorization is "stale" in that sense, but LSMR still
        converges to the correct demeaned values, just possibly in a few more
        iterations. We simulate a weight change with ``weights + 0.25``, then
        check both that the method returns the *same* Python object (no
        rebuild) and that the demeaned output still matches an independent
        ground truth.

        Ground truth comes from ``pyhdfe.residualize`` — a separate, mature
        FE-residualization implementation. Matching it under changed weights
        is the strongest evidence that the stale-preconditioner path is
        mathematically correct, not just self-consistent.

    Leg 3 — passing a cached preconditioner back via ``LsmrDemeaner``
    reproduces the original solve
        This is the documented "save in session 1, reload in session 2"
        workflow in miniature. A fresh ``LsmrDemeaner(preconditioner=...)``
        with the *original* weights should reproduce leg 1's output bit-for-bit
        because we are running the same LSMR with the same factorization on
        the same data.

    Tolerance choices
    -----------------
    Leg 2 uses ``rtol=1e-6, atol=1e-8`` because pyhdfe and ``within`` are two
    different iterative solvers; they agree to within solver tolerance, not
    machine precision. Leg 3 uses ``1e-10`` on both because we are comparing
    ``within`` against itself with identical inputs — only floating-point
    summation order from rayon parallelism could differ.
    """
    x, flist, weights = demean_data
    demeaner = LsmrDemeaner(
        backend="within",
        preconditioner=preconditioner,
        fixef_atol=1e-10,
        fixef_btol=1e-10,
        fixef_maxiter=10_000,
    )

    # ----- Leg 1: no cache → build a fresh preconditioner and return it.
    result, success, built = demeaner.demean(
        x=x,
        flist=flist,
        weights=weights,
    )
    assert success
    assert isinstance(built, pf.Preconditioner), (
        "first call must report the freshly built preconditioner"
    )
    assert within_preconditioner_name(built) == preconditioner

    # ----- Leg 2: changed weights, cached preconditioner supplied. Mimics
    # an IWLS iteration where only the working weights moved. The method
    # must reuse the cached factorization (same variant + DOF count; pyo3
    # produces a fresh wrapper, identity semantics match upstream ``within``)
    # and the result must still be numerically correct under the *new* weights.
    adjusted_weights = weights + 0.25
    result_reused, success, reused = demeaner.demean(
        x=x,
        flist=flist,
        weights=adjusted_weights,
        cached_preconditioner=built,
    )
    assert success
    assert isinstance(reused, pf.Preconditioner)
    assert reused.config == built.config
    assert reused.nrows == built.nrows
    assert reused.ncols == built.ncols
    assert reused.build_duration_seconds == built.build_duration_seconds

    # Independent ground truth: pyhdfe residualizes the same design+weights
    # via its own MAP solver. Matching it proves the stale-preconditioner
    # path produces correct demeaned values, not just plausible ones.
    expected_reused = pyhdfe.create(flist).residualize(
        x, adjusted_weights.reshape((x.shape[0], 1))
    )
    np.testing.assert_allclose(
        result_reused,
        expected_reused,
        rtol=1e-6,
        atol=1e-8,
        err_msg="stale-preconditioner LSMR must still converge to the correct residuals",
    )

    # ----- Leg 3: explicit preconditioner reuse via ``LsmrDemeaner``. Mimics
    # the across-sessions workflow: pull the built preconditioner (or a
    # pickled+restored copy) and pass it through
    # ``LsmrDemeaner(preconditioner=...)``. With the original weights, the
    # result must reproduce leg 1 down to floating-point noise.
    explicit_demeaner = LsmrDemeaner(
        backend="within",
        preconditioner=built,
        fixef_atol=1e-10,
        fixef_btol=1e-10,
        fixef_maxiter=10_000,
    )
    result_explicit, success, _ = explicit_demeaner.demean(
        x=x,
        flist=flist,
        weights=weights,
    )
    assert success
    np.testing.assert_allclose(
        result_explicit,
        result,
        rtol=1e-10,
        atol=1e-10,
        err_msg="same precond + same weights + same data must reproduce the original solve",
    )


def test_demean_cache_replaces_unescalated_adaptive_preconditioner(demean_data):
    """Keep the additive preconditioner once it replaces a cached adaptive one.

    Build the preconditioners separately and check three cache rules: additive
    replaces adaptive, adaptive cannot replace additive, and additive cannot
    replace an explicitly diagonal preconditioner.

    This checks which object is saved, without making a solver switch from
    adaptive to additive. Saving the additive object lets later solves reuse
    its expensive setup if they need it; some solves need only diagonal.
    """
    x, flist, weights = demean_data
    flist = flist.astype(np.uint32)
    _, _, adaptive = demean_within(x, flist, weights, preconditioner="adaptive")
    _, _, additive = demean_within(x, flist, weights, preconditioner="additive")
    _, _, diagonal = demean_within(x, flist, weights, preconditioner="diagonal")
    na_index = frozenset()

    cache = DemeanCache()
    cache.seed_preconditioner(na_index, adaptive)
    cache.seed_preconditioner(na_index, additive)
    assert cache.lookup_preconditioner[na_index] is additive
    cache.seed_preconditioner(na_index, adaptive)
    assert cache.lookup_preconditioner[na_index] is additive

    cache = DemeanCache()
    cache.seed_preconditioner(na_index, diagonal)
    cache.seed_preconditioner(na_index, additive)
    assert cache.lookup_preconditioner[na_index] is diagonal


def test_iwls_cache_keeps_later_adaptive_escalation(demean_data, monkeypatch):
    """Reuse additive Schwarz after an adaptive solve builds it, as weights change.

    Simulate the weighted demeaning steps used in iteratively reweighted least
    squares (IWLS), without running a full Poisson or GLM fit. First, demeaning
    all-zero data leaves the initial adaptive preconditioner in the cache.
    Next, demeaning nonzero data with changed weights forces the solver to
    build additive Schwarz and save it in the cache. A third solve changes
    the weights again and must reuse that saved object without rebuilding it.

    Compare both nonzero results with pyhdfe using each solve's current weights.
    This checks that reusing the preconditioner still gives the correct weighted
    projection. Also check that no demeaned values are cached: these projections
    must be recomputed when the weights change.
    """
    x, flist, weights = demean_data
    # A tuned ladder makes the adaptive handle escalate on its first iteration.
    preconditioner = Solver(
        np.asfortranarray(flist, dtype=np.uint32),
        weights=weights,
        preconditioner=PreconditionerConfig.Adaptive(
            stall=Staleness(window=1, threshold=0.0)
        ),
    ).preconditioner
    demeaner = LsmrDemeaner(
        preconditioner=preconditioner, fixef_atol=1e-10, fixef_btol=1e-10
    )
    calls = []
    original = demeaners.demean_within

    def record_solve(**kwargs):
        result = original(**kwargs)
        calls.append((kwargs["preconditioner"], result[2]))
        return result

    monkeypatch.setattr(demeaners, "demean_within", record_solve)
    cache = DemeanCache()
    sample = frozenset()
    cache.demean_array(
        x=np.zeros_like(x),
        flist=flist,
        weights=weights,
        na_index=sample,
        demeaner=demeaner,
    )
    assert within_preconditioner_name(cache.lookup_preconditioner[sample]) == "adaptive"

    for shift in (0.25, 0.5):
        current_weights = weights + shift
        result = cache.demean_array(
            x=x,
            flist=flist,
            weights=current_weights,
            na_index=sample,
            demeaner=demeaner,
        )
        expected = pyhdfe.create(flist).residualize(x, current_weights[:, None])
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-8)

    # `config` stays adaptive after escalation; only the repr names the map.
    additive = calls[1][1]
    assert repr(additive).startswith("Preconditioner(Additive")
    assert calls[2][0] is additive
    assert cache.lookup_preconditioner[sample] is calls[2][1]
    assert repr(calls[2][1]) == repr(additive)
    assert calls[2][1].build_duration_seconds == additive.build_duration_seconds
    assert not cache.lookup_demeaned_data


def test_later_model_reuses_escalated_explicit_adaptive_preconditioner(
    demean_data, monkeypatch
):
    """A later OLS or IV model starts from the escalated preconditioner.

    The first model's solve escalates an explicitly supplied adaptive
    preconditioner to additive Schwarz. A later model that adds a column must
    start from that cached object, not from the supplied one, which would
    restart at the diagonal map and replace the cached additive Schwarz.
    """
    x, flist, weights = demean_data
    # A tuned ladder makes the adaptive handle escalate on its first iteration.
    supplied = Solver(
        np.asfortranarray(flist, dtype=np.uint32),
        weights=weights,
        preconditioner=PreconditionerConfig.Adaptive(
            stall=Staleness(window=1, threshold=0.0)
        ),
    ).preconditioner
    demeaner = LsmrDemeaner(preconditioner=supplied, fixef_atol=1e-10, fixef_btol=1e-10)
    calls = []
    original = demeaners.demean_within

    def record_solve(**kwargs):
        result = original(**kwargs)
        calls.append((kwargs["preconditioner"], result[2]))
        return result

    monkeypatch.setattr(demeaners, "demean_within", record_solve)
    cache = DemeanCache()
    sample = frozenset()
    for x_keys in (("x1",), ("x1", "x2")):
        _, design, _ = cache.demean_yx(
            x[:, :1],
            x[:, 1 : 1 + len(x_keys)],
            y_keys=("y",),
            x_keys=x_keys,
            fe=flist,
            weights=weights,
            na_index=sample,
            demeaner=demeaner,
        )
    expected = pyhdfe.create(flist).residualize(x[:, 1:3], weights[:, None])
    np.testing.assert_allclose(design, expected, rtol=1e-6, atol=1e-8)

    escalated = calls[0][1]
    assert repr(escalated).startswith("Preconditioner(Additive")
    assert calls[1][0] is escalated
    assert repr(cache.lookup_preconditioner[sample]) == repr(escalated)


def test_lsmr_within_reports_no_preconditioner_when_unused(demean_data):
    """`LsmrDemeaner.demean` reports `None` whenever no preconditioner ran.

    Two routes produce that outcome, both pinned here:

    1. `preconditioner="off"` — preconditioning is explicitly disabled, so
       `demean_within` never builds one.
    2. Single-FE design with an explicit `Preconditioner` —
       `demean_within` special-cases single-FE designs to the MAP fallback,
       which ignores the user-supplied object entirely.

    In both, `demean_within`'s third return is `None` and
    `LsmrDemeaner.demean` must propagate that. `fit.preconditioner` is
    supposed to reflect factorizations that actually participated in a solve;
    reporting an unused one would mislead any code that inspects or pickles it.

    Why this is the only regression test for that guard
    ---------------------------------------------------
    The "used" computation is gated on `built is not None`.
    Every other code path has `built is not None` (multi-FE Schwarz ran,
    reporting is correct) or has no explicit preconditioner to mishandle in
    the first place. Without these two cases, a refactor that drops the
    `built is not None` check would silently regress the contract.
    """
    x, flist, weights = demean_data

    # Case 1: preconditioner="off" — demean_within returns built=None.
    expected = pyhdfe.create(flist).residualize(x, weights.reshape((x.shape[0], 1)))
    result_off, success, built_off = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
        preconditioner="off",
        tol=1e-10,
        maxiter=10_000,
    )
    assert success
    assert built_off is None
    np.testing.assert_allclose(result_off, expected, rtol=1e-6, atol=1e-8)

    # Case 2: explicit preconditioner + single-FE design routes to MAP, which
    # ignores the preconditioner. Build a real one on the 2-FE design first
    # so we have a genuine object to feed back in.
    _, _, full_pre = demean_within(
        x=x,
        flist=flist.astype(np.uint32, copy=False),
        weights=weights,
    )
    assert full_pre is not None

    _, success, used = LsmrDemeaner(backend="within", preconditioner=full_pre).demean(
        x=x,
        flist=flist[:, :1],
        weights=weights,
    )
    assert success
    assert used is None, "unused explicit preconditioner must not be reported as used"


@pytest.mark.parametrize(
    ("backend", "requested", "expected"),
    [
        # within: supports adaptive, additive, off, diagonal; auto -> adaptive
        ("within", "auto", "adaptive"),
        ("within", "adaptive", "adaptive"),
        ("within", "additive", "additive"),
        ("within", "off", "off"),
        ("within", "diagonal", "diagonal"),
        # torch: supports diagonal; auto -> diagonal
        ("torch", "auto", "diagonal"),
        ("torch", "diagonal", "diagonal"),
    ],
)
def test_resolve_preconditioner_compatible_silent(backend, requested, expected):
    """Compatible (and ``auto``) requests resolve without warning."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        assert _resolve_preconditioner(backend, requested) == expected


@pytest.mark.parametrize(
    ("backend", "requested", "fallback"),
    [
        ("torch", "adaptive", "diagonal"),
        ("torch", "additive", "diagonal"),
        ("torch", "off", "diagonal"),
    ],
)
def test_resolve_preconditioner_incompatible_warns(backend, requested, fallback):
    """Unsupported requests warn and fall back to the backend's natural default."""
    with pytest.warns(
        UserWarning,
        match=rf"{requested!r}.*{backend!r}.*{fallback!r}",
    ):
        assert _resolve_preconditioner(backend, requested) == fallback


@pytest.mark.skipif(not HAS_TORCH, reason="torch not available")
def test_sparse_dummy_reencodes_non_contiguous_groups():
    from pyfixest.estimation.torch._sparse_dummy import _build_sparse_dummy
    from tests._torch_test_utils import torch

    flist = np.array([[2], [9], [2], [5]], dtype=np.uint64)

    D = _build_sparse_dummy(flist, torch.device("cpu"), torch.float64).to_dense()
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )

    assert torch.equal(D, expected)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not available")
def test_feols_warns_for_experimental_torch_demeaner():
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [0.0, 1.0, 0.0, 1.0],
            "fe": [0, 0, 1, 1],
        }
    )

    with pytest.warns(UserWarning, match="experimental"):
        pf.feols(
            "y ~ x | fe",
            data=data,
            demeaner=LsmrDemeaner(backend="torch", device="cpu"),
        )


@pytest.mark.filterwarnings(
    "ignore:The torch LSMR demeaner backend is experimental:UserWarning"
)
@pytest.mark.parametrize("demeaner", MODEL_DEMEANERS)
def test_demean_model_no_fixed_effects(benchmark, demeaner):
    """Test DemeanCache.demean_yx when there are no fixed effects."""
    # Create sample data
    N = 1000
    rng = np.random.default_rng(42)
    Y = pd.DataFrame({"y": rng.normal(size=N)})
    X = pd.DataFrame({"x1": rng.normal(size=N), "x2": rng.normal(size=N)})
    weights = np.ones(N)
    cache = DemeanCache()

    # Test without fixed effects
    response = Y.to_numpy(copy=True)
    design = X.to_numpy(copy=True)
    Yd, Xd, _ = benchmark(
        cache.demean_yx,
        Y=response,
        X=design,
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=None,
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # When no fixed effects, output should equal input
    assert np.allclose(Y.values, Yd)
    assert np.allclose(X.values, Xd)
    assert cache.lookup_demeaned_data == {}
    assert response.flags.writeable
    assert design.flags.writeable


@pytest.mark.parametrize("demeaner", MODEL_DEMEANERS)
def test_demean_model_with_fixed_effects(benchmark, demeaner):
    """Test DemeanCache.demean_yx with fixed effects."""
    # Create sample data
    N = 1000
    rng = np.random.default_rng(42)

    Y = pd.DataFrame({"y": rng.normal(0, 1, N)})
    X = pd.DataFrame({"x1": rng.normal(0, 1, N), "x2": rng.normal(0, 1, N)})
    fe = pd.DataFrame({"fe1": rng.integers(0, 10, N), "fe2": rng.integers(0, 5, N)})
    weights = np.ones(N)
    lookup_dict = {}
    cache = DemeanCache(lookup_dict)

    # Run demean_yx
    Yd, Xd, _ = benchmark(
        cache.demean_yx,
        Y=Y.to_numpy(),
        X=X.to_numpy(),
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # Verify results are different from input (since we're demeaning)
    assert not np.allclose(Y.values, Yd)
    assert not np.allclose(X.values, Xd)

    # Verify results are cached in lookup_dict
    assert frozenset() in lookup_dict
    cached_data = lookup_dict[frozenset()]
    assert isinstance(cached_data, DemeanedData)
    assert cached_data.column_keys == ("y", "x1", "x2")
    assert np.allclose(cached_data.values[:, :1], Yd)
    assert np.allclose(cached_data.values[:, 1:], Xd)


@pytest.mark.parametrize("demeaner", MODEL_DEMEANERS)
def test_demean_model_with_weights(benchmark, demeaner):
    """Test DemeanCache.demean_yx with weights."""
    N = 1000
    rng = np.random.default_rng(42)

    Y = pd.DataFrame({"y": rng.normal(0, 1, N)})
    X = pd.DataFrame({"x1": rng.normal(0, 1, N), "x2": rng.normal(0, 1, N)})
    fe = pd.DataFrame({"fe1": rng.integers(0, 10, N)})
    weights = rng.uniform(0.5, 1.5, N)
    cache = DemeanCache()

    # Run with weights
    Yd, Xd, _ = benchmark(
        cache.demean_yx,
        Y=Y.to_numpy(),
        X=X.to_numpy(),
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # Run the explicit unweighted fast path (fresh cache to avoid cache hit)
    Yd_unweighted, Xd_unweighted, _ = DemeanCache().demean_yx(
        Y=Y.to_numpy(),
        X=X.to_numpy(),
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=fe.to_numpy(),
        weights=None,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # Results should be different with weights vs without
    assert not np.allclose(Yd, Yd_unweighted)
    assert not np.allclose(Xd, Xd_unweighted)


@pytest.mark.parametrize("demeaner", MODEL_DEMEANERS)
def test_demean_model_caching(benchmark, demeaner):
    """Test the caching behavior of DemeanCache.demean_yx."""
    N = 1000
    rng = np.random.default_rng(42)

    Y = pd.DataFrame({"y": rng.normal(0, 1, N)})
    X = pd.DataFrame({"x1": rng.normal(0, 1, N), "x2": rng.normal(0, 1, N)})
    fe = pd.DataFrame({"fe1": rng.integers(0, 10, N)})
    weights = np.ones(N)
    lookup_dict = {}
    first_cache = DemeanCache(lookup_dict)
    assert first_cache.lookup_demeaned_data is lookup_dict

    # First run - should compute and cache
    Yd1, Xd1, _ = first_cache.demean_yx(
        Y=Y.to_numpy(),
        X=X.to_numpy(),
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # Second run - should use cache (shared lookup, fresh per-model cache)
    second_cache = DemeanCache(lookup_dict)
    assert second_cache.lookup_demeaned_data is lookup_dict
    Yd2, Xd2, _ = benchmark(
        second_cache.demean_yx,
        Y=Y.to_numpy(),
        X=X.to_numpy(),
        y_keys=Y.columns,
        x_keys=X.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )

    # Results should be identical
    assert np.allclose(Yd1, Yd2)
    assert np.allclose(Xd1, Xd2)
    original_entry = lookup_dict[frozenset()]
    assert np.shares_memory(Xd1, original_entry.values)
    assert np.shares_memory(Xd2, original_entry.values)
    original_values = original_entry.values.copy()

    # A complete cache hit still follows the requested order, including the
    # empty-design case used by fixed-effect-only specifications.
    _, Xd_reordered, _ = DemeanCache(lookup_dict).demean_yx(
        Y=Y.to_numpy(),
        X=X[["x2", "x1"]].to_numpy(),
        y_keys=Y.columns,
        x_keys=("x2", "x1"),
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )
    Yd_empty, Xd_empty, _ = DemeanCache(lookup_dict).demean_yx(
        Y=Y.to_numpy(),
        X=np.empty((N, 0)),
        y_keys=Y.columns,
        x_keys=(),
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )
    np.testing.assert_allclose(
        Xd_reordered,
        Xd1[:, ::-1],
        err_msg="complete cache hit changed demeaned design order",
    )
    np.testing.assert_allclose(
        Yd_empty,
        Yd1,
        err_msg="empty-design cache hit changed demeaned response",
    )
    assert Xd_empty.shape == (N, 0)

    # Returned arrays are backed by the shared cache entry, so none of them may
    # be written to - whichever selection path produced them. Xd1 comes from a
    # cache miss, Xd2 from an in-order hit (a view), Xd_reordered from an
    # out-of-order hit (a copy).
    for name, demeaned in (
        ("miss", Xd1),
        ("in-order hit", Xd2),
        ("out-of-order hit", Xd_reordered),
        ("response", Yd1),
    ):
        assert not demeaned.flags.writeable, f"{name} returned a writable array"
        with pytest.raises(ValueError, match="read-only"):
            demeaned.flat[0] = 0

    # Add new variable and verify partial caching
    X_new = pd.DataFrame(
        {
            "x4": rng.normal(0, 1, N),
            "x1": X["x1"],
            "x3": rng.normal(0, 1, N),
            "x2": X["x2"],
        }
    )

    _, Xd3, _ = DemeanCache(lookup_dict).demean_yx(
        Y=Y.to_numpy(),
        X=X_new.to_numpy(),
        y_keys=Y.columns,
        x_keys=X_new.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )
    _, Xd3_fresh, _ = DemeanCache().demean_yx(
        Y=Y.to_numpy(),
        X=X_new.to_numpy(),
        y_keys=Y.columns,
        x_keys=X_new.columns,
        fe=fe.to_numpy(),
        weights=weights,
        na_index=frozenset(),
        demeaner=demeaner,
    )
    assert lookup_dict[frozenset()] is not original_entry
    np.testing.assert_array_equal(original_entry.values, original_values)
    assert np.shares_memory(Xd1, original_entry.values)
    assert np.shares_memory(Xd2, original_entry.values)

    # Requested output order matches an independent solve, while the shared
    # cache keeps first-seen insertion order and all earlier columns.
    assert np.allclose(Xd3, Xd3_fresh)
    assert np.allclose(Xd3[:, [1, 3]], Xd2)
    cached_data = lookup_dict[frozenset()]
    assert isinstance(cached_data, DemeanedData)
    assert cached_data.column_keys == ("y", "x1", "x2", "x4", "x3")
    assert not cached_data.values.flags.writeable


@pytest.mark.parametrize(
    "demeaner",
    [
        pytest.param(MapDemeaner(backend="numba", fixef_maxiter=1), id="numba"),
        pytest.param(MapDemeaner(backend="rust", fixef_maxiter=1), id="rust"),
        torch_param(
            LsmrDemeaner(backend="torch", device="cpu", fixef_maxiter=1),
            id="lsmr_torch_cpu",
        ),
    ],
)
def test_demean_model_maxiter_convergence_failure(demeaner):
    """Test that DemeanCache.demean_yx fails when maxiter is too small."""
    N = 100
    rng = np.random.default_rng(42)

    Y = pd.DataFrame({"y": rng.normal(0, 1, N)})
    X = pd.DataFrame({"x1": rng.normal(0, 1, N)})
    # Many fixed effects to make convergence difficult
    fe = pd.DataFrame(
        {"fe1": rng.choice(N // 10, N), "fe2": rng.choice(N // 10, N)}
    )  # Each obs is its own FE
    weights = np.ones(N)

    # Should fail with very small maxiter
    with pytest.raises(
        ValueError, match=r"Demeaning with .*failed to converge.*fixef_maxiter=1"
    ):
        DemeanCache().demean_yx(
            Y=Y.to_numpy(),
            X=X.to_numpy(),
            y_keys=Y.columns,
            x_keys=X.columns,
            fe=fe.to_numpy(),
            weights=weights,
            na_index=frozenset(),
            demeaner=demeaner,
        )


@pytest.mark.parametrize("estimator", [pf.feols, pf.fepois])
@pytest.mark.parametrize(
    "demeaner",
    [MapDemeaner(), LsmrDemeaner(preconditioner="diagonal")],
)
def test_estimator_integration_maxiter(estimator, demeaner):
    """Integration test: Test fixef_maxiter flows from demeaner to demean."""
    N = 1000  # More observations
    rng = np.random.default_rng(42)

    # Create data with many (but not N) fixed effects
    data = pd.DataFrame(
        {
            "y": rng.poisson(2, N),
            "x": rng.normal(0, 1, N),
            "fe": rng.integers(0, 50, N),  # 50 fixed effects, not N
            "fe2": rng.integers(0, 25, N),
        }
    )

    # Should fail with tiny maxiter
    with pytest.raises(
        ValueError, match=r"Demeaning with .*failed to converge.*fixef_maxiter=1"
    ):
        estimator(
            "y ~ x | fe + fe2",
            data=data,
            demeaner=replace(demeaner, fixef_maxiter=1),
        )

    # Should work with default
    model = estimator("y ~ x | fe + fe2", data=data, demeaner=demeaner)
    assert model is not None


@pytest.mark.parametrize("demeaner", MODEL_DEMEANERS)
def test_demean_complex_fixed_effects(benchmark, demeaner):
    """Benchmark demean functions with complex multi-level fixed effects."""
    X, flist, weights = generate_complex_fixed_effects_data()

    X_demeaned, success, _ = benchmark.pedantic(
        demeaner.demean,
        args=(X, flist, weights),
        iterations=1,
        rounds=1,
        warmup_rounds=0,
    )

    assert success, "Benchmarked demeaning should succeed"
    assert X_demeaned.shape == X.shape


def generate_complex_fixed_effects_data():
    """
    Complex fixed effects example ported from fixest R-implementation:
    https://github.com/lrberge/fixest/blob/ac1be27fda5fc381c0128b861eaf5bda88af846c/_BENCHMARK/Data%20generation.R#L125 .

    """
    rng = np.random.default_rng(42)
    n = 10**5  # Large dataset for benchmarking
    nb_indiv = n // 20
    nb_firm = max(1, round(n / 160))
    nb_year = max(1, round(n**0.3))
    # Generate fixed effect IDs
    id_indiv = rng.choice(nb_indiv, n, replace=True)
    id_firm_base = rng.integers(0, 21, n) + np.maximum(1, id_indiv // 8 - 10)
    id_firm = np.minimum(id_firm_base, nb_firm - 1)
    id_year = rng.choice(nb_year, n, replace=True)
    # Create variables
    x1 = (
        5 * np.cos(id_indiv)
        + 5 * np.sin(id_firm)
        + 5 * np.sin(id_year)
        + rng.uniform(0, 1, n)
    )
    x2 = np.cos(id_indiv) + np.sin(id_firm) + np.sin(id_year) + rng.normal(0, 1, n)
    y = (
        3 * x1
        + 5 * x2
        + np.cos(id_indiv)
        + np.cos(id_firm) ** 2
        + np.sin(id_year)
        + rng.normal(0, 1, n)
    )
    X = np.column_stack([x1, x2, y])
    flist = np.column_stack([id_indiv, id_firm, id_year]).astype(np.uint64)
    weights = rng.uniform(0.5, 2.0, n)
    return X, flist, weights
