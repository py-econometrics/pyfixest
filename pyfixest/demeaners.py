from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import import_module
from numbers import Integral, Real
from types import ModuleType
from typing import ClassVar, Literal, cast, get_args

import numpy as np
from within import Effect

from pyfixest.core.demean import (
    Preconditioner,
    WithinPreconditionerName,
    demean_within,
    within_preconditioner_name,
)
from pyfixest.errors import PyfixestDeprecationWarning
from pyfixest.utils.dev_utils import _find_stack_level

MapBackend = Literal["numba", "rust"]
LsmrBackend = Literal["within", "torch"]
LsmrPrecision = Literal["float32", "float64"]
TorchDevice = Literal["auto", "cpu", "mps", "cuda"]
LsmrPreconditioner = Literal["auto", "off", "adaptive", "additive", "diagonal"]

_PRECONDITIONER_SUPPORT: dict[LsmrBackend, tuple[set[str], str]] = {
    "within": (set(get_args(WithinPreconditionerName)), "adaptive"),
    "torch": ({"diagonal"}, "diagonal"),
}


def _resolve_preconditioner(backend: LsmrBackend, requested: LsmrPreconditioner) -> str:
    """Resolve `preconditioner` against the supported set of Preconditioners for the
    specified backend.

    `"auto"` always resolves silently to the backend's default.
    An explicit but unsupported value emits a `UserWarning` and is replaced
    with the natural default.
    """
    supported, default = _PRECONDITIONER_SUPPORT[backend]
    if requested == "auto" or requested in supported:
        return default if requested == "auto" else requested
    warnings.warn(
        (
            f"preconditioner={requested!r} is not supported by the {backend!r} "
            f"LSMR backend; falling back to {default!r}."
        ),
        UserWarning,
        stacklevel=_find_stack_level(),
    )
    return default


def _warn_torch_gpu_deprecated(device: str, *, auto: bool = False) -> None:
    """Warn that torch LSMR on an MPS or CUDA device is deprecated."""
    selected = f"device='auto' selected {device!r}. " if auto else ""
    then = " `device='auto'` will then run on CPU." if auto else ""
    warnings.warn(
        (
            f"{selected}The torch LSMR demeaner on GPU devices ('mps' and "
            "'cuda') is deprecated and will be removed in a future release."
            f"{then} Use the default `LsmrDemeaner()` (backend 'within'), which "
            "is faster in most cases, or `device='cpu'` to keep the torch backend."
        ),
        PyfixestDeprecationWarning,
        stacklevel=_find_stack_level(),
    )


def _require_fixed_effect_codes(
    flist: np.ndarray | list[Effect], backend: str
) -> np.ndarray:
    """Require group codes for backends without explicit-effect support."""
    if isinstance(flist, list):
        raise TypeError(
            f"Explicit fixed effects are not supported by the {backend} "
            "demeaner. Use `LsmrDemeaner(backend='within')`, the default demeaner."
        )
    return flist


def _validate_unit_interval_float(value: float, name: str) -> None:

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"`{name}` must be a real number; got {value!r}.")
    # Negated comparisons so that NaN, which fails every comparison, is rejected.
    if not value > 0:
        raise ValueError(f"`{name}` must be strictly positive; got {value!r}.")
    if not value < 1:
        raise ValueError(f"`{name}` must be less than one; got {value!r}.")


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"`{name}` must be an int; got {value!r}.")
    if value <= 0:
        raise ValueError(f"`{name}` must be strictly positive; got {value!r}.")


def _get_numba_demean() -> Callable[..., tuple[np.ndarray, bool]]:
    try:
        from pyfixest.estimation.numba.demean_nb import demean as demean_nb
    except ImportError as exc:
        raise ImportError(
            "The Numba MAP backend requires the optional `numba` extra. "
            "Install it with `pip install pyfixest[numba]`, or use the Rust "
            "MAP backend with `MapDemeaner(backend='rust')`."
        ) from exc

    return cast(Callable[..., tuple[np.ndarray, bool]], demean_nb)


def _import_torch() -> ModuleType:
    try:
        return import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "The torch LSMR backend requires the optional `torch` extra. "
            "Install it with `pip install pyfixest[torch]`, or use the default "
            "`LsmrDemeaner(backend='within')` backend."
        ) from exc


@dataclass(frozen=True, slots=True)
class BaseDemeaner:
    r"""
    Base configuration shared by all fixed-effects demeaners.

    Holds the settings shared by all backends, currently `fixef_maxiter`. This
    class is not passed to an estimation function directly. Use one of the
    concrete demeaners instead:
    [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd), the default, or
    [MapDemeaner](/reference/demeaners.MapDemeaner.qmd). See
    [Choosing a Demeaner Backend](/how-to/demeaner-backends.qmd) for a
    comparison.

    Parameters
    ----------
    fixef_maxiter : int, optional
        Positive iteration limit shared by concrete demeaner backends. Defaults
        to `10_000` here and on `MapDemeaner`; `LsmrDemeaner` defaults to
        `1_000`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    pf.MapDemeaner(), pf.LsmrDemeaner()
    ```

    See Also
    --------
    [MapDemeaner](/reference/demeaners.MapDemeaner.qmd) : Alternating projections configuration.
    [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd) : Sparse least-squares configuration.
    [Choosing a demeaner backend](/how-to/demeaner-backends.qmd) : Demeaner backend selection and optional dependencies.
    """

    fixef_maxiter: int = 10_000
    kind: ClassVar[str]

    def __post_init__(self) -> None:
        _validate_positive_int(self.fixef_maxiter, "fixef_maxiter")


@dataclass(frozen=True, slots=True)
class MapDemeaner(BaseDemeaner):
    r"""
    Method of Alternating Projections (MAP) demeaner.

    Projects out the fixed effects using the method of alternating
    projections until convergence. See
    [Choosing a Demeaner Backend](/how-to/demeaner-backends.qmd) for when to use
    which backend.

    Parameters
    ----------
    fixef_maxiter : int, optional
        Positive maximum number of projection sweeps. Defaults to `10_000`.
    fixef_tol : float, optional
        Convergence tolerance, strictly between 0 and 1. Defaults to `1e-6`.
    backend : {"rust", "numba"}, optional
        Demeaner backend for alternating projections. Defaults to `"rust"`.
        `"numba"` requires `pip install pyfixest[numba]`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_data(seed=1234)

    fit = pf.feols("Y ~ X1 | f1 + f2", data, demeaner=pf.MapDemeaner(fixef_tol=1e-08))
    fit.tidy()
    ```

    See Also
    --------
    [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd) : Sparse least-squares alternative.
    [pf.feols()](/reference/estimation.api.feols.feols.qmd) : Pass the configuration via `demeaner=`.
    [Choosing a demeaner backend](/how-to/demeaner-backends.qmd) : Compare demeaner backends.
    """

    fixef_tol: float = 1e-06
    backend: MapBackend = "rust"
    kind: ClassVar[str] = "map"

    def __post_init__(self) -> None:
        BaseDemeaner.__post_init__(self)
        _validate_unit_interval_float(self.fixef_tol, "fixef_tol")
        if not isinstance(self.backend, str):
            raise TypeError(
                f"MapDemeaner backend must be a string; got {self.backend!r}."
            )
        if self.backend not in get_args(MapBackend):
            raise ValueError(
                f"`backend` must be one of {get_args(MapBackend)}; got {self.backend!r}."
            )

    def with_tol(self, tol: float | None) -> MapDemeaner:
        """Override the `fixef_tol`, used for IWLS acceleration."""
        if tol is None or tol == self.fixef_tol:
            return self
        return replace(self, fixef_tol=tol)

    def demean(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None = None,
        cached_preconditioner: Preconditioner | None = None,
    ) -> tuple[np.ndarray, bool, Preconditioner | None]:
        r"""
        Demean `x` by the fixed effects in `flist` via MAP.

        `cached_preconditioner` is accepted for interface uniformity with
        [LsmrDemeaner](/reference/demeaners.LsmrDemeaner.qmd) and ignored: MAP does not use a
        preconditioner, so the third return value is always `None`. MAP requires
        a group-code array and raises `TypeError` for explicit `within.Effect`
        objects.
        """
        flist = _require_fixed_effect_codes(flist=flist, backend="MAP")
        if weights is None:
            weights = np.ones(x.shape[0], dtype=np.float64)

        if self.backend == "numba":
            demean_func = _get_numba_demean()
        elif self.backend == "rust":
            from pyfixest.core.demean import demean as demean_rs

            demean_func = demean_rs
        else:
            raise ValueError(f"Unknown MapDemeaner backend: {self.backend!r}")

        result, success = demean_func(
            x=x,
            flist=flist.astype(np.uintp, copy=False),
            weights=weights,
            tol=self.fixef_tol,
            maxiter=self.fixef_maxiter,
        )
        return result, success, None


@dataclass(frozen=True, slots=True)
class LsmrDemeaner(BaseDemeaner):
    r"""
    Configure sparse LSMR demeaning of fixed effects.

    Pass an instance via `demeaner=` to an estimation function. The default
    `"within"` demeaner backend solves a sparse least-squares system with
    modified LSMR and adaptive preconditioning. A single fixed effect without
    varying slopes uses MAP instead.

    Parameters
    ----------
    fixef_maxiter : int, optional
        Positive maximum number of iterations. Defaults to `1_000`.
    backend : {"within", "torch"}, optional
        Demeaner backend. Defaults to `"within"`. `"torch"` requires
        `pip install pyfixest[torch]`. Varying slopes such as `f1[z]` and
        `f1[[z]]` require `"within"`.
    precision : {"float32", "float64"}, optional
        Floating-point precision for `"torch"` (default `"float64"`). Ignored
        by `"within"`, which always uses `float64`. An explicit `"mps"` device
        requires `"float32"`.
    device : {"auto", "cpu", "mps", "cuda"}, optional
        Device for `"torch"` (default `"auto"`, preferring CUDA, then MPS when
        `precision="float32"`, otherwise CPU). Ignored by `"within"`, which
        runs on CPU. The `"mps"` and `"cuda"` devices are deprecated and emit
        a `PyfixestDeprecationWarning`, as does `"auto"` when it selects one
        of them. Use the default `"within"` backend or `device="cpu"`.
    fixef_atol : float, optional
        Absolute tolerance, strictly between 0 and 1 (default `1e-8`). See
        Notes.
    fixef_btol : float, optional
        Relative tolerance, strictly between 0 and 1 (default `1e-8`). See
        Notes.
    warn_on_cpu_fallback : bool, optional
        Validated and stored for backwards compatibility, but currently
        ignored by the `"torch"` demeaner backend: setting this to `False` does
        not suppress CPU-fallback warnings. Defaults to `True`.
    preconditioner : {"auto", "adaptive", "off", "additive", "diagonal"} or Preconditioner, optional
        Preconditioner for the LSMR solve (default `"auto"`, which chooses
        `"adaptive"` for `"within"` and `"diagonal"` for `"torch"`). See Notes
        for the supported options and prebuilt
        [Preconditioner](/reference/core.demean.Preconditioner.qmd) reuse.
    local_size : int or None, optional
        Reorthogonalization window for `"within"` (default `None` uses the
        solver default). A positive integer can help on ill-conditioned designs
        at the cost of extra memory. Ignored by `"torch"`.

    Notes
    -----
    Both demeaner backends receive `max(fixef_atol, fixef_btol)` as a single
    stopping tolerance. It controls solver convergence rather than the error in
    each demeaned value or derived statistic.

    Preconditioner choices:

    - `"auto"`: `"adaptive"` on `"within"`, `"diagonal"` on `"torch"`.
    - `"adaptive"` (`"within"` only): starts with `"diagonal"` and escalates to
      `"additive"` (additive Schwarz) if convergence stalls.
    - `"additive"` / `"off"` (`"within"` only): additive Schwarz or no
      preconditioning.
    - `"diagonal"` (`"within"` and `"torch"`): Jacobi diagonal scaling.
    - `Preconditioner` (`"within"` only): reuse `fit.preconditioner` from a
      previous fit with the same fixed-effect design and observation weights
      (raises `ValueError` on `"torch"`).

    An incompatible preconditioner string warns at solve time and falls back to
    the backend default. Single fixed-effect fits use MAP and build no
    preconditioner. In `fepois()` and `feglm()`, IWLS reuses the initial
    preconditioner across iterations with updated working weights (and reuses
    the additive replacement if `"adaptive"` escalates).

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_data(seed=1234)
    fit = pf.feols("Y ~ X1 | f1 + f2", data, demeaner=pf.LsmrDemeaner())
    fit.tidy()
    ```

    Inspect the preconditioner built for this two-way fixed-effect fit:

    ```{python}
    preconditioner = fit.preconditioner
    preconditioner.config, preconditioner.nrows, preconditioner.ncols
    ```

    See Also
    --------
    [MapDemeaner](/reference/demeaners.MapDemeaner.qmd) : Alternating projections alternative.
    [Preconditioner](/reference/core.demean.Preconditioner.qmd) : Inspect and reuse a built preconditioner.
    [Choosing a demeaner backend](/how-to/demeaner-backends.qmd) : Demeaner backend performance, convergence, and reuse.
    """

    fixef_maxiter: int = 1_000
    backend: LsmrBackend = "within"
    precision: LsmrPrecision = "float64"
    device: TorchDevice = "auto"
    fixef_atol: float = 1e-8
    fixef_btol: float = 1e-8
    warn_on_cpu_fallback: bool = True
    preconditioner: LsmrPreconditioner | Preconditioner = "auto"
    local_size: int | None = None
    kind: ClassVar[str] = "lsmr"

    def __post_init__(self) -> None:
        BaseDemeaner.__post_init__(self)
        if not isinstance(self.backend, str):
            raise TypeError(
                f"LsmrDemeaner backend must be a string; got {self.backend!r}."
            )
        if self.backend not in get_args(LsmrBackend):
            raise ValueError(
                f"`backend` must be one of {get_args(LsmrBackend)}; got {self.backend!r}."
            )

        if not isinstance(self.precision, str):
            raise TypeError(
                f"LsmrDemeaner precision must be a string; got {self.precision!r}."
            )
        if self.precision not in get_args(LsmrPrecision):
            raise ValueError(
                f"`precision` must be one of {get_args(LsmrPrecision)}; got {self.precision!r}."
            )

        if not isinstance(self.device, str):
            raise TypeError(
                f"LsmrDemeaner device must be a string; got {self.device!r}."
            )
        if self.device not in get_args(TorchDevice):
            raise ValueError(
                f"`device` must be one of {get_args(TorchDevice)}; got {self.device!r}."
            )
        _validate_unit_interval_float(self.fixef_atol, "fixef_atol")
        _validate_unit_interval_float(self.fixef_btol, "fixef_btol")

        if not isinstance(self.warn_on_cpu_fallback, bool):
            raise TypeError(
                "`warn_on_cpu_fallback` must be a bool; "
                f"got {self.warn_on_cpu_fallback!r}."
            )
        if isinstance(self.preconditioner, Preconditioner):
            if self.backend != "within":
                raise ValueError(
                    "A Preconditioner can only be reused with `backend='within'`."
                )
        elif not isinstance(self.preconditioner, str):
            raise TypeError(
                f"preconditioner must be a string or a Preconditioner; got {type(self.preconditioner).__name__}."
            )
        elif self.preconditioner not in get_args(LsmrPreconditioner):
            raise ValueError(
                f"`preconditioner` must be one of {get_args(LsmrPreconditioner)} "
                f"or a Preconditioner; got {self.preconditioner!r}."
            )

        if self.local_size is not None:
            _validate_positive_int(self.local_size, "local_size")

        if (
            self.backend == "torch"
            and self.device == "mps"
            and self.precision != "float32"
        ):
            raise ValueError("The MPS torch backend requires `precision='float32'`.")

    def with_tol(self, tol: float | None) -> LsmrDemeaner:
        """Overwrite LSMR tolerances (used for IWLS acceleration)."""
        if tol is None or (tol == self.fixef_atol and tol == self.fixef_btol):
            return self
        return replace(self, fixef_atol=tol, fixef_btol=tol)

    def demean(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None = None,
        cached_preconditioner: Preconditioner | None = None,
    ) -> tuple[np.ndarray, bool, Preconditioner | None]:
        """Demean ``x`` by the fixed effects in ``flist`` via LSMR.

        Parameters
        ----------
        flist : np.ndarray or list[within.Effect]
            Encoded group identifiers, or complete effects containing group
            codes, intercept flags, and varying-slope variables. Only the ``within``
            backend accepts explicit effects; ``torch`` raises ``TypeError``.
        cached_preconditioner : Preconditioner or None, optional
            A preconditioner saved by the caller from an earlier within solve
            on the same fixed-effect design. This is separate from
            ``self.preconditioner``: the latter is the user's requested
            configuration, while ``cached_preconditioner`` is the model's
            internal "reuse this if it still matches" handle. The cache is
            used when the current request is a string preconditioner
            built with the same configuration (``"additive"`` or
            ``"diagonal"``); an ``"adaptive"`` request also reuses an
            escalated additive Schwarz preconditioner. If the
            user explicitly supplied a ``Preconditioner`` on the demeaner,
            that object is passed through and the model cache is ignored.

        Returns
        -------
        tuple[np.ndarray, bool, Preconditioner | None]
            The demeaned array, a convergence flag, and the within
            preconditioner actually used during the solve. The third element
            is ``None`` for non-within backends, when
            ``preconditioner='off'`` was requested, or when the single-FE MAP
            fallback path was taken inside ``demean_within`` — in those cases
            no preconditioner participated in the solve. Callers (e.g. the
            ``DemeanCache``) can cache the returned instance to amortise
            setup across subsequent solves on the same design.
        """
        if self.backend == "within":
            return self._demean_within(
                x=x,
                flist=flist,
                weights=weights,
                cached_preconditioner=cached_preconditioner,
            )
        if self.backend == "torch":
            flist = _require_fixed_effect_codes(flist=flist, backend="torch LSMR")
            return self._demean_torch(x=x, flist=flist, weights=weights)
        raise ValueError(f"Unknown LsmrDemeaner backend: {self.backend!r}")

    def _demean_within(
        self,
        x: np.ndarray,
        flist: np.ndarray | list[Effect],
        weights: np.ndarray | None,
        cached_preconditioner: Preconditioner | None,
    ) -> tuple[np.ndarray, bool, Preconditioner | None]:
        """Demean via `within`, reusing a matching cached preconditioner."""
        preconditioner: WithinPreconditionerName | Preconditioner
        if isinstance(self.preconditioner, Preconditioner):
            preconditioner = self.preconditioner
        else:
            preconditioner = cast(
                WithinPreconditionerName,
                _resolve_preconditioner("within", self.preconditioner),
            )

        if cached_preconditioner is not None and isinstance(preconditioner, str):
            cached_name = within_preconditioner_name(cached_preconditioner)
            same_kind = cached_name == preconditioner
            already_escalated = (
                preconditioner == "adaptive" and cached_name == "additive"
            )
            if same_kind or already_escalated:
                preconditioner = cached_preconditioner

        return demean_within(
            x=x,
            flist=flist.astype(np.uint32, copy=False)
            if isinstance(flist, np.ndarray)
            else flist,
            weights=weights,
            tol=max(self.fixef_atol, self.fixef_btol),
            maxiter=self.fixef_maxiter,
            local_size=self.local_size,
            preconditioner=preconditioner,
        )

    def _demean_torch(
        self,
        x: np.ndarray,
        flist: np.ndarray,
        weights: np.ndarray | None,
    ) -> tuple[np.ndarray, bool, Preconditioner | None]:
        """Demean via PyTorch LSMR with its built-in diagonal preconditioner.

        The third return value is always `None`: no within preconditioner
        participates in the solve.
        """
        # Call the resolver for its UserWarning side effect on incompatible
        # requests; torch LSMR always uses its diagonal preconditioner.
        _ = _resolve_preconditioner(
            "torch", cast(LsmrPreconditioner, self.preconditioner)
        )
        torch = _import_torch()
        torch_demean_module = import_module("pyfixest.estimation.torch.demean_torch_")

        if weights is None:
            weights = np.ones(x.shape[0], dtype=np.float64)

        dtype = torch.float32 if self.precision == "float32" else torch.float64
        tol = max(self.fixef_atol, self.fixef_btol)
        flist_uint64 = flist.astype(np.uint64, copy=False)

        if self.device == "auto":
            demean_torch = cast(
                Callable[..., tuple[np.ndarray, bool]],
                torch_demean_module.demean_torch,
            )
            result, success = demean_torch(
                x=x,
                flist=flist_uint64,
                weights=weights,
                tol=tol,
                maxiter=self.fixef_maxiter,
                dtype=dtype,
            )
            return result, success, None

        if self.device != "cpu":
            _warn_torch_gpu_deprecated(self.device)
        demean_torch_on_device = cast(
            Callable[..., tuple[np.ndarray, bool]],
            torch_demean_module._demean_torch_on_device_impl,
        )
        result, success = demean_torch_on_device(
            x=x,
            flist=flist_uint64,
            weights=weights,
            tol=tol,
            maxiter=self.fixef_maxiter,
            device=torch.device(self.device),
            dtype=dtype,
        )
        return result, success, None


AnyDemeaner = MapDemeaner | LsmrDemeaner

__all__ = [
    "AnyDemeaner",
    "BaseDemeaner",
    "LsmrBackend",
    "LsmrDemeaner",
    "LsmrPrecision",
    "LsmrPreconditioner",
    "MapBackend",
    "MapDemeaner",
    "TorchDevice",
]
