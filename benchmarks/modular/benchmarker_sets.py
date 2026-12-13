from __future__ import annotations

from dataclasses import dataclass

from feols_benchmarkers import (
    FixestFeolsBenchmarker,
    JuliaFeolsBenchmarker,
    PyFeolsBenchmarkerFullApi,
)


@dataclass(frozen=True)
class BenchmarkerBundle:
    benchmarkers: list
    figure_backends: list[str]


def build_standard_feols_benchmarkers(
    *,
    fixef_maxiter: int | None = None,
    include_pyfixest: bool = True,
    include_fixest: bool = True,
    include_julia: bool = True,
) -> BenchmarkerBundle:
    """Build the shared feols benchmark runner set used by modular benchmarks."""
    pyfixest_kwargs = {}
    if fixef_maxiter is not None:
        pyfixest_kwargs["fixef_maxiter"] = fixef_maxiter

    pyfixest_benchmarkers = []
    if include_pyfixest:
        pyfixest_benchmarkers.extend(
            [
                PyFeolsBenchmarkerFullApi(
                    "pyfixest (within)", "within", **pyfixest_kwargs
                ),
                PyFeolsBenchmarkerFullApi(
                    "pyfixest (rust-map)", "rust", **pyfixest_kwargs
                ),
            ]
        )

    benchmarkers = list(pyfixest_benchmarkers)
    if include_fixest:
        benchmarkers.append(FixestFeolsBenchmarker("fixest-map"))
    if include_julia:
        benchmarkers.append(JuliaFeolsBenchmarker("FEM.jl (lsmr)"))

    if not benchmarkers:
        raise ValueError(
            "No benchmarkers available after applying include flags. Set "
            "include_pyfixest, include_fixest, or include_julia to True."
        )

    figure_backends = [b.name for b in benchmarkers]

    return BenchmarkerBundle(
        benchmarkers=benchmarkers,
        figure_backends=figure_backends,
    )
