from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULAR_DIR = Path(__file__).resolve().parents[1] / "modular"
if str(MODULAR_DIR) not in sys.path:
    sys.path.insert(0, str(MODULAR_DIR))

import benchmarker_sets as bs  # noqa: E402


def _names(benchmarkers):
    return [benchmarker.name for benchmarker in benchmarkers]


def test_build_standard_feols_benchmarkers_can_exclude_base_pyfixest() -> None:
    """Test that fixest and Julia remain when base pyfixest backends are disabled."""
    bundle = bs.build_standard_feols_benchmarkers(
        include_pyfixest=False,
        include_fixest=True,
        include_julia=True,
    )

    assert all(
        name not in _names(bundle.benchmarkers)
        for name in [
            "pyfixest (within)",
            "pyfixest (rust-map)",
        ]
    )
    assert "fixest-map" in _names(bundle.benchmarkers)
    assert "FEM.jl (lsmr)" in _names(bundle.benchmarkers)
    assert bundle.figure_backends == ["fixest-map", "FEM.jl (lsmr)"]


def test_build_standard_feols_benchmarkers_forwards_fixef_maxiter():
    """Test that pyfixest benchmarkers receive the requested fixef_maxiter."""
    bundle = bs.build_standard_feols_benchmarkers(fixef_maxiter=321)

    assert bundle.figure_backends == _names(bundle.benchmarkers)
    assert all(
        benchmarker._feols_kwargs.get("fixef_maxiter") == 321
        for benchmarker in bundle.benchmarkers
        if hasattr(benchmarker, "_feols_kwargs")
    )


def test_build_standard_feols_benchmarkers_raises_when_none_available() -> None:
    """Test that an empty benchmarker selection raises a clear error."""
    with pytest.raises(
        ValueError,
        match=(r"No benchmarkers available after applying include flags\."),
    ):
        bs.build_standard_feols_benchmarkers(
            include_pyfixest=False,
            include_fixest=False,
            include_julia=False,
        )
