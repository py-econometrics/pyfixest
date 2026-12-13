from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULAR_DIR = Path(__file__).resolve().parents[1] / "modular"
if str(MODULAR_DIR) not in sys.path:
    sys.path.insert(0, str(MODULAR_DIR))

import benchmarker_sets as bs  # noqa: E402
import feols_benchmarkers as fb  # noqa: E402


def _backends(benchmarkers):
    return [
        benchmarker._demeaner_backend
        for benchmarker in benchmarkers
        if hasattr(benchmarker, "_demeaner_backend")
    ]


def _names(benchmarkers):
    return [benchmarker.name for benchmarker in benchmarkers]


def test_detect_torch_runtime_availability_without_torch(monkeypatch):
    """Test that detect_torch_runtime_availability reports no torch when import fails."""
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)

    availability = fb.detect_torch_runtime_availability()

    assert availability == fb.TorchRuntimeAvailability(has_torch=False)


def test_build_standard_feols_benchmarkers_skips_torch_when_unavailable(
    monkeypatch, capsys
):
    """Test that torch benchmarkers are excluded when torch is unavailable."""
    availability = fb.TorchRuntimeAvailability(has_torch=False)
    monkeypatch.setattr(
        bs,
        "detect_torch_runtime_availability",
        lambda: availability,
    )

    bundle = bs.build_standard_feols_benchmarkers()

    assert all("torch" not in name for name in _names(bundle.benchmarkers))
    assert "torch is not installed" in capsys.readouterr().out


def test_build_standard_feols_benchmarkers_can_exclude_base_pyfixest(
    monkeypatch,
) -> None:
    """Test that fixest and Julia remain when base pyfixest backends are disabled."""
    monkeypatch.setattr(
        bs,
        "detect_torch_runtime_availability",
        lambda: fb.TorchRuntimeAvailability(has_torch=False),
    )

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


def test_build_standard_feols_benchmarkers_includes_explicit_torch_benchmarkers(
    monkeypatch,
):
    """Test that the torch-cpu benchmarker is included when torch is available."""
    availability = fb.TorchRuntimeAvailability(has_torch=True)
    monkeypatch.setattr(
        bs,
        "detect_torch_runtime_availability",
        lambda: availability,
    )

    bundle = bs.build_standard_feols_benchmarkers(fixef_maxiter=321)

    assert "pyfixest (torch-cpu)" in _names(bundle.benchmarkers)
    assert bundle.figure_backends == _names(bundle.benchmarkers)
    assert all(
        benchmarker._feols_kwargs.get("fixef_maxiter") == 321
        for benchmarker in bundle.benchmarkers
        if hasattr(benchmarker, "_feols_kwargs")
    )


def test_build_standard_feols_benchmarkers_keeps_torch_when_base_pyfixest_disabled(
    monkeypatch,
) -> None:
    """Test that optional torch benchmarkers still work without base pyfixest ones."""
    monkeypatch.setattr(
        bs,
        "detect_torch_runtime_availability",
        lambda: fb.TorchRuntimeAvailability(has_torch=True),
    )

    bundle = bs.build_standard_feols_benchmarkers(
        include_pyfixest=False,
        include_fixest=False,
        include_julia=False,
        include_torch=True,
    )

    assert _names(bundle.benchmarkers) == ["pyfixest (torch-cpu)"]
    assert bundle.figure_backends == _names(bundle.benchmarkers)


def test_build_standard_feols_benchmarkers_raises_when_none_available(
    monkeypatch,
) -> None:
    """Test that an empty benchmarker selection raises a clear error."""
    monkeypatch.setattr(
        bs,
        "detect_torch_runtime_availability",
        lambda: fb.TorchRuntimeAvailability(has_torch=False),
    )

    with pytest.raises(
        ValueError,
        match=(
            r"No benchmarkers available after applying include flags and runtime "
            r"availability checks\."
        ),
    ):
        bs.build_standard_feols_benchmarkers(
            include_pyfixest=False,
            include_fixest=False,
            include_julia=False,
            include_torch=False,
        )
