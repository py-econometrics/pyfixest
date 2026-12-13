from __future__ import annotations

import pytest

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None
    HAS_TORCH = False


def torch_param(*values, id: str):
    """Create a pytest parameter that is skipped without torch."""
    marks: list[object] = []

    if len(values) == 1 and isinstance(values[0], tuple):
        values = tuple(values[0])

    if not HAS_TORCH:
        marks.append(pytest.mark.skip(reason="torch not available"))

    return pytest.param(*values, id=id, marks=marks)
