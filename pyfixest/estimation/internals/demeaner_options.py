from __future__ import annotations

from pyfixest.demeaners import (
    AnyDemeaner,
    LsmrDemeaner,
    MapDemeaner,
)


def _resolve_demeaner(demeaner: AnyDemeaner | None) -> AnyDemeaner:
    """Return the typed demeaner configuration, defaulting to within LSMR."""
    if demeaner is None:
        return LsmrDemeaner()
    if isinstance(demeaner, (MapDemeaner, LsmrDemeaner)):
        return demeaner
    raise TypeError(
        "demeaner must be created with pf.MapDemeaner() or pf.LsmrDemeaner(); "
        f"got {type(demeaner).__name__}. To select a demeaner backend, pass for example "
        "demeaner=pf.MapDemeaner(backend='rust')."
    )
