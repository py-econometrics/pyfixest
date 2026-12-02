from __future__ import annotations

from typing import ClassVar

from pyfixest.estimation.internals.families import LOGIT, GlmFamily
from pyfixest.estimation.models.feglm_ import Feglm


class Felogit(Feglm):
    """Fitted logit GLM returned by `pf.feglm(..., family="logit")`.

    Inherits its methods and attributes from `Feglm`.

    See Also
    --------
    [pf.feglm()](/reference/estimation.api.feglm.feglm.qmd),
    [Feglm](/reference/estimation.models.feglm_.Feglm.qmd).
    """

    _family: ClassVar[GlmFamily] = LOGIT
