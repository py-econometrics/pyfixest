from __future__ import annotations

from collections.abc import Callable
from typing import Final

from formulaic.parser import DefaultFormulaParser

from pyfixest.estimation.formula.transforms.categorical import categorical
from pyfixest.estimation.formula.transforms.factor_interaction import factor_interaction
from pyfixest.estimation.formula.transforms.fixed_effects_encoding import (
    encode_fixed_effect,
)

FORMULAIC_FEATURE_FLAG: Final[DefaultFormulaParser.FeatureFlags] = (
    DefaultFormulaParser.FeatureFlags.ALL
)

FORMULAIC_TRANSFORMS: Final[dict[str, Callable]] = {
    "C": categorical,
    "i": factor_interaction,
    "__fixed_effect__": encode_fixed_effect,
}
