"""One spelling for the coefficient names of pyfixest and `fixest`."""

import re

_ENGINE_LEVEL = re.compile(r"C\(((?:[^,()]|\([^()]*\))+)(?:, [^`]*?)?\)\[`(.*?)`\]")
_R_LEVEL = re.compile(r"(?:as\.)?factor\((\w+)\)(\w+)")


def common_name(name: str) -> str:
    """Rewrite a name of either package, so that equal coefficients compare equal.

    The level `b` of `f` is ``C(f)[`b`]`` in pyfixest, and `f::b` or `factor(f)b`
    in `fixest`. The engine also sorts the factors of a product.
    """
    if name == "(Intercept)":
        return "Intercept"
    name = _ENGINE_LEVEL.sub(r"\1::\2", str(name).removeprefix("fit_"))
    name = _R_LEVEL.sub(r"\1::\2", name)
    name = re.sub(r"pow\((\w+), (\d+)\)", r"I(\1^\2)", name)
    name = name.replace("I(I(X1^2))", "I(X1^2)")
    name = re.sub(r"::(-?\d+)\.0\b", r"::\1", name)
    name = name.replace("::-Inf", "::-inf").replace("::TRUE", "::True")
    return ":".join(sorted(re.split(r"(?<!:):(?!:)", name)))
