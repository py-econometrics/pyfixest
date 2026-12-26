"""One spelling for the coefficient names of pyfixest, its releases and `fixest`."""

import re

_ENGINE_LEVEL = re.compile(r"C\(((?:[^,()]|\([^()]*\))+)(?:, [^`]*?)?\)\[`(.*?)`\]")
_RELEASE_LEVEL = re.compile(r"(?:C\((\w+)\)|\b(\w+))\[(?:T\.)?([^\]`]*)\]")
_R_LEVEL = re.compile(r"(?:as\.)?factor\((\w+)\)(\w+)")


def common_name(name: str) -> str:
    """Rewrite a name, so that equal coefficients compare equal.

    The level `b` of `f` is ``C(f)[`b`]`` in pyfixest, `f::b` or `C(f)[T.b]` up to
    0.60, and `f::b` or `factor(f)b` in `fixest`. The engine also sorts the factors
    of a product.
    """
    if name == "(Intercept)":
        return "Intercept"
    name = _ENGINE_LEVEL.sub(r"\1::\2", str(name).removeprefix("fit_"))
    name = _RELEASE_LEVEL.sub(lambda level: f"{level[1] or level[2]}::{level[3]}", name)
    name = _R_LEVEL.sub(r"\1::\2", name)
    name = re.sub(r"pow\((\w+), (\d+)\)", r"I(\1^\2)", name).replace(" ** ", "^")
    name = name.replace(", degree=2, raw=false)", ", 2)")
    name = name.replace("I(I(X1^2))", "I(X1^2)")
    name = re.sub(r"::(-?\d+)\.0\b", r"::\1", name)
    name = name.replace("::-Inf", "::-inf").replace("::TRUE", "::True")
    return ":".join(sorted(re.split(r"(?<!:):(?!:)", name)))
