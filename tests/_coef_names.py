"""One spelling for coefficient names of `formulars`, `fixest` and old releases."""

import re


def common_coef_name(name: str) -> str:
    """Return a name that a coefficient has in every package.

    For example, ``C(f, omit=1)[`2.0`]:X1`` in pyfixest, ``f::2:X1`` or
    ``factor(f)2:X1`` in R `fixest` and ``C(f)[T.2.0]:X1`` in pyfixest up to 0.70
    become ``X1:f::2``. The factors are sorted, because the packages order them
    differently.
    """
    name = name.removeprefix("fit_").replace("(Intercept)", "Intercept")
    name = re.sub(r"\bC\((\w+)[^`]*\)\[`([^`]*)`\]", r"\1::\2", name)
    name = re.sub(r"\bfactor\((\w+)\)", r"\1::", name)
    name = re.sub(r"\bC\((\w+)\)\[T\.([^\]]*)\]", r"\1::\2", name)
    name = re.sub(r"\bI\((\w+) \*\* (\d+)\)", r"pow(\1, \2)", name)
    name = re.sub(r"(::-?\d+)\.0\b", r"\1", name).replace("::-Inf", "::-inf")
    return ":".join(sorted(re.split(r"(?<!:):(?!:)", name)))
